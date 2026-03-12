"""Shared utilities for yt-translator pipeline."""

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Environment & dependency helpers
# ---------------------------------------------------------------------------

def ensure_dashscope_key() -> str:
    """Return DASHSCOPE_API_KEY or exit with a helpful message."""
    key = os.environ.get("DASHSCOPE_API_KEY")
    if not key:
        print("\n[ERROR] DASHSCOPE_API_KEY not set.\n")
        print("3 steps to get your key:")
        print("  1. Visit https://bailian.console.aliyun.com/")
        print("  2. Enable DashScope service (free tier available)")
        print("  3. Copy API Key and run:")
        print('     export DASHSCOPE_API_KEY="sk-xxxxxxxx"\n')
        sys.exit(1)
    return key


def check_command(cmd: str) -> bool:
    """Check if a shell command is available."""
    try:
        subprocess.run(
            ["which", cmd], capture_output=True, check=True
        )
        return True
    except subprocess.CalledProcessError:
        return False


def check_dependencies():
    """Check all required system tools are installed."""
    missing = []
    for cmd in ("yt-dlp", "ffmpeg"):
        if not check_command(cmd):
            missing.append(cmd)
    if missing:
        print(f"\n[ERROR] Missing tools: {', '.join(missing)}")
        print("Install with: brew install " + " ".join(missing))
        sys.exit(1)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    """A single subtitle segment with timing and text."""
    index: int
    start: float        # seconds
    end: float          # seconds
    text: str           # original (English)
    translated: str = ""  # translated (Chinese)
    emotion: str = "neutral"  # passionate|calm|emphatic|questioning|neutral
    pace: str = "normal"      # fast|slow|normal
    speaker: str = ""         # speaker ID for multi-speaker videos

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class ProjectPaths:
    """All file paths for a translation project."""
    work_dir: Path
    video_id: str
    video_title: str = ""

    def __post_init__(self):
        self.work_dir = Path(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def video_file(self) -> Path:
        return self.work_dir / "original.mp4"

    @property
    def audio_file(self) -> Path:
        return self.work_dir / "audio.wav"

    @property
    def voice_sample(self) -> Path:
        return self.work_dir / "voice_sample.wav"

    @property
    def subtitle_en(self) -> Path:
        return self.work_dir / "subtitle_en.srt"

    @property
    def subtitle_zh(self) -> Path:
        return self.work_dir / "subtitle_zh.srt"

    @property
    def segments_json(self) -> Path:
        return self.work_dir / "segments.json"

    @property
    def audio_zh_dir(self) -> Path:
        d = self.work_dir / "audio_zh"
        d.mkdir(exist_ok=True)
        return d

    @property
    def audio_zh_merged(self) -> Path:
        return self.work_dir / "audio_zh_merged.wav"

    @property
    def audio_bg(self) -> Path:
        """Background audio (no vocals) from demucs separation."""
        return self.work_dir / "demucs_out" / "htdemucs" / "audio" / "no_vocals.wav"

    def get_output_file(self, label: str = "") -> Path:
        """Get next output file path with auto-incrementing version and optional label.

        Examples:
            label=""        -> title_zh_v3.mp4
            label="edge"    -> title_zh_v3_edge.mp4
            label="cosyvoice" -> title_zh_v3_cosyvoice.mp4
        """
        safe_title = re.sub(r'[^\w\-\u4e00-\u9fff]', '_', self.video_title)[:60]
        base = f"{safe_title}_zh" if safe_title else f"{self.video_id}_zh"
        # Find next version number from all existing _vN*.mp4 files
        existing = sorted(self.work_dir.glob(f"{base}_v*.mp4"))
        if existing:
            last = existing[-1].stem
            m = re.search(r'_v(\d+)', last)
            version = int(m.group(1)) + 1 if m else 1
        else:
            version = 1
        suffix = f"_{label}" if label else ""
        return self.work_dir / f"{base}_v{version}{suffix}.mp4"

    @property
    def output_file(self) -> Path:
        return self.get_output_file()


# ---------------------------------------------------------------------------
# SRT helpers
# ---------------------------------------------------------------------------

def format_srt_time(seconds: float) -> str:
    """Convert seconds to SRT time format: HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list[Segment], use_translated: bool = False) -> str:
    """Convert segments to SRT format string."""
    lines = []
    for seg in segments:
        text = seg.translated if use_translated else seg.text
        if not text.strip():
            continue
        lines.append(str(seg.index))
        lines.append(f"{format_srt_time(seg.start)} --> {format_srt_time(seg.end)}")
        lines.append(text.strip())
        lines.append("")
    return "\n".join(lines)


def parse_srt_file(filepath: Path) -> list[Segment]:
    """Parse an SRT file into Segment objects."""
    import pysrt
    subs = pysrt.open(str(filepath))
    segments = []
    for i, sub in enumerate(subs, 1):
        start = (sub.start.hours * 3600 + sub.start.minutes * 60 +
                 sub.start.seconds + sub.start.milliseconds / 1000)
        end = (sub.end.hours * 3600 + sub.end.minutes * 60 +
               sub.end.seconds + sub.end.milliseconds / 1000)
        segments.append(Segment(
            index=i,
            start=start,
            end=end,
            text=sub.text.replace("\n", " ").strip(),
        ))
    return segments


def save_segments(segments: list[Segment], path: Path):
    """Save segments to JSON for checkpoint/resume."""
    data = [asdict(s) for s in segments]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def load_segments(path: Path) -> list[Segment]:
    """Load segments from JSON checkpoint."""
    data = json.loads(path.read_text())
    return [Segment(**d) for d in data]


# ---------------------------------------------------------------------------
# Segment merging
# ---------------------------------------------------------------------------

def merge_overlapping_segments(
    segments: list[Segment],
    max_duration: float = 10.0,
) -> list[Segment]:
    """Merge overlapping/fragmented subtitle segments into coherent chunks.

    YouTube auto-subs produce heavily overlapping segments (each ~3.5s long
    with ~2s overlap). This makes TTS unusable because audio clips play
    simultaneously when placed at their original timestamps.

    Merges consecutive segments into non-overlapping chunks of up to
    max_duration seconds.
    """
    if not segments:
        return segments

    merged = []
    group_texts = [segments[0].text]
    group_start = segments[0].start
    group_end = segments[0].end

    def flush_group():
        if not group_texts:
            return
        text = " ".join(group_texts)
        merged.append(Segment(
            index=len(merged) + 1,
            start=group_start,
            end=group_end,
            text=text.strip(),
        ))

    for seg in segments[1:]:
        current_duration = seg.end - group_start

        # Start new group if adding this segment exceeds max_duration
        if current_duration > max_duration and len(group_texts) >= 2:
            flush_group()
            group_texts = []
            group_start = seg.start
            group_end = seg.end

        group_texts.append(seg.text)
        group_end = max(group_end, seg.end)

    flush_group()

    # Force non-overlapping timestamps: each segment starts after the
    # previous one ends. Without this, adelay-based audio mixing causes
    # two TTS clips to play simultaneously in overlap regions.
    for i in range(1, len(merged)):
        if merged[i].start < merged[i - 1].end:
            merged[i] = Segment(
                index=merged[i].index,
                start=merged[i - 1].end,
                end=max(merged[i].end, merged[i - 1].end + 0.1),
                text=merged[i].text,
                translated=merged[i].translated,
            )

    return merged


# ---------------------------------------------------------------------------
# YouTube URL helpers
# ---------------------------------------------------------------------------

def extract_video_id(url: str) -> Optional[str]:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r'(?:v=|/v/|youtu\.be/)([a-zA-Z0-9_-]{11})',
        r'(?:embed/)([a-zA-Z0-9_-]{11})',
        r'(?:shorts/)([a-zA-Z0-9_-]{11})',
        r'^([a-zA-Z0-9_-]{11})$',
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def print_step(step: int, total: int, msg: str):
    """Print a progress step."""
    print(f"\n{'='*60}")
    print(f"  [{step}/{total}] {msg}")
    print(f"{'='*60}\n")
