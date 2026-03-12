#!/usr/bin/env python3
"""YouTube Video Translator - Main Pipeline

Usage:
    python pipeline.py <youtube-url>

Translates a YouTube video to Chinese with:
- Chinese subtitles (burned into video)
- Chinese AI dubbing (CosyVoice TTS)

Requires:
- DASHSCOPE_API_KEY environment variable
- yt-dlp and ffmpeg installed
"""

import json
import re
import sys
import time
from pathlib import Path

# Add scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from utils import (
    extract_video_id, check_dependencies, ensure_dashscope_key,
    merge_overlapping_segments,
    ProjectPaths, print_step,
)
from download import download_video, fetch_metadata
from transcribe import transcribe
from translate import translate
from synthesize import synthesize
from compose import compose


def generate_chinese_folder_name(title: str) -> str:
    """Generate a short Chinese folder name from video title using Qwen."""
    import dashscope
    from dashscope import Generation

    api_key = ensure_dashscope_key()
    dashscope.api_key = api_key

    resp = Generation.call(
        model="qwen-plus",
        messages=[{
            "role": "user",
            "content": (
                f"将以下视频标题翻译成简短的中文名称（最多15个字），"
                f"作为文件夹名使用。只输出中文名称，不要其他内容。\n\n"
                f"标题：{title}"
            ),
        }],
        result_format="message",
    )
    if resp and resp.status_code == 200:
        name = resp.output.choices[0].message.content.strip()
        # Remove quotes, punctuation, whitespace → filesystem-safe
        name = re.sub(r'["""\'「」《》\s]', '', name)
        name = re.sub(r'[/\\:*?<>|]', '', name)
        if name:
            return name[:20]
    return ""


def run_pipeline(url: str, output_base: Path = None, engine: str = "edge", gender: str = "", multi_speaker: bool = False):
    """Run the full translation pipeline."""
    start_time = time.time()

    print("\n" + "=" * 60)
    print("  YouTube Video Translator")
    print("  URL: " + url)
    print("=" * 60)

    # Pre-flight checks
    check_dependencies()
    ensure_dashscope_key()

    # Extract video ID
    video_id = extract_video_id(url)
    if not video_id:
        print(f"\n[ERROR] Could not extract video ID from: {url}")
        print("Supported formats:")
        print("  - https://www.youtube.com/watch?v=VIDEO_ID")
        print("  - https://youtu.be/VIDEO_ID")
        sys.exit(1)

    if output_base is None:
        output_base = Path.cwd() / "output"
    output_base.mkdir(parents=True, exist_ok=True)

    # Check if this video was already processed (by video_id or Chinese name)
    # Look for existing source.json files that reference this video_id
    existing_dir = None
    for candidate in output_base.iterdir():
        if not candidate.is_dir():
            continue
        source_json = candidate / "source.json"
        if source_json.exists():
            try:
                source = json.loads(source_json.read_text())
                if source.get("video_id") == video_id:
                    existing_dir = candidate
                    break
            except (json.JSONDecodeError, KeyError):
                pass
    # Also check old-style video_id folder
    if existing_dir is None and (output_base / video_id).exists():
        existing_dir = output_base / video_id

    prefetched_meta = None
    if existing_dir:
        # Reuse existing folder
        work_dir = existing_dir
        print(f"\n  Found existing project: {work_dir.name}")
    else:
        # Fetch metadata first to get title for Chinese folder name
        print("\n  Fetching video info...")
        prefetched_meta = fetch_metadata(url)
        title = prefetched_meta.get("title", "")
        print(f"  Title: {title}")

        # Generate Chinese folder name
        chinese_name = generate_chinese_folder_name(title) if title else ""
        if chinese_name:
            folder_name = chinese_name
            print(f"  Folder: {folder_name}")
        else:
            folder_name = video_id
        work_dir = output_base / folder_name

    paths = ProjectPaths(work_dir=work_dir, video_id=video_id)

    print(f"  Video ID: {video_id}")
    print(f"  Work dir: {work_dir}")

    # Step 1: Download (pass pre-fetched metadata to avoid double-fetching)
    dl_result = download_video(url, paths, metadata=prefetched_meta)

    # Save source info (URL, video_id, title) for future reference
    source_json = work_dir / "source.json"
    if not source_json.exists():
        source_data = {
            "url": url,
            "video_id": video_id,
            "title": dl_result["title"],
            "duration": dl_result["duration"],
        }
        source_json.write_text(json.dumps(source_data, ensure_ascii=False, indent=2))
        print(f"  Saved source info: {source_json}")

    # Step 2a: Transcribe
    segments = transcribe(paths, has_youtube_subs=dl_result["has_youtube_subs"])

    if not segments:
        print("\n[ERROR] No speech segments found in video.")
        sys.exit(1)

    # Merge overlapping segments (YouTube auto-subs overlap heavily)
    # Only merge if overlaps actually exist — prevents cascading re-merge
    has_overlaps = any(
        segments[i].start < segments[i - 1].end - 0.01
        for i in range(1, len(segments))
    )
    if has_overlaps:
        original_count = len(segments)
        segments = merge_overlapping_segments(segments, max_duration=10.0)
        print(f"\n  Merged {original_count} overlapping segments → {len(segments)} chunks")
        from utils import save_segments
        save_segments(segments, paths.segments_json)
    else:
        print(f"\n  {len(segments)} segments (no overlaps, skipping merge)")

    # Verify no overlapping timestamps (safety check)
    for i in range(1, len(segments)):
        overlap = segments[i - 1].end - segments[i].start
        if overlap > 0.01:
            print(f"  [BUG] Segments {i} and {i+1} overlap by {overlap:.2f}s!")
            sys.exit(1)

    # Step 2b: Separate background audio (remove English vocals, keep ambience)
    if not paths.audio_bg.exists():
        print_step(2, 6, "Separating background audio (demucs)...")
        import subprocess as sp
        sp.run(
            [sys.executable, "-m", "demucs",
             "--two-stems", "vocals", "-n", "htdemucs",
             "--out", str(paths.work_dir / "demucs_out"),
             str(paths.audio_file)],
            capture_output=True, check=True,
        )
        print(f"  Background audio: {paths.audio_bg}")
    else:
        print(f"\n  [cached] Background audio: {paths.audio_bg}")

    # Step 3: Translate
    video_context = ""
    if multi_speaker:
        title = dl_result.get("title", "")
        video_context = f"Video title: '{title}'. This video has multiple speakers in a conversation/dialogue."
    segments = translate(paths, segments, multi_speaker=multi_speaker, video_context=video_context)

    # Step 4: Synthesize TTS (auto-detects speaker gender, or uses override)
    _, tts_label = synthesize(paths, segments, engine=engine, gender_override=gender, multi_speaker=multi_speaker)

    # Step 5-6: Compose final video
    output_file = compose(paths, tts_label=tts_label)

    # Done!
    elapsed = time.time() - start_time
    print_step(6, 6, "Done!")
    print(f"  Output: {output_file}")
    print(f"  Time:   {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"\n  Work directory (intermediate files): {work_dir}")
    print(f"  To clean up: rm -rf {work_dir}\n")

    return output_file


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    # Parse --multi-speaker flag from any position
    args = [a for a in sys.argv[1:] if a != "--multi-speaker"]
    multi_speaker = "--multi-speaker" in sys.argv

    url = args[0]
    output_base = Path(args[1]) if len(args) > 1 else None
    engine = args[2] if len(args) > 2 else "edge"
    gender = args[3] if len(args) > 3 else ""
    run_pipeline(url, output_base, engine=engine, gender=gender, multi_speaker=multi_speaker)


if __name__ == "__main__":
    main()
