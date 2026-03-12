"""Step 4: Synthesize Chinese audio using multiple TTS engines.

Supports TTS engines:
  - edge: Microsoft Edge TTS via remote API (free, high quality)
  - qwen3-tts: DashScope Qwen3-TTS-Flash (best quality, ¥0.8/万字)
  - cosyvoice: DashScope CosyVoice v1/v3 (mid quality, ¥0.2-0.4/万字)

Automatically selects male/female voice based on original audio pitch.
"""

import json
import os
import re
import struct
import subprocess
import urllib.request
from pathlib import Path

from utils import (
    ProjectPaths, Segment, load_segments, print_step, ensure_dashscope_key,
)

# TTS engine configuration
EDGE_TTS_API = os.environ.get("EDGE_TTS_API", "http://localhost:8920")

# Emotion → TTS parameter mapping
# Each emotion maps to (rate_offset%, pitch_offset_Hz) for Edge TTS
# and (speech_rate_multiplier, pitch_rate_multiplier) for CosyVoice
EMOTION_PARAMS = {
    "passionate": {"edge_rate": "+8%",  "edge_pitch": "+15Hz", "cosy_rate": 1.08, "cosy_pitch": 1.06},
    "calm":       {"edge_rate": "-5%",  "edge_pitch": "-5Hz",  "cosy_rate": 0.95, "cosy_pitch": 0.98},
    "emphatic":   {"edge_rate": "-8%",  "edge_pitch": "+20Hz", "cosy_rate": 0.92, "cosy_pitch": 1.08},
    "questioning": {"edge_rate": "+0%", "edge_pitch": "+25Hz", "cosy_rate": 1.0,  "cosy_pitch": 1.10},
    "neutral":    {"edge_rate": "+0%",  "edge_pitch": "+0Hz",  "cosy_rate": 1.0,  "cosy_pitch": 1.0},
}
PACE_RATE = {"fast": 1.08, "slow": 0.92, "normal": 1.0}

# Voice maps per engine: gender -> (voice_name, description)
EDGE_VOICE_MAP = {
    "male": ("zh-CN-YunxiNeural", "云希·自然男声"),
    "female": ("zh-CN-XiaoxiaoNeural", "晓晓·自然女声"),
}

COSYVOICE_MAP = {
    "male": ("longshuo", "自然男声"),
    "female": ("longxiaochun", "活泼女声"),
}

# CosyVoice v3 preset voices (higher quality than v1)
COSYVOICE_V3_MAP = {
    "male": ("longanyang", "安阳·自然男声"),
    "female": ("longanhuan", "安欢·自然女声"),
}

# Qwen3-TTS voices (best quality)
QWEN3_TTS_MAP = {
    "male": ("Ethan", "自信稳重男声"),
    "female": ("Serena", "温柔知性女声"),
}

# Multi-speaker voice pools: list of (voice_name, description) per gender
# Used to assign distinct voices to different speakers of the same gender
# Multi-speaker voice pools: list of (voice_name, description) per gender
# CosyVoice v3 only has 2 voices, so multi-speaker uses CosyVoice v1 (14 voices)
MULTI_VOICE_POOL = {
    "edge": {
        "male": [
            ("zh-CN-YunxiNeural", "云希·少年男声"),
            ("zh-CN-YunjianNeural", "云健·成熟男声"),
            ("zh-CN-YunyangNeural", "云扬·新闻男声"),
        ],
        "female": [
            ("zh-CN-XiaoxiaoNeural", "晓晓·自然女声"),
            ("zh-CN-XiaoyiNeural", "晓伊·活力女声"),
            ("zh-CN-XiaochenNeural", "晓辰·知性女声"),
        ],
    },
    # CosyVoice v1 has many voices — ideal for multi-speaker
    "cosyvoice-v1": {
        "male": [
            ("longshuo", "龙硕·沉稳男声"),
            ("longcheng", "龙程·成熟男声"),
            ("longyuan", "龙远·浑厚男声"),
            ("longfei", "龙飞·自然男声"),
            ("longjielidou", "杰力豆·活泼男声"),
            ("longxiaobai", "小白·少年男声"),
            ("longlaotie", "老铁·粗犷男声"),
        ],
        "female": [
            ("longxiaochun", "晓春·活泼女声"),
            ("longhua", "龙华·温柔女声"),
            ("longxiaoxia", "晓夏·甜美女声"),
            ("longwan", "龙婉·知性女声"),
            ("longjing", "龙静·沉稳女声"),
            ("longmiao", "龙淼·清新女声"),
            ("longshu", "龙舒·柔和女声"),
        ],
    },
    # CosyVoice v3 only has 2 preset voices — not enough for multi-speaker
    "cosyvoice-v3": {
        "male": [("longanyang", "安阳·自然男声")],
        "female": [("longanhuan", "安欢·自然女声")],
    },
    "cosyvoice": {
        "male": [("longshuo", "自然男声")],
        "female": [("longxiaochun", "活泼女声")],
    },
    "qwen3-tts": {
        "male": [("Ethan", "自信稳重男声")],
        "female": [("Serena", "温柔知性女声")],
    },
}


def build_speaker_voice_map_from_genders(
    speaker_genders: dict[str, str],
    engine: str,
) -> dict[str, tuple[str, str, str]]:
    """Build a mapping from speaker ID to (voice_name, description, gender).

    Args:
        speaker_genders: {"old_man": "male", "child": "female", ...}
        engine: TTS engine name for voice pool selection
    """
    pool = MULTI_VOICE_POOL.get(engine, MULTI_VOICE_POOL.get("cosyvoice-v3", {}))
    male_voices = pool.get("male", [])
    female_voices = pool.get("female", [])

    voice_map = {}
    male_idx = 0
    female_idx = 0

    for speaker_id, gender in speaker_genders.items():
        if gender == "female" and female_voices:
            voice, desc = female_voices[female_idx % len(female_voices)]
            female_idx += 1
        elif male_voices:
            voice, desc = male_voices[male_idx % len(male_voices)]
            male_idx += 1
        else:
            voice, desc = ("longanyang", "默认男声")
        voice_map[speaker_id] = (voice, desc, gender)

    return voice_map


def detect_speaker_gender(audio_path: Path) -> str:
    """Detect speaker gender from audio using fundamental frequency (F0).

    Uses autocorrelation-based pitch detection on speech segments.
    Male voice: typically 85-180 Hz  →  median F0 < 165 Hz
    Female voice: typically 165-255 Hz  →  median F0 >= 165 Hz
    """
    import numpy as np

    # Extract first 30s as raw PCM 16kHz mono via ffmpeg
    sample_rate = 16000
    result = subprocess.run(
        [
            "ffmpeg", "-i", str(audio_path),
            "-t", "30", "-ar", str(sample_rate), "-ac", "1",
            "-f", "s16le", "-acodec", "pcm_s16le", "-",
        ],
        capture_output=True,
    )
    if not result.stdout:
        print("  [WARN] Could not extract audio for gender detection, defaulting to male")
        return "male"

    samples = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float64)
    samples /= 32768.0  # normalize to [-1, 1]

    # Analyze pitch in 30ms frames with 10ms hop
    frame_len = int(0.03 * sample_rate)  # 480 samples
    hop_len = int(0.01 * sample_rate)    # 160 samples
    min_f0, max_f0 = 75, 300  # Hz range for human speech
    min_lag = sample_rate // max_f0  # ~53
    max_lag = sample_rate // min_f0  # ~213

    f0_values = []
    for start in range(0, len(samples) - frame_len, hop_len):
        frame = samples[start:start + frame_len]

        # Skip silent frames (RMS < threshold)
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < 0.02:
            continue

        # Autocorrelation-based pitch detection
        # Use the full frame for autocorrelation
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(corr) // 2:]  # keep positive lags only

        # Normalize
        if corr[0] > 0:
            corr = corr / corr[0]

        # Find the highest peak in the valid lag range
        search = corr[min_lag:max_lag + 1]
        if len(search) == 0:
            continue

        peak_idx = np.argmax(search)
        peak_val = search[peak_idx]

        # Only accept if autocorrelation peak is strong (voiced speech)
        if peak_val > 0.3:
            lag = peak_idx + min_lag
            f0 = sample_rate / lag
            f0_values.append(f0)

    if not f0_values:
        print("  [WARN] No pitched frames detected, defaulting to male")
        return "male"

    median_f0 = float(np.median(f0_values))
    gender = "female" if median_f0 >= 165 else "male"
    print(f"  Pitch analysis: median F0 = {median_f0:.0f} Hz "
          f"({len(f0_values)} voiced frames) → {gender}")
    return gender


def get_wav_duration(filepath: Path) -> float:
    """Get duration of a WAV file in seconds."""
    result = subprocess.run(
        ["ffmpeg", "-i", str(filepath), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    # Parse duration from ffmpeg stderr
    import re
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+)\.(\d+)", result.stderr)
    if match:
        h, m, s, cs = match.groups()
        return int(h) * 3600 + int(m) * 60 + int(s) + int(cs) / 100
    return 0.0


def synthesize_segment_edge(
    text: str,
    output_path: Path,
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> bool:
    """Synthesize a single text segment via Edge TTS HTTP API.

    Returns MP3 from the API, then converts to WAV 24kHz for pipeline.
    """
    try:
        payload = json.dumps({
            "text": text, "voice": voice, "rate": rate, "pitch": pitch,
        }).encode()
        req = urllib.request.Request(
            f"{EDGE_TTS_API}/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            mp3_data = resp.read()

        # Write MP3, then convert to WAV 24kHz mono (pipeline standard)
        mp3_path = output_path.with_suffix(".mp3")
        mp3_path.write_bytes(mp3_data)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path),
             "-ar", "24000", "-ac", "1", str(output_path)],
            capture_output=True, check=True,
        )
        mp3_path.unlink(missing_ok=True)
        return True
    except Exception as e:
        print(f"    [WARN] Edge TTS API error: {e}")
        return False


def synthesize_segment_cosyvoice(
    text: str,
    output_path: Path,
    voice: str = "longxiaochun",
    model: str = "cosyvoice-v1",
    speech_rate: float = 1.0,
    pitch_rate: float = 1.0,
) -> bool:
    """Synthesize a single text segment via DashScope CosyVoice."""
    import dashscope
    from dashscope.audio.tts_v2 import SpeechSynthesizer, AudioFormat

    api_key = ensure_dashscope_key()
    dashscope.api_key = api_key

    synthesizer = SpeechSynthesizer(
        model=model,
        voice=voice,
        format=AudioFormat.WAV_24000HZ_MONO_16BIT,
        speech_rate=speech_rate,
        pitch_rate=pitch_rate,
    )

    audio_data = synthesizer.call(text)
    if audio_data:
        output_path.write_bytes(audio_data)
        return True
    return False


def synthesize_segment_qwen3_tts(
    text: str,
    output_path: Path,
    voice: str = "Cherry",
) -> bool:
    """Synthesize a single text segment via DashScope Qwen3-TTS-Flash."""
    from dashscope.audio.qwen_tts import SpeechSynthesizer

    api_key = ensure_dashscope_key()

    result = SpeechSynthesizer.call(
        model="qwen3-tts-flash",
        api_key=api_key,
        text=text,
        voice=voice,
    )

    if result and result.status_code == 200:
        audio_info = result.output.audio
        audio_url = audio_info.get("url", "")
        if not audio_url:
            return False

        # Download MP3 from URL, convert to WAV 24kHz for pipeline
        mp3_path = output_path.with_suffix(".mp3")
        urllib.request.urlretrieve(audio_url, str(mp3_path))
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path),
             "-ar", "24000", "-ac", "1", str(output_path)],
            capture_output=True, check=True,
        )
        mp3_path.unlink(missing_ok=True)
        return True
    print(f"    [WARN] Qwen3-TTS error: {getattr(result, 'message', 'unknown')}")
    return False


def adjust_audio_duration(
    audio_path: Path,
    target_duration: float,
    output_path: Path,
) -> Path:
    """Adjust audio duration to match target using tempo/padding.

    If TTS audio is too long: speed up slightly (max 1.15x to stay natural)
    If TTS audio is too short: pad with silence
    """
    actual = get_wav_duration(audio_path)
    if actual <= 0 or target_duration <= 0:
        return audio_path

    ratio = actual / target_duration

    if ratio > 1.05:  # TTS is more than 5% too long
        # Speed up (max 1.15x to keep natural — beyond this, truncate instead)
        tempo = min(ratio, 1.15)
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(audio_path),
                "-filter:a", f"atempo={tempo}",
                str(output_path),
            ],
            capture_output=True, check=True,
        )
        return output_path
    elif ratio < 0.95:  # TTS is more than 5% too short
        # Pad with silence at the end
        pad_duration = target_duration - actual
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(audio_path),
                "-af", f"apad=pad_dur={pad_duration}",
                "-t", str(target_duration),
                str(output_path),
            ],
            capture_output=True, check=True,
        )
        return output_path
    else:
        return audio_path


def _check_edge_tts_api() -> bool:
    """Check if Edge TTS API is reachable."""
    try:
        req = urllib.request.Request(f"{EDGE_TTS_API}/health")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _resolve_engine(engine: str, paths: ProjectPaths) -> tuple[str, str]:
    """Resolve engine name and determine model. Returns (engine, model)."""
    if engine == "edge" and _check_edge_tts_api():
        return "edge", ""
    elif engine == "qwen3-tts":
        return "qwen3-tts", ""
    elif engine in ("cosyvoice-v3.5-plus", "cosyvoice-v3"):
        if engine == "cosyvoice-v3.5-plus":
            voice_clone_json = paths.work_dir / "voice_clone.json"
            if voice_clone_json.exists():
                return "cosyvoice-v3.5-plus", "cosyvoice-v3.5-plus"
            print(f"  [WARN] No cloned voice, falling back to cosyvoice-v3")
        return "cosyvoice-v3", "cosyvoice-v3-plus"
    else:
        if engine == "edge":
            print(f"  [WARN] Edge TTS API not reachable, falling back to CosyVoice v1")
        return "cosyvoice", "cosyvoice-v1"


def _synthesize_one_segment(
    seg_text: str,
    out_path: Path,
    voice: str,
    engine: str,
    model: str,
    emo: dict,
    pace_mult: float,
) -> bool:
    """Synthesize one segment with the given engine/voice/emotion."""
    if engine == "edge":
        return synthesize_segment_edge(
            text=seg_text, output_path=out_path, voice=voice,
            rate=emo["edge_rate"], pitch=emo["edge_pitch"],
        )
    elif engine == "qwen3-tts":
        return synthesize_segment_qwen3_tts(
            text=seg_text, output_path=out_path, voice=voice,
        )
    else:
        cosy_rate = emo["cosy_rate"] * pace_mult
        cosy_pitch = emo["cosy_pitch"]
        return synthesize_segment_cosyvoice(
            text=seg_text, output_path=out_path, voice=voice,
            model=model, speech_rate=cosy_rate, pitch_rate=cosy_pitch,
        )


def synthesize(
    paths: ProjectPaths,
    segments: list[Segment],
    engine: str = "edge",
    gender_override: str = "",
    multi_speaker: bool = False,
) -> tuple[Path, str]:
    """Synthesize all segments and merge into single audio track.

    Args:
        engine: "edge" | "qwen3-tts" | "cosyvoice" | "cosyvoice-v3" | "cosyvoice-v3.5-plus"
        gender_override: "male" | "female" | "" (auto-detect)
        multi_speaker: if True, use per-segment voice from speakers.json

    Returns:
        (merged_audio_path, engine_label) — label for output filename
    """
    print_step(4, 6, "Synthesizing Chinese audio...")

    engine, model = _resolve_engine(engine, paths)
    tts_label = engine.replace("-", "")

    # --- Multi-speaker: load speaker→voice mapping ---
    speaker_voice_map = {}  # speaker_id -> (voice, desc, gender)
    if multi_speaker:
        speakers_json = paths.work_dir / "speakers.json"
        if speakers_json.exists():
            speaker_genders = json.loads(speakers_json.read_text())
        else:
            # Infer from segments if speakers.json missing
            speaker_genders = {}
            for s in segments:
                if s.speaker and s.speaker not in speaker_genders:
                    speaker_genders[s.speaker] = "male"  # fallback

        # CosyVoice v3 only has 2 voices — use CosyVoice v1 voice pool for
        # multi-speaker (it has 14 distinct voices). The model stays cosyvoice-v1.
        pool_engine = engine
        if engine in ("cosyvoice-v3", "cosyvoice-v3.5-plus") and len(speaker_genders) > 2:
            pool_engine = "cosyvoice-v1"
            model = "cosyvoice-v1"
            print(f"  [INFO] Switched to CosyVoice v1 for multi-speaker (v3 only has 2 voices)")

        speaker_voice_map = build_speaker_voice_map_from_genders(
            speaker_genders, pool_engine,
        )
        print(f"  Mode: multi-speaker ({len(speaker_voice_map)} voices)")
        for spk, (v, desc, g) in speaker_voice_map.items():
            print(f"    {spk} ({g}) → {v} ({desc})")

    # --- Single-speaker: detect gender, pick one voice ---
    if not multi_speaker:
        if gender_override in ("male", "female"):
            gender = gender_override
            print(f"  Gender override: {gender}")
        else:
            gender = detect_speaker_gender(paths.audio_file)

        # Pick voice based on engine + gender
        voice_maps = {
            "edge": EDGE_VOICE_MAP,
            "qwen3-tts": QWEN3_TTS_MAP,
            "cosyvoice-v3": COSYVOICE_V3_MAP,
            "cosyvoice-v3.5-plus": COSYVOICE_V3_MAP,
            "cosyvoice": COSYVOICE_MAP,
        }
        vmap = voice_maps.get(engine, COSYVOICE_V3_MAP)
        voice, voice_desc = vmap[gender]

        if engine == "cosyvoice-v3.5-plus":
            clone_data = json.loads((paths.work_dir / "voice_clone.json").read_text())
            voice = clone_data["voice_id"]
            voice_desc = "克隆声音"

        print(f"  Engine: {engine}")
        print(f"  Speaker: {gender} → {voice} ({voice_desc})")

    engine_label_map = {
        "edge": "edge", "qwen3-tts": "qwen3tts",
        "cosyvoice-v3": "cosyvoice-v3", "cosyvoice-v3.5-plus": "cosyvoice-v3.5",
        "cosyvoice": "cosyvoice-v1",
    }
    tts_label = engine_label_map.get(engine, engine)

    audio_dir = paths.audio_zh_dir

    # Synthesize each segment
    for i, seg in enumerate(segments):
        out_path = audio_dir / f"seg_{seg.index:04d}.wav"
        if out_path.exists():
            print(f"  [{i+1}/{len(segments)}] [cached] {seg.translated[:30]}...")
            continue

        if not seg.translated:
            print(f"  [{i+1}/{len(segments)}] [skip] No translation for segment {seg.index}")
            continue

        # Get emotion parameters for this segment
        emo = EMOTION_PARAMS.get(seg.emotion, EMOTION_PARAMS["neutral"])
        pace_mult = PACE_RATE.get(seg.pace, 1.0)

        # Determine voice for this segment
        if multi_speaker and seg.speaker in speaker_voice_map:
            seg_voice = speaker_voice_map[seg.speaker][0]
            spk_tag = f" [{seg.speaker}]"
        elif not multi_speaker:
            seg_voice = voice
            spk_tag = ""
        else:
            # Unknown speaker in multi-speaker mode, use first available
            seg_voice = list(speaker_voice_map.values())[0][0] if speaker_voice_map else "longanyang"
            spk_tag = f" [?{seg.speaker}]"

        emo_tag = f"[{seg.emotion}]" if seg.emotion != "neutral" else ""
        print(f"  [{i+1}/{len(segments)}]{spk_tag} {emo_tag} {seg.translated[:30]}...")

        success = _synthesize_one_segment(
            seg.translated, out_path, seg_voice, engine, model, emo, pace_mult,
        )

        if not success:
            print(f"    [WARN] TTS failed for segment {seg.index}")
            continue

        # Adjust duration to match original segment timing
        adjusted_path = audio_dir / f"seg_{seg.index:04d}_adj.wav"
        adjust_audio_duration(out_path, seg.duration, adjusted_path)

    # Merge all segment audio files into a single audio track
    # Using ffmpeg to place each segment at its correct timestamp
    print("\n  Merging audio segments...")
    merged_path = merge_audio_segments(segments, audio_dir, paths)
    print(f"  Saved merged audio: {merged_path}")

    return merged_path, tts_label


def merge_audio_segments(
    segments: list[Segment],
    audio_dir: Path,
    paths: ProjectPaths,
) -> Path:
    """Merge individual audio segments into one track with correct timing."""
    # Get total video duration from original audio
    total_duration = get_wav_duration(paths.audio_file)
    if total_duration <= 0:
        total_duration = max(s.end for s in segments) + 1

    # Build ffmpeg filter complex to place each segment at its timestamp
    inputs = []
    filter_parts = []
    valid_count = 0

    # Build a list of (segment, audio_path) for valid segments
    valid_segments = []
    for seg in segments:
        adj_path = audio_dir / f"seg_{seg.index:04d}_adj.wav"
        raw_path = audio_dir / f"seg_{seg.index:04d}.wav"
        audio_path = adj_path if adj_path.exists() else raw_path
        if audio_path.exists():
            valid_segments.append((seg, audio_path))

    for i, (seg, audio_path) in enumerate(valid_segments):
        inputs.extend(["-i", str(audio_path)])
        delay_ms = int(seg.start * 1000)

        # Calculate max allowed duration: truncate before next segment starts
        if i < len(valid_segments) - 1:
            next_start = valid_segments[i + 1][0].start
            max_dur = max(next_start - seg.start, 0.1)
        else:
            max_dur = seg.duration

        # adelay to position at correct time, then atrim to prevent overlap
        max_dur_ms = int(max_dur * 1000)
        filter_parts.append(
            f"[{valid_count}]atrim=0:{max_dur},asetpts=PTS-STARTPTS,"
            f"adelay={delay_ms}|{delay_ms}[s{valid_count}]"
        )
        valid_count += 1

    if valid_count == 0:
        print("  [ERROR] No audio segments to merge")
        return paths.audio_zh_merged

    # Mix all delayed streams together
    mix_inputs = "".join(f"[s{i}]" for i in range(valid_count))
    filter_parts.append(f"{mix_inputs}amix=inputs={valid_count}:normalize=0[out]")

    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-t", str(total_duration),
        "-ar", "24000", "-ac", "1",
        str(paths.audio_zh_merged),
    ]

    subprocess.run(cmd, capture_output=True, check=True)
    return paths.audio_zh_merged


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python synthesize.py <work-dir>")
        sys.exit(1)

    work_dir = Path(sys.argv[1])
    vid = work_dir.name
    paths = ProjectPaths(work_dir=work_dir, video_id=vid)
    segments = load_segments(paths.segments_json)
    synthesize(paths, segments)
