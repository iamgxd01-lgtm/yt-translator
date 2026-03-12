"""Step 5-6: Compose final video with Chinese audio + background ambience."""

import subprocess
from pathlib import Path

from utils import ProjectPaths, Segment, print_step


def _check_libass() -> bool:
    """Check if ffmpeg has subtitles filter (requires libass)."""
    result = subprocess.run(
        ["ffmpeg", "-filters"], capture_output=True, text=True,
    )
    return "subtitles" in result.stdout


def compose(paths: ProjectPaths, tts_label: str = "") -> Path:
    """Compose final video: original video + Chinese audio + Chinese subtitles.

    Uses ffmpeg to:
    1. Take original video stream
    2. Replace audio with Chinese dubbed audio
    3. Burn Chinese SRT subtitles into video
    """
    print_step(5, 6, "Composing final video...")

    output = paths.get_output_file(label=tts_label)

    if not paths.audio_zh_merged.exists():
        print("  [ERROR] Chinese audio not found. Run synthesize first.")
        return output

    if not paths.subtitle_zh.exists():
        print("  [ERROR] Chinese subtitle not found. Run translate first.")
        return output

    # Use demucs-separated background audio (no English vocals) if available
    bg_audio = paths.audio_bg if paths.audio_bg.exists() else None
    bg_source = "demucs (no vocals)" if bg_audio else "none"

    print(f"  Video:    {paths.video_file}")
    print(f"  Audio:    {paths.audio_zh_merged}")
    print(f"  BG audio: {bg_audio or 'none'} ({bg_source})")
    print(f"  Subtitle: {paths.subtitle_zh}")
    print(f"  Output:   {output}")

    has_libass = _check_libass()

    # Audio filter: mix TTS with background audio (no vocals, 15% volume)
    bg_volume = 0.15
    if bg_audio:
        # Input 0: video, Input 1: TTS, Input 2: background audio (no vocals)
        audio_filter = (
            f"[1:a]aformat=sample_rates=24000:channel_layouts=mono[tts];"
            f"[2:a]aformat=sample_rates=24000:channel_layouts=mono,"
            f"volume={bg_volume}[bg];"
            f"[tts][bg]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        bg_inputs = ["-i", str(bg_audio)]
    else:
        # No background audio, use TTS only
        audio_filter = "[1:a]aformat=sample_rates=24000:channel_layouts=mono[aout]"
        bg_inputs = []

    if has_libass:
        sub_path = str(paths.subtitle_zh.resolve())
        sub_escaped = sub_path.replace("\\", "/").replace(":", "\\:")
        subtitle_filter = (
            f"subtitles='{sub_escaped}'"
            f":force_style='FontSize=16,FontName=PingFang SC,"
            f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
            f"Outline=2,Shadow=1,MarginV=25'"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", str(paths.video_file),
            "-i", str(paths.audio_zh_merged),
            *bg_inputs,
            "-filter_complex", audio_filter,
            "-map", "0:v", "-map", "[aout]",
            "-vf", subtitle_filter,
            "-c:v", "libx264", "-crf", "20", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(output),
        ]
    else:
        print("  [INFO] libass not found, using soft subtitles (toggle in player)")
        sub_input = ["-i", str(paths.subtitle_zh)]
        # Subtitle is input 2 or 3 depending on whether we have bg audio
        sub_idx = 3 if bg_audio else 2
        cmd = [
            "ffmpeg", "-y",
            "-i", str(paths.video_file),
            "-i", str(paths.audio_zh_merged),
            *bg_inputs,
            *sub_input,
            "-filter_complex", audio_filter,
            "-map", "0:v",
            "-map", "[aout]",
            "-map", f"{sub_idx}:0",
            "-c:v", "libx264", "-crf", "20", "-preset", "medium",
            "-c:a", "aac", "-b:a", "192k",
            "-c:s", "mov_text",
            "-metadata:s:s:0", "language=chi",
            "-shortest",
            str(output),
        ]

    print("\n  Running ffmpeg...")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  [ERROR] ffmpeg failed:")
        # Print last 10 lines of error
        err_lines = result.stderr.strip().split("\n")
        for line in err_lines[-10:]:
            print(f"    {line}")
        return output

    # Check output file size
    if output.exists():
        size_mb = output.stat().st_size / (1024 * 1024)
        print(f"\n  Output: {output}")
        print(f"  Size: {size_mb:.1f} MB")
    else:
        print("  [ERROR] Output file not created")

    return output


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python compose.py <work-dir>")
        sys.exit(1)

    work_dir = Path(sys.argv[1])
    vid = work_dir.name
    paths = ProjectPaths(work_dir=work_dir, video_id=vid)
    compose(paths)
