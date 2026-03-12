"""Step 2b: Clone the original speaker's voice using CosyVoice.

Extracts a voice sample from the original audio, uploads it to DashScope,
and registers a cloned voice. The returned voice_id can then be used in
synthesize.py to generate Chinese TTS in the original speaker's voice.

Flow:
  1. Extract voice sample (first 30-60s of speech) from original audio
  2. Upload sample to DashScope file service
  3. Register cloned voice via VoiceEnrollmentService
  4. Save voice_id for use in synthesis step
"""

import json
import os
import subprocess
from pathlib import Path

import dashscope

from utils import ProjectPaths, ensure_dashscope_key, print_step


CLONE_MODEL = "cosyvoice-clone-v1"
VOICE_PREFIX = "yt"
SAMPLE_DURATION = 30  # seconds of audio to extract


def extract_voice_sample(paths: ProjectPaths, duration: int = SAMPLE_DURATION) -> Path:
    """Extract a voice sample from the original audio.

    Takes the first N seconds of audio, which typically contains
    the speaker's voice for voice cloning.
    """
    sample_path = paths.voice_sample
    if sample_path.exists():
        print(f"  [cached] Voice sample: {sample_path}")
        return sample_path

    source = paths.audio_file
    if not source.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")

    print(f"  Extracting {duration}s voice sample...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(source),
            "-t", str(duration),
            "-ar", "16000", "-ac", "1",
            str(sample_path),
        ],
        capture_output=True, check=True,
    )
    size_kb = sample_path.stat().st_size / 1024
    print(f"  Saved voice sample: {sample_path} ({size_kb:.0f} KB)")
    return sample_path


def _upload_audio(filepath: Path) -> str:
    """Upload audio file to DashScope and return its URL."""
    print(f"  Uploading voice sample to DashScope...")
    resp = dashscope.Files.upload(file_path=str(filepath), purpose="voice_clone")

    if resp.status_code != 200:
        raise RuntimeError(f"File upload failed: {resp.message}")

    file_id = resp.output["uploaded_files"][0]["file_id"]

    # Get the download URL
    file_info = dashscope.Files.get(file_id)
    if file_info.status_code != 200:
        raise RuntimeError(f"Failed to get file URL: {file_info.message}")

    url = file_info.output["url"]
    print(f"  Uploaded: file_id={file_id}")
    return url, file_id


def _register_voice(url: str, video_id: str) -> str:
    """Register a cloned voice with DashScope."""
    from dashscope.audio.tts_v2.enrollment import VoiceEnrollmentService

    print(f"  Registering cloned voice...")
    service = VoiceEnrollmentService()

    # Use video_id as part of prefix (sanitize to lowercase alphanumeric)
    import re
    safe_id = re.sub(r'[^a-z0-9]', '', video_id.lower())[:8]
    prefix = f"{VOICE_PREFIX}{safe_id}"

    voice_id = service.create_voice(
        target_model=CLONE_MODEL,
        prefix=prefix,
        url=url,
    )
    print(f"  Voice registered: {voice_id}")
    return voice_id


def clone_voice(paths: ProjectPaths) -> str:
    """Clone the original speaker's voice and return voice_id.

    The voice_id is saved to a JSON file in the work directory
    for reuse across pipeline runs (checkpoint/resume).

    Returns the voice_id string to use in TTS synthesis.
    """
    print_step(2, 6, "Cloning speaker voice...")

    # Check for cached voice_id
    voice_info_path = paths.work_dir / "voice_clone.json"
    if voice_info_path.exists():
        info = json.loads(voice_info_path.read_text())
        voice_id = info.get("voice_id")
        if voice_id:
            print(f"  [cached] Using cloned voice: {voice_id}")
            return voice_id

    ensure_dashscope_key()
    dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]

    # Step 1: Extract voice sample
    sample_path = extract_voice_sample(paths)

    # Step 2: Upload to DashScope
    url, file_id = _upload_audio(sample_path)

    # Step 3: Register cloned voice
    voice_id = _register_voice(url, paths.video_id)

    # Save voice info for resume
    voice_info_path.write_text(json.dumps({
        "voice_id": voice_id,
        "file_id": file_id,
        "model": CLONE_MODEL,
        "video_id": paths.video_id,
    }, indent=2))
    print(f"  Saved voice info: {voice_info_path}")

    return voice_id


def cleanup_voice(paths: ProjectPaths):
    """Delete the cloned voice from DashScope (optional cleanup)."""
    voice_info_path = paths.work_dir / "voice_clone.json"
    if not voice_info_path.exists():
        return

    info = json.loads(voice_info_path.read_text())
    dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    from dashscope.audio.tts_v2.enrollment import VoiceEnrollmentService
    service = VoiceEnrollmentService()

    voice_id = info.get("voice_id")
    if voice_id:
        try:
            service.delete_voice(voice_id)
            print(f"  Deleted cloned voice: {voice_id}")
        except Exception as e:
            print(f"  [WARN] Could not delete voice: {e}")

    file_id = info.get("file_id")
    if file_id:
        try:
            dashscope.Files.delete(file_id)
            print(f"  Deleted uploaded file: {file_id}")
        except Exception:
            pass


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python clone_voice.py <work-dir>")
        sys.exit(1)

    work_dir = Path(sys.argv[1])
    vid = work_dir.name
    p = ProjectPaths(work_dir=work_dir, video_id=vid)
    voice_id = clone_voice(p)
    print(f"\nCloned voice ID: {voice_id}")
