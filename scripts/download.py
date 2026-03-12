"""Step 1: Download YouTube video and extract audio."""

import json
import subprocess
from pathlib import Path

from utils import ProjectPaths, print_step


def fetch_metadata(url: str) -> dict:
    """Fetch video metadata from YouTube without downloading.

    Returns raw yt-dlp metadata dict.
    """
    result = subprocess.run(
        [
            "yt-dlp", "--cookies-from-browser", "chrome",
            "--dump-json", "--no-download", url,
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        err = result.stderr.strip().split("\n")[-1] if result.stderr else "Unknown error"
        print(f"  [ERROR] yt-dlp failed: {err}")
        print("\n  Troubleshooting:")
        print("  1. Open Chrome and visit youtube.com, make sure you're logged in")
        print("  2. Try: yt-dlp --cookies-from-browser chrome --dump-json --no-download <URL>")
        print("  3. If Chrome cookies don't work, export cookies manually:")
        print("     yt-dlp --cookies /path/to/cookies.txt <URL>")
        raise SystemExit(1)
    return json.loads(result.stdout)


def download_video(url: str, paths: ProjectPaths, metadata: dict = None) -> dict:
    """Download video with yt-dlp and extract audio with ffmpeg.

    Returns video metadata dict with title, duration, etc.
    """
    print_step(1, 6, "Downloading video...")

    # Step 1a: Get video metadata (use pre-fetched if available)
    if metadata is None:
        print("  Fetching video info...")
        metadata = fetch_metadata(url)

    paths.video_title = metadata.get("title", paths.video_id)
    duration = metadata.get("duration", 0)
    print(f"  Title: {paths.video_title}")
    print(f"  Duration: {duration}s ({duration//60}m{duration%60}s)")

    # Step 1b: Download video (best mp4)
    if not paths.video_file.exists():
        print("  Downloading video file...")
        subprocess.run(
            [
                "yt-dlp", "--cookies-from-browser", "chrome",
                "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "-o", str(paths.video_file),
                url,
            ],
            check=True,
        )
        print(f"  Saved: {paths.video_file}")
    else:
        print(f"  [cached] {paths.video_file}")

    # Step 1c: Try to download English subtitles from YouTube
    has_subs = False
    if not paths.subtitle_en.exists():
        print("  Trying to fetch YouTube subtitles...")
        sub_result = subprocess.run(
            [
                "yt-dlp", "--cookies-from-browser", "chrome",
                "--write-auto-sub", "--write-sub",
                "--sub-lang", "en",
                "--sub-format", "srt",
                "--skip-download",
                "-o", str(paths.work_dir / "yt_sub"),
                url,
            ],
            capture_output=True, text=True,
        )
        # yt-dlp saves as yt_sub.en.srt
        for candidate in paths.work_dir.glob("yt_sub*.srt"):
            candidate.rename(paths.subtitle_en)
            has_subs = True
            print(f"  Found YouTube subtitles: {paths.subtitle_en}")
            break

        if not has_subs:
            print("  No YouTube subtitles found (will use ASR)")
    else:
        has_subs = True
        print(f"  [cached] {paths.subtitle_en}")

    # Step 1d: Extract audio as WAV (16kHz mono for ASR compatibility)
    if not paths.audio_file.exists():
        print("  Extracting audio...")
        subprocess.run(
            [
                "ffmpeg", "-i", str(paths.video_file),
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                str(paths.audio_file),
            ],
            capture_output=True, check=True,
        )
        print(f"  Saved: {paths.audio_file}")
    else:
        print(f"  [cached] {paths.audio_file}")

    return {
        "title": paths.video_title,
        "duration": duration,
        "has_youtube_subs": has_subs,
    }


if __name__ == "__main__":
    import sys
    from utils import extract_video_id

    if len(sys.argv) < 2:
        print("Usage: python download.py <youtube-url>")
        sys.exit(1)

    url = sys.argv[1]
    vid = extract_video_id(url)
    if not vid:
        print(f"Could not extract video ID from: {url}")
        sys.exit(1)

    output_dir = Path("output") / vid
    paths = ProjectPaths(work_dir=output_dir, video_id=vid)
    meta = download_video(url, paths)
    print(f"\nDone! Metadata: {json.dumps(meta, ensure_ascii=False, indent=2)}")
