"""Step 2: Transcribe audio to text segments with timestamps.

Strategy:
  1. If YouTube subtitles exist (from download step), parse them directly
  2. Otherwise, use DashScope Paraformer real-time ASR on local audio file
"""

import os
from pathlib import Path

from utils import (
    ProjectPaths, Segment, parse_srt_file, save_segments,
    print_step, ensure_dashscope_key,
)


def transcribe_from_youtube_subs(paths: ProjectPaths) -> list[Segment]:
    """Parse existing YouTube subtitles into segments."""
    print("  Using YouTube auto-generated subtitles...")
    segments = parse_srt_file(paths.subtitle_en)
    print(f"  Parsed {len(segments)} segments")
    return segments


def transcribe_with_paraformer(paths: ProjectPaths) -> list[Segment]:
    """Use DashScope Paraformer ASR to transcribe local audio."""
    import dashscope
    from dashscope.audio.asr import Recognition, RecognitionCallback, RecognitionResult

    api_key = ensure_dashscope_key()
    dashscope.api_key = api_key

    print("  Transcribing with Paraformer (this may take a while)...")

    collected_sentences = []

    class MyCallback(RecognitionCallback):
        def on_event(self, result: RecognitionResult):
            sentence = result.get_sentence()
            if sentence and sentence.get("end_time") is not None:
                collected_sentences.append(sentence)

        def on_complete(self):
            pass

        def on_error(self, result: RecognitionResult):
            print(f"  [ASR Error] {result}")

    callback = MyCallback()
    recognition = Recognition(
        model="paraformer-v2",
        callback=callback,
        format="wav",
        sample_rate=16000,
        language_hints=["en"],
    )
    recognition.call(file=str(paths.audio_file))

    # Convert ASR results to Segment objects
    segments = []
    for i, sent in enumerate(collected_sentences, 1):
        text = sent.get("text", "").strip()
        if not text:
            continue
        start_ms = sent.get("begin_time", 0)
        end_ms = sent.get("end_time", 0)
        segments.append(Segment(
            index=i,
            start=start_ms / 1000.0,
            end=end_ms / 1000.0,
            text=text,
        ))

    print(f"  Transcribed {len(segments)} segments")
    return segments


def transcribe(paths: ProjectPaths, has_youtube_subs: bool) -> list[Segment]:
    """Main transcription entry point."""
    print_step(2, 6, "Transcribing audio...")

    # Check for cached segments
    if paths.segments_json.exists():
        from utils import load_segments
        segments = load_segments(paths.segments_json)
        if segments and segments[0].text:
            print(f"  [cached] {len(segments)} segments from {paths.segments_json}")
            return segments

    if has_youtube_subs and paths.subtitle_en.exists():
        segments = transcribe_from_youtube_subs(paths)
    else:
        segments = transcribe_with_paraformer(paths)

    # Save checkpoint
    save_segments(segments, paths.segments_json)
    print(f"  Saved segments to {paths.segments_json}")

    return segments


if __name__ == "__main__":
    import sys
    from utils import extract_video_id

    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <work-dir> [--no-youtube-subs]")
        sys.exit(1)

    work_dir = Path(sys.argv[1])
    has_yt = "--no-youtube-subs" not in sys.argv
    vid = work_dir.name
    paths = ProjectPaths(work_dir=work_dir, video_id=vid)
    segments = transcribe(paths, has_youtube_subs=has_yt)
    for s in segments[:5]:
        print(f"  [{s.start:.1f}-{s.end:.1f}] {s.text[:80]}")
