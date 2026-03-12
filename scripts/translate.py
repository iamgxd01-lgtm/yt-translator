"""Step 3: Translate English segments to Chinese using DashScope Qwen."""

import json
import os
from pathlib import Path

from utils import (
    ProjectPaths, Segment, save_segments, load_segments,
    segments_to_srt, print_step, ensure_dashscope_key,
)


TRANSLATE_PROMPT = """\
You are a professional video subtitle translator. Translate the following English \
subtitle segments into natural, fluent Chinese.

Rules:
1. Translate naturally — not word-by-word. Use spoken Chinese suitable for video subtitles.
2. Keep translations concise. Each Chinese segment should roughly match the original's \
duration (shown in seconds). Shorter is better than longer.
3. For technical terms (API, GitHub, Python, VS Code, etc.), translate them into Chinese \
or use their common Chinese names. Avoid leaving English words in the Chinese text \
because the output will be read aloud by a Chinese TTS engine. \
For example: "Claude Code" → "Claude Code工具", "opus" → "opus模型", \
"command K" → "快捷键Command K".
4. You MUST translate ALL segments. Do not skip any. Every index must appear in your output.
5. For each segment, also analyze the speaker's emotion and speaking pace from the \
original English text. This will be used to control TTS voice expression.
   - emotion: one of "passionate" (激昂有力), "calm" (平静舒缓), "emphatic" (强调重点), \
"questioning" (疑问), "neutral" (中性平淡)
   - pace: one of "fast", "slow", "normal"
6. Output ONLY a JSON array. No explanation.

Segments to translate:
{segments_json}

Output format:
[
  {{"index": 1, "translated": "中文翻译", "emotion": "passionate", "pace": "fast"}},
  {{"index": 2, "translated": "中文翻译", "emotion": "calm", "pace": "normal"}}
]"""


TRANSLATE_PROMPT_MULTI_SPEAKER = """\
You are a professional video subtitle translator. This video has MULTIPLE SPEAKERS. \
Translate the following English subtitle segments into natural, fluent Chinese.

Video context: {video_context}

Rules:
1. Translate naturally — not word-by-word. Use spoken Chinese suitable for video subtitles.
2. Keep translations concise. Each Chinese segment should roughly match the original's \
duration (shown in seconds). Shorter is better than longer.
3. For technical terms, translate them into Chinese or use their common Chinese names. \
Avoid leaving English words in the Chinese text because the output will be read aloud \
by a Chinese TTS engine.
4. You MUST translate ALL segments. Do not skip any. Every index must appear in your output.
5. For each segment, analyze the speaker's emotion and speaking pace.
   - emotion: one of "passionate", "calm", "emphatic", "questioning", "neutral"
   - pace: one of "fast", "slow", "normal"
6. IMPORTANT — Speaker identification: Analyze the dialogue context to determine WHO is \
speaking in each segment. Assign a short, consistent speaker ID (e.g. "old_man", "child", \
"host", "guest", "narrator"). Use the same ID consistently for the same person throughout. \
Also specify the speaker's gender: "male" or "female".
7. Output ONLY a JSON array. No explanation.

Segments to translate:
{segments_json}

Output format:
[
  {{"index": 1, "translated": "中文翻译", "emotion": "calm", "pace": "normal", "speaker": "old_man", "gender": "male"}},
  {{"index": 2, "translated": "中文翻译", "emotion": "questioning", "pace": "fast", "speaker": "child", "gender": "female"}}
]"""


def _extract_json(content: str) -> str:
    """Extract JSON from LLM response (may be wrapped in ```json ... ```)."""
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0]
    return content


# Module-level dict to collect speaker genders during translation
_speaker_genders: dict[str, str] = {}


def _apply_translation(seg: Segment, t: dict, multi_speaker: bool = False):
    """Apply a single translation result to a segment."""
    seg.translated = t["translated"]
    seg.emotion = t.get("emotion", "neutral")
    seg.pace = t.get("pace", "normal")
    if multi_speaker:
        seg.speaker = t.get("speaker", "")
        if seg.speaker and "gender" in t:
            _speaker_genders[seg.speaker] = t["gender"]


def translate_batch(
    segments: list[Segment],
    batch_size: int = 20,
    multi_speaker: bool = False,
    video_context: str = "",
) -> list[Segment]:
    """Translate segments in batches using Qwen."""
    import dashscope
    from dashscope import Generation

    api_key = ensure_dashscope_key()
    dashscope.api_key = api_key

    mode_label = "multi-speaker" if multi_speaker else "single-speaker"
    print_step(3, 6, f"Translating to Chinese ({mode_label})...")

    # Check if already translated
    if all(s.translated for s in segments):
        print("  [cached] All segments already translated")
        return segments

    # For multi-speaker, use larger batches to give LLM more context for
    # speaker identification (dialogue context helps determine who's talking)
    if multi_speaker:
        batch_size = max(batch_size, 40)

    total_batches = (len(segments) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(segments))
        batch = segments[start:end]

        # Skip if this batch is already translated
        if all(s.translated for s in batch):
            print(f"  Batch {batch_idx+1}/{total_batches}: [cached]")
            continue

        print(f"  Batch {batch_idx+1}/{total_batches}: translating {len(batch)} segments...")

        # Prepare segment data for the prompt
        seg_data = [
            {
                "index": s.index,
                "text": s.text,
                "duration_seconds": round(s.duration, 1),
            }
            for s in batch
        ]

        if multi_speaker:
            prompt = TRANSLATE_PROMPT_MULTI_SPEAKER.format(
                video_context=video_context or "A video with multiple speakers.",
                segments_json=json.dumps(seg_data, ensure_ascii=False, indent=2),
            )
        else:
            prompt = TRANSLATE_PROMPT.format(
                segments_json=json.dumps(seg_data, ensure_ascii=False, indent=2)
            )

        response = Generation.call(
            model="qwen-max",
            messages=[{"role": "user", "content": prompt}],
            result_format="message",
        )

        if response.status_code != 200:
            print(f"  [ERROR] Qwen API error: {response.code} - {response.message}")
            continue

        content = _extract_json(response.output.choices[0].message.content)

        try:
            translations = json.loads(content)
        except json.JSONDecodeError:
            print(f"  [WARN] Failed to parse translation JSON, retrying...")
            continue

        # Apply translations and emotion tags to segments
        trans_map = {t["index"]: t for t in translations}
        for seg in batch:
            if seg.index in trans_map:
                _apply_translation(seg, trans_map[seg.index], multi_speaker)

    # Retry untranslated segments (up to 2 retries)
    for retry in range(2):
        missing = [s for s in segments if not s.translated]
        if not missing:
            break
        print(f"  Retry {retry+1}: {len(missing)} segments still untranslated...")

        seg_data = [
            {"index": s.index, "text": s.text, "duration_seconds": round(s.duration, 1)}
            for s in missing
        ]
        if multi_speaker:
            prompt = TRANSLATE_PROMPT_MULTI_SPEAKER.format(
                video_context=video_context or "A video with multiple speakers.",
                segments_json=json.dumps(seg_data, ensure_ascii=False, indent=2),
            )
        else:
            prompt = TRANSLATE_PROMPT.format(
                segments_json=json.dumps(seg_data, ensure_ascii=False, indent=2)
            )
        response = Generation.call(
            model="qwen-max",
            messages=[{"role": "user", "content": prompt}],
            result_format="message",
        )
        if response.status_code != 200:
            continue

        content = _extract_json(response.output.choices[0].message.content)

        try:
            translations = json.loads(content)
            trans_map = {t["index"]: t for t in translations}
            for seg in missing:
                if seg.index in trans_map:
                    _apply_translation(seg, trans_map[seg.index], multi_speaker)
        except json.JSONDecodeError:
            continue

    # Report results
    translated_count = sum(1 for s in segments if s.translated)
    print(f"  Translated {translated_count}/{len(segments)} segments")

    if multi_speaker:
        speakers = set(s.speaker for s in segments if s.speaker)
        print(f"  Detected speakers: {', '.join(sorted(speakers))}")

    return segments


def translate(
    paths: ProjectPaths,
    segments: list[Segment],
    multi_speaker: bool = False,
    video_context: str = "",
) -> list[Segment]:
    """Main translation entry point with checkpoint support."""
    _speaker_genders.clear()

    segments = translate_batch(
        segments,
        multi_speaker=multi_speaker,
        video_context=video_context,
    )

    # Save checkpoint with translations
    save_segments(segments, paths.segments_json)

    # Save speaker→gender mapping for multi-speaker TTS voice assignment
    if multi_speaker and _speaker_genders:
        speakers_json = paths.work_dir / "speakers.json"
        speakers_json.write_text(
            json.dumps(_speaker_genders, ensure_ascii=False, indent=2)
        )
        print(f"  Saved speaker map: {_speaker_genders}")

    # Also save Chinese SRT file
    srt_content = segments_to_srt(segments, use_translated=True)
    paths.subtitle_zh.write_text(srt_content, encoding="utf-8")
    print(f"  Saved Chinese subtitles: {paths.subtitle_zh}")

    return segments


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python translate.py <work-dir>")
        sys.exit(1)

    work_dir = Path(sys.argv[1])
    vid = work_dir.name
    paths = ProjectPaths(work_dir=work_dir, video_id=vid)
    segments = load_segments(paths.segments_json)
    segments = translate(paths, segments)
    for s in segments[:5]:
        print(f"  [{s.index}] {s.text[:40]} => {s.translated}")
