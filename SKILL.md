---
name: yt-translator
description: >
  YouTube 视频中文翻译配音工具。给一个 YouTube 链接，自动完成英文转写、中文翻译、
  AI 配音、字幕烧录，输出可直接发布的中文版视频。
  支持多种 TTS 引擎（Edge TTS / CosyVoice / Qwen3-TTS），支持单人和多人对话视频，
  支持原声克隆。断点续传，失败后重跑即可恢复。
  触发场景：用户分享 YouTube 链接并想翻译/配音/加中文字幕，
  或说"翻译这个视频"、"给视频配中文音"、"translate this video"、"dub this into Chinese"、
  "帮我把这个视频翻译成中文"、"YouTube 中文配音"、"视频本地化"。
  即使用户只是贴了一个 YouTube 链接并问"能不能翻译成中文"，也应触发此 skill。
compatibility: >
  Requires: Python 3.10+, yt-dlp, ffmpeg, demucs.
  Python packages: dashscope, pysrt, numpy, torch (for demucs).
  API: DASHSCOPE_API_KEY (阿里云 DashScope).
  Optional: Node.js (for edge-tts WebSocket 模式).
---

# YouTube Video Translator

给一个 YouTube 链接，输出一个中文配音 + 中文字幕的视频。

## When to Trigger

Activate when the user:
- Shares a YouTube URL and mentions translating, dubbing, Chinese, or subtitles
- Says "翻译这个视频"、"给这个视频配中文"、"translate this video" or similar
- Asks to add Chinese subtitles or voiceover to a video
- Pastes a YouTube URL and asks "能翻成中文吗" or "help me localize this"

## Pre-flight Checks

Before running the pipeline, verify these dependencies are available:

1. **DASHSCOPE_API_KEY** environment variable:
   ```bash
   echo $DASHSCOPE_API_KEY
   ```
   If not set, guide the user:
   - Visit https://bailian.console.aliyun.com/
   - Enable DashScope service (free tier available)
   - Copy API Key and set: `export DASHSCOPE_API_KEY="sk-xxx"`

2. **yt-dlp**: `which yt-dlp` (install: `brew install yt-dlp`)

3. **ffmpeg**: `which ffmpeg` (install: `brew install ffmpeg`)

4. **Python packages**: `pip install dashscope pysrt numpy demucs`

## Execution

Extract the YouTube URL from the user's message, then run:

```bash
cd <skill-directory>
python3 scripts/pipeline.py "<youtube-url>"
```

### Optional Arguments

```bash
# Specify output directory
python3 scripts/pipeline.py "<url>" /path/to/output

# Choose TTS engine: edge (default) | cosyvoice | cosyvoice-v3 | qwen3-tts
python3 scripts/pipeline.py "<url>" ./output edge

# Override speaker gender: male | female (default: auto-detect from audio pitch)
python3 scripts/pipeline.py "<url>" ./output edge male

# Multi-speaker mode (for dialogue/interview videos)
python3 scripts/pipeline.py "<url>" --multi-speaker
```

### Pipeline Steps

The pipeline runs 6 steps automatically:
1. **Download** — video + audio extraction (yt-dlp + ffmpeg), fetch YouTube subtitles if available
2. **Transcribe** — English speech recognition (YouTube subs or Paraformer ASR fallback)
3. **Separate BGM** — isolate background audio from vocals (demucs)
4. **Translate** — English → Chinese via Qwen LLM, with emotion/pace analysis per segment
5. **Synthesize** — Chinese TTS audio with emotion control and duration matching
6. **Compose** — burn Chinese subtitles, mix TTS + background audio, output MP4

## TTS Engines

| Engine | Quality | Cost | Note |
|--------|---------|------|------|
| `edge` | High | Free | Microsoft Edge TTS, needs local API server (`scripts/edge_tts_server.py`) |
| `qwen3-tts` | Best | ¥0.8/万字 | DashScope Qwen3-TTS-Flash |
| `cosyvoice-v3` | High | ¥0.4/万字 | DashScope CosyVoice v3 |
| `cosyvoice` | Good | ¥0.2/万字 | DashScope CosyVoice v1, best for multi-speaker (14 voices) |

## Output

- Final video: `./output/{chinese-title}/` directory
- Chinese subtitles: `subtitle_zh.srt`
- Work directory contains intermediate files (segments.json, audio clips, etc.)

## Error Handling

If the pipeline fails:
1. Read the error output to identify which step failed
2. Check the work directory for intermediate files (the pipeline supports resume)
3. Common issues:
   - **yt-dlp download fails**: Check network/VPN, try `--cookies-from-browser chrome`
   - **No subtitles found**: The pipeline falls back to Paraformer ASR automatically
   - **TTS fails**: Check DASHSCOPE_API_KEY is valid and has quota
   - **ffmpeg subtitle error**: Ensure subtitle file encoding is UTF-8
   - **demucs fails**: Ensure torch is installed (`pip install torch`)

## Resuming

The pipeline saves checkpoints at each step. If it fails midway, simply re-run
the same command — it will skip completed steps and resume from where it stopped.

## Features

- **Auto gender detection**: Analyzes audio pitch to choose male/female voice
- **Multi-speaker mode**: Auto-identifies speakers in dialogue videos, assigns distinct voices
- **Emotion-aware TTS**: Detects emotion (passionate/calm/emphatic/questioning) and adjusts voice
- **Background music preservation**: Uses demucs to separate BGM and remix at 15% volume
- **Chinese folder names**: Auto-generates Chinese project folder names from video titles
- **Checkpoint/resume**: Every step saves state; re-run to continue from failure point
