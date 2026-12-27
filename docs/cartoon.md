# Cartoon story renderer (test)

Renders one hand-authored 40-second story, "Three Blinks". It is not yet connected to the
topic or script generator, so every run produces the same story.

## Run it on GitHub
Push to `feature/cartoon-style`. The "Cartoon test render" workflow starts, and the MP4 is
under the run's **Artifacts**. Nothing is uploaded to YouTube.

## Dependencies
- Python 3.12 and `requirements-cartoon.txt`
- System packages: `ffmpeg`, `fonts-dejavu-core`
- No API keys or paid services

## Model files
From the `model-files-v1.0` release of github.com/thewh1teagle/kokoro-onnx (checksums in
`cartoon-models.sha256`): `kokoro-v1.0.onnx` (about 326 MB) and `voices-v1.0.bin` (about 28 MB).

## Licences
Kokoro model: Apache-2.0. kokoro-onnx: MIT. Its phonemizer and eSpeak NG dependencies: GPL.

## Before using it daily
1. Define a story format (sets, actions, lines) that the script generator can fill.
2. Draw enough sets and actions for stories to differ.
3. Validate narration length and fall back to the existing generator on failure.
4. Only then change `daily-video.yml`, keeping the `30 2 * * *` cron and `UPLOAD: "false"`.
