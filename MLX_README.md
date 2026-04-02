# Fish Speech MLX WebUI

Run the Fish Speech TTS model natively on Apple Silicon using MLX acceleration.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.12+
- ~8 GB free memory (model loads into unified memory)

## New M1 Mac Setup (from scratch)

### 1. Install Homebrew (if not installed)

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

### 2. Install system dependencies

```bash
brew install python@3.12 ffmpeg portaudio git git-lfs
```

### 3. Clone the repo

```bash
git clone https://github.com/ayushbgl/fish-speech.git
cd fish-speech
```

### 4. Create virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 5. Install the package and MLX dependencies

```bash
pip install -e .
pip install mlx mlx-audio mlx-lm
```

## Running the MLX WebUI

```bash
source .venv/bin/activate
python tools/run_webui_mlx.py
```

Open **http://127.0.0.1:7860** in your browser.

The default model (`mlx-community/fish-audio-s2-pro-bf16`) is downloaded automatically from HuggingFace on first run.

### Options

```
--model <repo>   HuggingFace model ID (default: mlx-community/fish-audio-s2-pro-bf16)
--theme <theme>  UI theme: light or dark (default: light)
```

Example with dark theme:

```bash
python tools/run_webui_mlx.py --theme dark
```

## Using Reference Audio

To clone a voice, place reference audio in `references/<id>/`:

```
references/
  my_speaker/
    sample.wav       # 5-10 seconds of clean speech
    sample.lab       # transcript of the audio (optional but recommended)
```

Then enter `my_speaker` in the **Reference ID** field in the UI.

You can also upload reference audio directly through the UI.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: mlx` | `pip install mlx mlx-audio mlx-lm` |
| `ModuleNotFoundError: gradio` | `pip install -e .` (installs all base deps) |
| Port 7860 already in use | Kill the existing process: `lsof -i :7860` then `kill <PID>` |
| Slow first run | Model is downloading from HuggingFace (~5-10 GB). Subsequent runs use cache. |
| Out of memory | Close other apps. The model needs ~8 GB of unified memory. |
