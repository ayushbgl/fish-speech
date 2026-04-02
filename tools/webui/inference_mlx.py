import html
from functools import partial
from pathlib import Path
from typing import Any, Callable

import librosa
import mlx.core as mx
import numpy as np
from loguru import logger

from fish_speech.i18n import i18n
from fish_speech.utils.file import AUDIO_EXTENSIONS, list_files, read_ref_text


def inference_wrapper_mlx(
    text,
    reference_id,
    reference_audio,
    reference_text,
    max_new_tokens,
    chunk_length,
    top_p,
    repetition_penalty,
    temperature,
    seed,
    use_memory_cache,
    model,
):
    """
    MLX inference wrapper for the Gradio interface.
    Same signature as the PyTorch version, but uses mlx-audio model.generate().
    """

    if not text or not text.strip():
        return None, build_html_error_message("Please enter some text.")

    try:
        # Handle seed
        if seed and int(seed) != 0:
            mx.random.seed(int(seed))

        # Resolve reference audio
        ref_audio_mx = None
        ref_text = None

        if reference_id and reference_id.strip():
            ref_audio_mx, ref_text = _load_reference_by_id(
                reference_id.strip(), model.sample_rate
            )
        elif reference_audio:
            audio_np, _ = librosa.load(reference_audio, sr=model.sample_rate, mono=True)
            ref_audio_mx = mx.array(audio_np)
            ref_text = reference_text if reference_text else None

        # Generate audio
        segments = []
        sample_rate = model.sample_rate

        for result in model.generate(
            text=text,
            ref_audio=ref_audio_mx,
            ref_text=ref_text,
            max_tokens=int(max_new_tokens) if int(max_new_tokens) > 0 else 1024,
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            chunk_length=int(chunk_length),
        ):
            audio_np = np.array(result.audio)
            segments.append(audio_np)
            sample_rate = result.sample_rate
            logger.info(
                f"Segment {result.segment_idx}: {result.audio_duration}, "
                f"RTF: {result.real_time_factor:.2f}, "
                f"peak mem: {result.peak_memory_usage:.2f} GB"
            )

        if not segments:
            return None, build_html_error_message("No audio generated.")

        combined = np.concatenate(segments)
        return (sample_rate, combined), None

    except Exception as e:
        logger.exception("MLX inference error")
        return None, build_html_error_message(str(e))


def _load_reference_by_id(ref_id: str, sample_rate: int):
    """Load reference audio and text from references/{id}/ directory."""
    ref_dir = Path("references") / ref_id
    if not ref_dir.exists():
        raise FileNotFoundError(f"Reference '{ref_id}' not found in references/")

    audio_files = list_files(ref_dir, AUDIO_EXTENSIONS, recursive=True, sort=False)
    if not audio_files:
        raise FileNotFoundError(f"No audio files in references/{ref_id}/")

    # Use first audio file
    audio_path = audio_files[0]
    audio_np, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    ref_audio = mx.array(audio_np)

    # Load corresponding .lab text
    lab_path = audio_path.with_suffix(".lab")
    ref_text = read_ref_text(str(lab_path)) if lab_path.exists() else None

    return ref_audio, ref_text


def build_html_error_message(error: Any) -> str:
    error_str = str(error) if error is not None else "Unknown error"
    return f"""
    <div style="color: red;
    font-weight: bold;">
        {html.escape(error_str)}
    </div>
    """


def get_inference_wrapper_mlx(model) -> Callable:
    """Bind the MLX model to the inference wrapper."""
    return partial(inference_wrapper_mlx, model=model)
