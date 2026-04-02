from argparse import ArgumentParser

from loguru import logger


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="mlx-community/fish-audio-s2-pro-bf16",
        help="MLX model path or HuggingFace repo ID",
    )
    parser.add_argument("--theme", type=str, default="light")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    logger.info(f"Loading MLX model: {args.model}")
    from mlx_audio.tts import load_model

    model = load_model(args.model)
    logger.info(f"Model loaded (sample_rate={model.sample_rate})")

    from tools.webui import build_app
    from tools.webui.inference_mlx import get_inference_wrapper_mlx

    inference_fct = get_inference_wrapper_mlx(model)

    app = build_app(inference_fct, args.theme)
    app.launch()
