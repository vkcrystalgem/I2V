from __future__ import annotations

import argparse
from pathlib import Path

from .generator import MODEL_CONFIGS, ImageToVideoGenerator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a video from a still image.")
    parser.add_argument("--image", required=True, help="Path to the source image.")
    parser.add_argument("--output", default="outputs/output.mp4", help="Output video path.")
    parser.add_argument("--model", choices=MODEL_CONFIGS.keys(), default="svd-xt")
    parser.add_argument("--prompt", default="", help="Prompt used by prompt-aware models.")
    parser.add_argument("--negative-prompt", default="", help="Negative prompt for prompt-aware models.")
    parser.add_argument("--num-frames", type=int, default=25)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--motion-bucket-id", type=int, default=127)
    parser.add_argument("--noise-aug-strength", type=float, default=0.02)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--decode-chunk-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    generator = ImageToVideoGenerator(model_name=args.model)
    output = generator.generate(
        image_path=Path(args.image),
        output_path=Path(args.output),
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_frames=args.num_frames,
        fps=args.fps,
        motion_bucket_id=args.motion_bucket_id,
        noise_aug_strength=args.noise_aug_strength,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        decode_chunk_size=args.decode_chunk_size,
        seed=args.seed,
    )
    print(output)


if __name__ == "__main__":
    main()
