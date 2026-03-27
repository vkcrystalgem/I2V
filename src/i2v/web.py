from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import gradio as gr

from .generator import MODEL_CONFIGS, ImageToVideoGenerator

_GENERATOR_CACHE: dict[str, ImageToVideoGenerator] = {}


def _get_generator(model_name: str) -> ImageToVideoGenerator:
    generator = _GENERATOR_CACHE.get(model_name)
    if generator is None:
        generator = ImageToVideoGenerator(model_name=model_name)
        _GENERATOR_CACHE[model_name] = generator
    return generator


def _generate_video(
    image_path: str,
    model_name: str,
    prompt: str,
    negative_prompt: str,
    num_frames: int,
    fps: int,
    motion_bucket_id: int,
    noise_aug_strength: float,
    guidance_scale: float,
    num_inference_steps: int,
    decode_chunk_size: int,
    seed: int,
) -> str:
    if not image_path:
        raise gr.Error("Upload an input image first.")

    with NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file:
        output_path = Path(temp_file.name)

    generator = _get_generator(model_name)
    generated_path = generator.generate(
        image_path=image_path,
        output_path=output_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_frames=num_frames,
        fps=fps,
        motion_bucket_id=motion_bucket_id,
        noise_aug_strength=noise_aug_strength,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        decode_chunk_size=decode_chunk_size,
        seed=seed,
    )
    return str(generated_path)


def create_app() -> gr.Blocks:
    with gr.Blocks(title="Image to Video Tool") as demo:
        gr.Markdown(
            """
            # Image to Video Tool
            Free/open image-to-video generation using local Hugging Face models.
            """
        )

        with gr.Row():
            image = gr.Image(type="filepath", label="Input image")
            video = gr.Video(label="Generated video")

        with gr.Row():
            model_name = gr.Dropdown(
                choices=list(MODEL_CONFIGS.keys()),
                value="svd-xt",
                label="Model",
            )
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="Optional for SVD, recommended for I2VGen-XL",
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt",
                placeholder="Optional",
            )

        with gr.Row():
            num_frames = gr.Slider(8, 49, value=25, step=1, label="Frames")
            fps = gr.Slider(4, 16, value=8, step=1, label="FPS")
            seed = gr.Number(value=42, precision=0, label="Seed")

        with gr.Accordion("Advanced settings", open=False):
            motion_bucket_id = gr.Slider(1, 255, value=127, step=1, label="Motion bucket")
            noise_aug_strength = gr.Slider(0.0, 0.5, value=0.02, step=0.01, label="Noise augmentation")
            guidance_scale = gr.Slider(1.0, 12.0, value=7.5, step=0.5, label="Guidance scale")
            num_inference_steps = gr.Slider(10, 75, value=25, step=1, label="Inference steps")
            decode_chunk_size = gr.Slider(1, 16, value=8, step=1, label="Decode chunk size")

        generate_button = gr.Button("Generate video", variant="primary")
        generate_button.click(
            fn=_generate_video,
            inputs=[
                image,
                model_name,
                prompt,
                negative_prompt,
                num_frames,
                fps,
                motion_bucket_id,
                noise_aug_strength,
                guidance_scale,
                num_inference_steps,
                decode_chunk_size,
                seed,
            ],
            outputs=video,
        )

    return demo
