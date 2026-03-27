from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from diffusers import I2VGenXLPipeline, StableVideoDiffusionPipeline
from diffusers.utils import export_to_video, load_image
from PIL import Image


ModelName = Literal["svd-xt", "i2vgen-xl"]


@dataclass(frozen=True)
class ModelConfig:
    key: ModelName
    repo_id: str
    description: str


MODEL_CONFIGS: dict[ModelName, ModelConfig] = {
    "svd-xt": ModelConfig(
        key="svd-xt",
        repo_id="stabilityai/stable-video-diffusion-img2vid-xt",
        description="Stable Video Diffusion XT, good default for animating a still image.",
    ),
    "i2vgen-xl": ModelConfig(
        key="i2vgen-xl",
        repo_id="ali-vilab/i2vgen-xl",
        description="I2VGen-XL, another open image-to-video model with prompt guidance.",
    ),
}


class ImageToVideoGenerator:
    def __init__(self, model_name: ModelName = "svd-xt") -> None:
        self.model_name = model_name
        self.model_config = MODEL_CONFIGS[model_name]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipeline = self._load_pipeline()

    def _load_pipeline(self):
        load_kwargs = {"torch_dtype": self.dtype}
        if self.device == "cuda":
            load_kwargs["variant"] = "fp16"

        if self.model_name == "svd-xt":
            pipeline = StableVideoDiffusionPipeline.from_pretrained(
                self.model_config.repo_id,
                **load_kwargs,
            )
        elif self.model_name == "i2vgen-xl":
            pipeline = I2VGenXLPipeline.from_pretrained(
                self.model_config.repo_id,
                **load_kwargs,
            )
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")

        if self.device == "cuda":
            if hasattr(pipeline, "enable_model_cpu_offload"):
                pipeline.enable_model_cpu_offload()
            else:
                pipeline = pipeline.to(self.device)
            if hasattr(pipeline, "enable_vae_slicing"):
                pipeline.enable_vae_slicing()
        else:
            pipeline = pipeline.to(self.device)

        return pipeline

    def generate(
        self,
        image_path: str | Path,
        output_path: str | Path,
        prompt: str = "",
        negative_prompt: str = "",
        num_frames: int = 25,
        fps: int = 8,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
        decode_chunk_size: int = 8,
        seed: int = 42,
    ) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        image = self._prepare_image(image_path)
        generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.inference_mode():
            if self.model_name == "svd-xt":
                result = self.pipeline(
                    image=image,
                    decode_chunk_size=decode_chunk_size,
                    generator=generator,
                    motion_bucket_id=motion_bucket_id,
                    noise_aug_strength=noise_aug_strength,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                )
            else:
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    image=image,
                    generator=generator,
                    guidance_scale=guidance_scale,
                    num_frames=num_frames,
                    num_inference_steps=num_inference_steps,
                )

        frames = result.frames[0]
        export_to_video(frames, str(output), fps=fps)
        return output

    @staticmethod
    def _prepare_image(image_path: str | Path) -> Image.Image:
        image = load_image(str(image_path)).convert("RGB")

        width, height = image.size
        width -= width % 64
        height -= height % 64
        if width == 0 or height == 0:
            raise ValueError("Input image is too small after resizing constraints.")

        return image.resize((width, height))
