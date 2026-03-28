# Image to Video Tool

Small local image-to-video app built around free/open model weights from Hugging Face.

## Supported models

- `svd-xt`: `stabilityai/stable-video-diffusion-img2vid-xt`
- `i2vgen-xl`: `ali-vilab/i2vgen-xl`

Both are open-weight image-to-video models. They are free to run locally, but they are compute-heavy and are realistically a GPU task.

## What this project includes

- Reusable Python generation module
- CLI for one-shot video generation
- Gradio web UI
- MP4 export using `diffusers.utils.export_to_video`

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the web UI

```powershell
python app.py
```

Then open the local Gradio URL shown in the terminal.

## Run from CLI

```powershell
python -m src.i2v.cli `
  --image .\examples\input.png `
  --prompt "slow cinematic camera move, soft natural light" `
  --model svd-xt `
  --output .\outputs\sample.mp4
```

## Run on a GPU machine

If you move this repo to a CUDA machine, use the included runner:

```powershell
.\scripts\run_gpu_dancing.ps1
```

Example with the current source image:

```powershell
.\scripts\run_gpu_dancing.ps1 `
  -Image .\data\model.png `
  -Output .\outputs\model_dancing_gpu.mp4 `
  -Model svd-xt
```

The script:

- Fails fast if CUDA is not available
- Stores Hugging Face cache inside the repo
- Uses a GPU-friendly default configuration for a dancing motion clip

## Notes on hardware

- `svd-xt` is usually the best starting point for still-image animation.
- `i2vgen-xl` is another free/open option and can work better for some prompts, but it is also heavy.
- CPU inference is technically possible in some setups, but it is usually too slow to be practical.
- If you have limited VRAM, reduce frame count, decode chunk size, and motion bucket strength.

## Are there free AI models for image-to-video?

Yes. Practical free/open choices include:

- `stabilityai/stable-video-diffusion-img2vid-xt`
- `ali-vilab/i2vgen-xl`
- `camenduru/potat1` style community checkpoints also exist, but quality and maintenance vary

The first two are the most straightforward options for a local tool built with `diffusers`.
