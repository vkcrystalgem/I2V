param(
    [string]$Image = "data/model.png",
    [string]$Output = "outputs/model_dancing_gpu.mp4",
    [ValidateSet("svd-xt", "i2vgen-xl")]
    [string]$Model = "svd-xt",
    [string]$Prompt = "full body dancing, energetic motion, smooth camera movement",
    [string]$NegativePrompt = "blurry, distorted limbs, duplicate body parts, warped hands",
    [int]$Frames = 16,
    [int]$Fps = 8,
    [int]$Steps = 20,
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:HF_HOME = Join-Path $repoRoot ".hf-cache"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $env:HF_HOME "hub"

New-Item -ItemType Directory -Force -Path $env:HUGGINGFACE_HUB_CACHE | Out-Null
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Output) | Out-Null

Write-Host "Checking CUDA availability..."
python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "CUDA is not available. Move this repo to a GPU machine before running this script."
}

Write-Host "Generating video with model '$Model'..."

$args = @(
    "-m", "src.i2v.cli",
    "--image", $Image,
    "--output", $Output,
    "--model", $Model,
    "--prompt", $Prompt,
    "--negative-prompt", $NegativePrompt,
    "--num-frames", $Frames,
    "--fps", $Fps,
    "--num-inference-steps", $Steps,
    "--seed", $Seed
)

if ($Model -eq "svd-xt") {
    $args += @(
        "--motion-bucket-id", "180",
        "--noise-aug-strength", "0.05",
        "--decode-chunk-size", "4"
    )
} else {
    $args += @(
        "--guidance-scale", "7.0"
    )
}

python @args

Write-Host "Done. Output: $Output"
