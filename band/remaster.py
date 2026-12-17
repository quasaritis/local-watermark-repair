"""Re-synthesise the tones of the frame under a tile ControlNet

The payload of a spread spectrum watermark is carried by the local means of the frame, so every
perturbation that keeps those means, from JPEG to halftoning to upscaling, leaves it readable. A
diffusion pass replaces the means with freshly sampled ones. A tile ControlNet keeps the geometry
of the picture pinned to the source, so the same scene, the same subjects and the same composition
survive while every patch of the frame is repainted
"""

import argparse
import logging
import math
import os
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

from sinthid_remover import compute_stats, load_image, merge_alpha, read_color_image, requantize_jpeg, save_result

LOGGER = logging.getLogger("sinthid_remaster")

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_CONTROLNET = "lllyasviel/control_v11f1e_sd15_tile"
DEFAULT_PROMPT = "a photograph, natural light, sharp focus, fine detail, realistic textures"
DEFAULT_NEGATIVE_PROMPT = "illustration, painting, cartoon, blurry, low quality, watermark, text"
DEFAULT_STRENGTH = 0.6
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 7.0
DEFAULT_CONTROLNET_SCALE = 1.0
DISABLED_CONTROLNET_SCALE = 0.0
DEFAULT_TILE_SIZE = 640
DEFAULT_OVERLAP = 96
DEFAULT_SEED = 20251008
DEFAULT_CONTROL_BLUR = 1.0
DEFAULT_CONTROL_MODE = "tile"
DEFAULT_PRE_BLUR = 0.0
DEFAULT_CANNY_LOW = 60
DEFAULT_CANNY_HIGH = 160
DEFAULT_CANNY_BLUR = 1.2
CONTROL_MODES = ("tile", "canny", "none")
DEFAULT_ROUNDS = 1
DEFAULT_POST_JPEG_QUALITY = 100
TILE_ALIGNMENT = 8
WINDOW_FLOOR = 0.0
MIN_BLEND_WEIGHT = np.finfo(np.float64).tiny
EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def resolve_device():
    if not torch.cuda.is_available():
        raise RuntimeError("This mode needs a CUDA-enabled PyTorch installation.")
    print("CUDA:", torch.cuda.get_device_name(), flush=True)
    return torch.device("cuda")


def resolve_dtype(device):
    return torch.float16


def load_pipeline(model: str, controlnet: str, device: torch.device) -> StableDiffusionControlNetImg2ImgPipeline:
    """Load the image to image pipeline with the tile ControlNet

    Args:
        model: base model repository or path
        controlnet: ControlNet repository or path
        device: torch device to run on

    Returns:
        Ready pipeline with the safety checker disabled
    """
    dtype = resolve_dtype(device)
    control = ControlNetModel.from_pretrained(controlnet, torch_dtype=dtype, variant="fp16", local_files_only=True, use_safetensors=True)
    pipeline = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        model,
        controlnet=control, local_files_only=True, use_safetensors=True, feature_extractor=None,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipeline.set_progress_bar_config(disable=True)
    pipeline.vae.enable_tiling()
    pipeline.vae.enable_slicing()
    pipeline.enable_model_cpu_offload(device="cuda")
    return pipeline


def build_control_image(
    tile: Image.Image,
    mode: str,
    control_blur: float,
    canny_low: int,
    canny_high: int,
) -> Image.Image:
    """Build the geometry conditioning image for a tile

    Args:
        tile: source tile in RGB mode
        mode: conditioning kind, `tile` keeps tones, `canny` keeps edges, `none` disables conditioning
        control_blur: blur radius applied before the conditioning is derived
        canny_low: lower hysteresis threshold of the edge detector
        canny_high: upper hysteresis threshold of the edge detector

    Returns:
        Conditioning image in RGB mode
    """
    prepared = tile
    if control_blur > 0.0:
        prepared = prepared.filter(ImageFilter.GaussianBlur(radius=control_blur))
    if mode != "canny":
        return prepared
    gray = np.asarray(prepared.convert("L"), dtype=np.uint8)
    smoothed = cv2.GaussianBlur(gray, (5, 5), DEFAULT_CANNY_BLUR)
    edges = cv2.Canny(smoothed, canny_low, canny_high)
    return Image.fromarray(np.stack((edges, edges, edges), axis=2))


def build_windows(length: int, tile: int, step: int) -> List[int]:
    """Compute tile start positions covering a dimension

    Args:
        length: dimension length in pixels
        tile: tile size in pixels
        step: distance between tile starts

    Returns:
        Sorted start positions, the last one always reaches the end
    """
    if tile >= length:
        return [0]
    positions = list(range(0, max(1, length - tile) + 1, step))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


def build_weight_map(height: int, width: int, overlap: int) -> np.ndarray:
    """Build a separable feathering window for tile blending

    Args:
        height: tile height
        width: tile width
        overlap: length of the ramp applied to every side

    Returns:
        Float array of shape (height, width) with values within [0, 1]
    """
    rows = build_ramp(length=height, overlap=overlap)
    cols = build_ramp(length=width, overlap=overlap)
    return rows[:, np.newaxis] * cols[np.newaxis, :]


def build_ramp(length: int, overlap: int) -> np.ndarray:
    """Build a one dimensional ramp that fades in and out over the overlap

    Args:
        length: ramp length
        overlap: length of the fade on each side

    Returns:
        Float array of shape (length,)
    """
    effective = min(overlap, max(1, length // 2))
    ramp = np.ones(length, dtype=np.float64)
    for index in range(effective):
        factor = 0.5 * (1.0 - math.cos(math.pi * (index + 1) / (effective + 1)))
        ramp[index] = max(WINDOW_FLOOR, factor)
        ramp[length - 1 - index] = max(WINDOW_FLOOR, factor)
    return ramp


def run_tile(
    pipeline: StableDiffusionControlNetImg2ImgPipeline,
    tile: Image.Image,
    control_mode: str,
    control_blur: float,
    canny_low: int,
    canny_high: int,
    prompt: str,
    negative_prompt: str,
    strength: float,
    steps: int,
    guidance: float,
    controlnet_scale: float,
    seed: int,
    device: torch.device,
) -> Image.Image:
    """Run one tile through the pipeline

    Args:
        pipeline: loaded pipeline
        tile: tile in RGB mode, side divisible by eight
        control_mode: conditioning kind, `tile`, `canny` or `none`
        control_blur: blur radius applied before the conditioning is derived
        canny_low: lower hysteresis threshold of the edge detector
        canny_high: upper hysteresis threshold of the edge detector
        prompt: text description of the picture
        negative_prompt: text description of unwanted content
        strength: share of the denoising trajectory applied to the tile
        steps: number of inference steps
        guidance: classifier free guidance scale
        controlnet_scale: how strictly the tile geometry is preserved
        seed: seed of the tile
        device: torch device holding the pipeline

    Returns:
        Repainted tile of the source size
    """
    control_image = build_control_image(tile, control_mode, control_blur, canny_low, canny_high)
    conditioning_scale = DISABLED_CONTROLNET_SCALE if control_mode == "none" else controlnet_scale
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=tile,
        control_image=control_image,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance,
        controlnet_conditioning_scale=conditioning_scale,
        generator=generator,
        width=tile.width,
        height=tile.height,
    )
    return result.images[0]


def validate_tiling(tile_size: int, overlap: int) -> None:
    """Validate overlap against the tile size used by the model

    Args:
        tile_size: requested tile side in pixels
        overlap: requested tile overlap in pixels

    Raises:
        ValueError: when tiles are too small or overlap leaves gaps or no usable step
    """
    if tile_size < TILE_ALIGNMENT:
        raise ValueError(f"tile must be at least {TILE_ALIGNMENT} pixels")
    aligned_tile = tile_size - tile_size % TILE_ALIGNMENT
    if overlap < 0 or overlap >= aligned_tile:
        raise ValueError("overlap must be non-negative and smaller than the aligned tile")


def remaster_frame(
    pipeline: StableDiffusionControlNetImg2ImgPipeline,
    image: Image.Image,
    prompt: str,
    negative_prompt: str,
    strength: float,
    steps: int,
    guidance: float,
    controlnet_scale: float,
    tile_size: int,
    overlap: int,
    control_mode: str,
    control_blur: float,
    canny_low: int,
    canny_high: int,
    pre_blur: float,
    seed: int,
    device: torch.device,
    round_index: int = 0,
) -> Image.Image:
    """Repaint the whole frame tile by tile and blend the tiles with a feather

    Args:
        pipeline: loaded pipeline
        image: source image in RGB mode
        prompt: text description of the picture
        negative_prompt: text description of unwanted content
        strength: share of the denoising trajectory applied to every tile
        steps: number of inference steps
        guidance: classifier free guidance scale
        controlnet_scale: how strictly the geometry is preserved
        tile_size: tile side in pixels, aligned down to the model grid
        overlap: tile overlap in pixels
        control_mode: conditioning kind, `tile`, `canny` or `none`
        control_blur: blur radius applied before the conditioning is derived
        canny_low: lower hysteresis threshold of the edge detector
        canny_high: upper hysteresis threshold of the edge detector
        pre_blur: blur radius applied to the image to image input
        seed: seed of the first tile
        device: torch device holding the pipeline
        round_index: zero-based round used to reserve a distinct range of tile seeds

    Returns:
        Repainted image of the source size

    Raises:
        ValueError: when tile geometry is invalid
    """
    validate_tiling(tile_size, overlap)
    width = image.width
    height = image.height
    tile = max(TILE_ALIGNMENT, tile_size - tile_size % TILE_ALIGNMENT)
    step = max(TILE_ALIGNMENT, tile - overlap)
    row_positions = build_windows(height, tile, step)
    col_positions = build_windows(width, tile, step)
    round_seed = seed + round_index * len(row_positions) * len(col_positions)
    accumulator = np.zeros((height, width, 3), dtype=np.float64)
    weight_sum = np.zeros((height, width, 1), dtype=np.float64)
    tile_index = 0
    for row in row_positions:
        for col in col_positions:
            patch = image.crop((col, row, col + tile, row + tile))
            if pre_blur > 0.0:
                patch = patch.filter(ImageFilter.GaussianBlur(radius=pre_blur))
            repainted = run_tile(
                pipeline=pipeline,
                tile=patch,
                control_mode=control_mode,
                control_blur=control_blur,
                canny_low=canny_low,
                canny_high=canny_high,
                prompt=prompt,
                negative_prompt=negative_prompt,
                strength=strength,
                steps=steps,
                guidance=guidance,
                controlnet_scale=controlnet_scale,
                seed=round_seed + tile_index,
                device=device,
            )
            patch_width = min(repainted.width, width - col)
            patch_height = min(repainted.height, height - row)
            repainted = repainted.crop((0, 0, patch_width, patch_height))
            weights = build_weight_map(repainted.height, repainted.width, overlap)[:, :, np.newaxis]
            accumulator[row:row + repainted.height, col:col + repainted.width] += (
                np.asarray(repainted, dtype=np.float64) * weights
            )
            weight_sum[row:row + repainted.height, col:col + repainted.width] += weights
            tile_index += 1
            LOGGER.info("tile %d done at row %d column %d", tile_index, row, col)
    normalized = accumulator / np.maximum(weight_sum, MIN_BLEND_WEIGHT)
    return Image.fromarray(np.rint(np.clip(normalized, 0.0, 255.0)).astype(np.uint8))


def remaster(
    source_path: str,
    target_path: str,
    model: str,
    controlnet: str,
    prompt: str,
    negative_prompt: str,
    strength: float,
    steps: int,
    guidance: float,
    controlnet_scale: float,
    tile_size: int,
    overlap: int,
    control_mode: str,
    control_blur: float,
    canny_low: int,
    canny_high: int,
    pre_blur: float,
    rounds: int,
    seed: int,
    post_jpeg_quality: int,
) -> None:
    """Load the pipeline and repaint the source image

    Args:
        source_path: path of the source image
        target_path: path of the output image
        model: base model repository or path
        controlnet: ControlNet repository or path
        prompt: text description of the picture
        negative_prompt: text description of unwanted content
        strength: share of the denoising trajectory applied to every tile
        steps: number of inference steps
        guidance: classifier free guidance scale
        controlnet_scale: how strictly the geometry is preserved
        tile_size: tile side in pixels
        overlap: tile overlap in pixels
        control_mode: conditioning kind, `tile`, `canny` or `none`
        control_blur: blur radius applied before the conditioning is derived
        canny_low: lower hysteresis threshold of the edge detector
        canny_high: upper hysteresis threshold of the edge detector
        pre_blur: blur radius applied to the image to image input
        rounds: how many times the frame is repainted
        seed: seed of the first tile
        post_jpeg_quality: JPEG quality of the final requantisation, 100 disables it

    Raises:
        OSError: when an image cannot be read or written
        ValueError: when input dimensions, tile geometry or the target extension are unsupported
    """
    validate_tiling(tile_size, overlap)
    loaded = load_image(source_path)
    result = loaded.color.convert("RGB")
    device = resolve_device()
    pipeline = load_pipeline(model, controlnet, device)
    for round_index in range(rounds):
        result = remaster_frame(
            pipeline=pipeline,
            image=result,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            steps=steps,
            guidance=guidance,
            controlnet_scale=controlnet_scale,
            tile_size=tile_size,
            overlap=overlap,
            control_mode=control_mode,
            control_blur=control_blur,
            canny_low=canny_low,
            canny_high=canny_high,
            pre_blur=pre_blur,
            seed=seed,
            device=device,
            round_index=round_index,
        )
        LOGGER.info("round %d of %d finished", round_index + 1, rounds)
    result = requantize_jpeg(result, post_jpeg_quality)
    save_result(merge_alpha(result, loaded.alpha), target_path, loaded.metadata, post_jpeg_quality)
    stats = compute_stats(read_color_image(source_path), read_color_image(target_path))
    LOGGER.info(
        "wrote %s from %s psnr %.2f dB coarse psnr %.2f dB",
        target_path,
        source_path,
        stats.psnr_db,
        stats.coarse_psnr_db,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser

    Returns:
        Configured parser
    """
    parser = argparse.ArgumentParser(
        prog="remaster",
        description="Repaint the same picture through a tile ControlNet",
    )
    parser.add_argument("input", help="source image path")
    parser.add_argument("output", help="output image path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="base model repository or path")
    parser.add_argument("--controlnet", default=DEFAULT_CONTROLNET, help="tile ControlNet repository or path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="text description of the picture")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="unwanted content description")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH, help="denoising share per tile")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="inference steps")
    parser.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE, help="classifier free guidance scale")
    parser.add_argument("--controlnet-scale", type=float, default=DEFAULT_CONTROLNET_SCALE, help="geometry lock")
    parser.add_argument("--tile", type=int, default=DEFAULT_TILE_SIZE, help="tile side in pixels")
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP, help="tile overlap in pixels")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="repaint rounds")
    parser.add_argument("--control-blur", type=float, default=DEFAULT_CONTROL_BLUR, help="geometry conditioning blur")
    parser.add_argument("--control-mode", default=DEFAULT_CONTROL_MODE, choices=CONTROL_MODES, help="conditioning kind")
    parser.add_argument("--canny-low", type=int, default=DEFAULT_CANNY_LOW, help="edge detector lower threshold")
    parser.add_argument("--canny-high", type=int, default=DEFAULT_CANNY_HIGH, help="edge detector upper threshold")
    parser.add_argument(
        "--pre-blur", type=float, default=DEFAULT_PRE_BLUR, help="blur applied to the image to image input"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the first tile")
    parser.add_argument("--post-jpeg-quality", type=int, default=DEFAULT_POST_JPEG_QUALITY, help="final JPEG quality")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the command line interface

    Args:
        argv: argument list without the program name, None reads sys.argv

    Returns:
        Process exit code
    """
    parser = build_parser()
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    if arguments.rounds < 1:
        parser.error("--rounds must be at least 1")
    try:
        validate_tiling(arguments.tile, arguments.overlap)
    except ValueError as error:
        parser.error(str(error))
    try:
        remaster(
            source_path=arguments.input,
            target_path=arguments.output,
            model=arguments.model,
            controlnet=arguments.controlnet,
            prompt=arguments.prompt,
            negative_prompt=arguments.negative_prompt,
            strength=arguments.strength,
            steps=arguments.steps,
            guidance=arguments.guidance,
            controlnet_scale=arguments.controlnet_scale,
            tile_size=arguments.tile,
            overlap=arguments.overlap,
            control_mode=arguments.control_mode,
            control_blur=arguments.control_blur,
            canny_low=arguments.canny_low,
            canny_high=arguments.canny_high,
            pre_blur=arguments.pre_blur,
            rounds=arguments.rounds,
            seed=arguments.seed,
            post_jpeg_quality=arguments.post_jpeg_quality,
        )
    except (OSError, ValueError) as error:
        LOGGER.exception("failed to remaster %s: %s", arguments.input, error)
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
