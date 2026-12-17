"""Destroy a pixel level SynthID style watermark in a JPEG or PNG image

The watermark is not a separable overlay, it is a low amplitude residual spread over pixel
values by a neural encoder, so it cannot be subtracted. This tool instead stacks a chain of
mutually reinforcing perturbations that desynchronise the decoder grid and erase the residual:

* border cropping followed by a rotation round trip and LANCZOS downscale and upscale
* non rigid warping with a smooth low frequency displacement field
* per channel gain, gamma and brightness jitter
* edge preserving smoothing (gaussian blur and median filter)
* gaussian noise
* JPEG requantisation with 4:2:0 chroma subsampling

All amplitudes are kept low enough to stay visually neutral, so the result must be judged on
the fidelity numbers reported by the CLI rather than on a guarantee of detector failure
"""

import argparse
import io
import logging
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter

LOGGER = logging.getLogger("sinthid_remover")

DEFAULT_STRENGTH = "balanced"
MIN_IMAGE_DIMENSION = 16
MIN_ROTATION_DEGREES = 0.05
PIXEL_MAX = 255.0
SEED_BYTES = 8
INSET_PIXELS = 3
LAPLACIAN_MIN_DIMENSION = 3
MAX_PIXEL_COUNT = 100000000
TEMPORARY_FILE_PREFIX = ".sinthid-"
CREATION_MODE_MASK = 0o666
COARSE_COMPARISON_DIVISOR = 8
WARP_FIELD_CELL_PIXELS = 64
WARP_FIELD_MIN_CELLS = 2
BICUBIC_TAP_OFFSETS = (-1, 0, 1, 2)
JPEG_CHROMA_SUBSAMPLING = 2
MAX_JPEG_QUALITY = 100
ALPHA_MODES = ("RGBA", "LA", "PA")
FLATTEN_COLOR = (255, 255, 255)
FLATTEN_GRAY = 255
EXIT_SUCCESS = 0
EXIT_FAILURE = 1
FORMAT_BY_SUFFIX = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
}
PRESETS = {
    "gentle": {
        "crop_ratio": 0.005,
        "rotation_degrees": 0.15,
        "rescale": 0.92,
        "warp_amplitude": 0.4,
        "blur_radius": 0.0,
        "median_size": 1,
        "noise_sigma": 1.0,
        "color_gain": 0.004,
        "gamma_deviation": 0.010,
        "jpeg_quality": 94,
    },
    "balanced": {
        "crop_ratio": 0.010,
        "rotation_degrees": 0.35,
        "rescale": 0.85,
        "warp_amplitude": 0.8,
        "blur_radius": 0.25,
        "median_size": 1,
        "noise_sigma": 2.0,
        "color_gain": 0.008,
        "gamma_deviation": 0.018,
        "jpeg_quality": 86,
    },
    "strong": {
        "crop_ratio": 0.020,
        "rotation_degrees": 0.60,
        "rescale": 0.75,
        "warp_amplitude": 1.2,
        "blur_radius": 0.35,
        "median_size": 1,
        "noise_sigma": 3.5,
        "color_gain": 0.014,
        "gamma_deviation": 0.030,
        "jpeg_quality": 78,
    },
    "aggressive": {
        "crop_ratio": 0.035,
        "rotation_degrees": 1.20,
        "rescale": 0.60,
        "warp_amplitude": 1.6,
        "blur_radius": 0.50,
        "median_size": 3,
        "noise_sigma": 5.0,
        "color_gain": 0.025,
        "gamma_deviation": 0.045,
        "jpeg_quality": 68,
    },
}
PARAM_NAMES = tuple(PRESETS[DEFAULT_STRENGTH].keys())


@dataclass(frozen=True)
class PurgeParams:
    """Parameters of the perturbation chain

    Attributes:
        crop_ratio: fraction of width and height cropped from every border
        rotation_degrees: maximal absolute angle of the rotation round trip
        rescale: downscale factor applied before the upscale back to the source size
        warp_amplitude: maximal displacement of the smooth warping field in pixels
        blur_radius: gaussian blur radius, zero disables the blur
        median_size: median filter size, odd value above one, one disables the filter
        noise_sigma: standard deviation of the gaussian noise in 0-255 units
        color_gain: maximal relative per channel gain deviation
        gamma_deviation: maximal relative gamma deviation
        jpeg_quality: quality of the in memory JPEG requantisation and of a JPEG output
    """

    crop_ratio: float
    rotation_degrees: float
    rescale: float
    warp_amplitude: float
    blur_radius: float
    median_size: int
    noise_sigma: float
    color_gain: float
    gamma_deviation: float
    jpeg_quality: int


@dataclass(frozen=True)
class ImageMetadata:
    """Container metadata that survives the processing chain

    Attributes:
        icc_profile: raw ICC profile bytes when the source image carries one
        dpi: dots per inch value as stored in the source image
    """

    icc_profile: Optional[bytes]
    dpi: Optional[Union[float, Tuple[float, float]]]


@dataclass(frozen=True)
class LoadedImage:
    """Source image split into colour and transparency parts

    Attributes:
        color: image in RGB or L mode
        alpha: transparency band when the source image has one
        metadata: container metadata worth preserving
    """

    color: Image.Image
    alpha: Optional[Image.Image]
    metadata: ImageMetadata


@dataclass(frozen=True)
class DifferenceStats:
    """Fidelity metrics of the processed image

    Attributes:
        psnr_db: peak signal to noise ratio in decibels, penalised by any sub pixel shift
        coarse_psnr_db: the same ratio on an eight times downscaled pair, tolerant to a shift
            of a few pixels and therefore the structural fidelity of the result
        sharpness_ratio: high frequency energy of the result relative to the source
        max_abs_diff: maximal absolute pixel difference in 0-255 units
        mean_abs_diff: mean absolute pixel difference in 0-255 units
    """

    psnr_db: float
    coarse_psnr_db: float
    sharpness_ratio: float
    max_abs_diff: int
    mean_abs_diff: float


@dataclass(frozen=True)
class PurgeReport:
    """Result of one removal run

    Attributes:
        source_path: path of the source image
        target_path: path of the written image
        seed: seed used by the randomised steps
        params: parameters the run was executed with
        stats: fidelity metrics of the written image
    """

    source_path: str
    target_path: str
    seed: int
    params: PurgeParams
    stats: DifferenceStats


def require_range(name: str, value: float, low: float, high: float) -> None:
    """Validate that a numeric parameter stays inside a closed range

    Args:
        name: parameter name used in the error message
        value: value to validate
        low: inclusive lower bound
        high: inclusive upper bound

    Raises:
        ValueError: when the value is outside the range
    """
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"{name} must be a finite value within [{low}, {high}], got {value}")


def require_positive(name: str, value: float) -> None:
    """Validate a finite positive numeric parameter

    Args:
        name: parameter name used in the error message
        value: value to validate

    Raises:
        ValueError: when the value is non-finite or not positive
    """
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive value, got {value}")


def validate_params(params: PurgeParams) -> None:
    """Validate every parameter of the chain

    Args:
        params: parameters to validate

    Raises:
        ValueError: when a parameter is outside its allowed range
    """
    require_range("crop_ratio", params.crop_ratio, 0.0, 0.2)
    require_range("rotation_degrees", params.rotation_degrees, 0.0, 5.0)
    require_range("rescale", params.rescale, 0.2, 1.0)
    require_range("warp_amplitude", params.warp_amplitude, 0.0, 5.0)
    require_range("blur_radius", params.blur_radius, 0.0, 3.0)
    require_range("noise_sigma", params.noise_sigma, 0.0, 32.0)
    require_range("color_gain", params.color_gain, 0.0, 0.2)
    require_range("gamma_deviation", params.gamma_deviation, 0.0, 0.5)
    require_range("jpeg_quality", params.jpeg_quality, 1, MAX_JPEG_QUALITY)
    median_is_even = params.median_size % 2 == 0
    if median_is_even or params.median_size < 1 or params.median_size > 9:
        raise ValueError(f"median_size must be an odd value within [1, 9], got {params.median_size}")


def build_params(strength: str = DEFAULT_STRENGTH, overrides: Optional[Dict[str, Any]] = None) -> PurgeParams:
    """Build validated chain parameters from a preset and optional overrides

    Args:
        strength: preset name, one of the PRESETS keys
        overrides: parameter values that replace the preset ones, None values are skipped

    Returns:
        Validated parameters of the chain

    Raises:
        ValueError: when the preset is unknown or a value is outside its range
    """
    if strength not in PRESETS:
        raise ValueError(f"unknown strength {strength}, expected one of {sorted(PRESETS)}")
    values = dict(PRESETS[strength])
    if overrides is not None:
        for name, value in overrides.items():
            if value is None:
                continue
            if name not in PARAM_NAMES:
                raise ValueError(f"unknown parameter {name}, expected one of {list(PARAM_NAMES)}")
            values[name] = value
    params = PurgeParams(
        crop_ratio=float(values["crop_ratio"]),
        rotation_degrees=float(values["rotation_degrees"]),
        rescale=float(values["rescale"]),
        warp_amplitude=float(values["warp_amplitude"]),
        blur_radius=float(values["blur_radius"]),
        median_size=int(values["median_size"]),
        noise_sigma=float(values["noise_sigma"]),
        color_gain=float(values["color_gain"]),
        gamma_deviation=float(values["gamma_deviation"]),
        jpeg_quality=int(values["jpeg_quality"]),
    )
    validate_params(params)
    return params


def resolve_seed(seed: Optional[int]) -> int:
    """Turn an optional seed into a concrete one

    Args:
        seed: user provided seed, None asks for a random one

    Returns:
        Seed of the randomised steps
    """
    if seed is not None:
        return seed
    return int.from_bytes(os.urandom(SEED_BYTES), "big")


def load_image(source_path: str) -> LoadedImage:
    """Read the source image and split it into colour, transparency and metadata

    Args:
        source_path: path of the source image

    Returns:
        Loaded image with the colour part always in RGB or L mode

    Raises:
        OSError: when the file cannot be read or decoded
        ValueError: when the image dimensions exceed the supported range
    """
    try:
        opened = Image.open(source_path)
    except Image.DecompressionBombError as error:
        raise ValueError(f"image {source_path} exceeds the decoder pixel limit") from error
    with opened:
        require_processable(opened)
        try:
            opened.load()
        except Image.DecompressionBombError as error:
            raise ValueError(f"image {source_path} exceeds the decoder pixel limit") from error
        metadata = ImageMetadata(
            icc_profile=opened.info.get("icc_profile"),
            dpi=opened.info.get("dpi"),
        )
        has_alpha = "A" in opened.getbands() or "transparency" in opened.info
        if opened.mode == "LA":
            color = opened.getchannel("L")
            alpha = opened.getchannel("A")
        elif has_alpha:
            rgba = opened.convert("RGBA")
            color = rgba.convert("RGB")
            alpha = rgba.getchannel("A")
        elif opened.mode == "RGB" or opened.mode == "L":
            color = opened.copy()
            alpha = None
        else:
            color = opened.convert("RGB")
            alpha = None
    loaded = LoadedImage(color=color, alpha=alpha, metadata=metadata)
    return loaded


def require_processable(image: Image.Image) -> None:
    """Check that the image size is inside the supported range

    Args:
        image: colour part of the loaded image

    Raises:
        ValueError: when the image is smaller than the supported minimum or above the memory budget
    """
    if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
        raise ValueError(f"image {image.width}x{image.height} is smaller than the {MIN_IMAGE_DIMENSION} px minimum")
    pixel_count = image.width * image.height
    if pixel_count > MAX_PIXEL_COUNT:
        raise ValueError(f"image holds {pixel_count} pixels, above the {MAX_PIXEL_COUNT} limit, downscale it first")


def to_array(image: Image.Image) -> np.ndarray:
    """Convert a Pillow image into a float array with an explicit channel axis

    Args:
        image: image in L, LA, RGB or RGBA mode

    Returns:
        Float array of shape (height, width, channels) in the 0-255 range
    """
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = array[:, :, np.newaxis]
    return array


def to_image(array: np.ndarray) -> Image.Image:
    """Convert a float array back into an 8 bit Pillow image

    Args:
        array: float array of shape (height, width, channels) in the 0-255 range

    Returns:
        Image in the mode implied by the channel count
    """
    clipped = np.clip(array, 0.0, PIXEL_MAX)
    quantized = np.rint(clipped).astype(np.uint8)
    if quantized.shape[2] == 1:
        return Image.fromarray(quantized[:, :, 0])
    return Image.fromarray(quantized)


def crop_borders(image: Image.Image, crop_ratio: float) -> Image.Image:
    """Crop a fraction of every border away

    Args:
        image: image to crop
        crop_ratio: fraction of width and height removed from every side

    Returns:
        Cropped image, the source object when the fraction rounds down to nothing
    """
    horizontal = int(round(image.width * crop_ratio))
    vertical = int(round(image.height * crop_ratio))
    horizontal = min(horizontal, max(0, (image.width - MIN_IMAGE_DIMENSION) // 2))
    vertical = min(vertical, max(0, (image.height - MIN_IMAGE_DIMENSION) // 2))
    if horizontal <= 0 and vertical <= 0:
        return image
    box = (horizontal, vertical, image.width - horizontal, image.height - vertical)
    return image.crop(box)


def center_crop(image: Image.Image, width: int, height: int) -> Image.Image:
    """Crop a rectangle out of the image centre

    Args:
        image: image to crop
        width: wanted width, clamped to the image and the supported minimum
        height: wanted height, clamped to the image and the supported minimum

    Returns:
        Centred cropped image
    """
    target_width = max(MIN_IMAGE_DIMENSION, min(width, image.width))
    target_height = max(MIN_IMAGE_DIMENSION, min(height, image.height))
    left = (image.width - target_width) // 2
    top = (image.height - target_height) // 2
    return image.crop((left, top, left + target_width, top + target_height))


def rotate_round_trip(image: Image.Image, angle: float) -> Image.Image:
    """Rotate the image away and back with bicubic resampling

    Args:
        image: image to rotate
        angle: rotation angle in degrees

    Returns:
        Image of a slightly larger canvas, the content is shifted by a sub pixel offset
    """
    rotated = image.rotate(angle, resample=Image.BICUBIC, expand=True)
    return rotated.rotate(-angle, resample=Image.BICUBIC, expand=True)


def desync_geometry(image: Image.Image, params: PurgeParams, rng: np.random.Generator) -> Image.Image:
    """Break the spatial grid a watermark decoder depends on

    Args:
        image: image to process
        params: parameters of the chain
        rng: random generator shared by the chain

    Returns:
        Image of the source size with cropped, rotated and resampled content
    """
    source_width = image.width
    source_height = image.height
    result = crop_borders(image, params.crop_ratio)
    if params.rotation_degrees > 0.0:
        angle = float(rng.uniform(-params.rotation_degrees, params.rotation_degrees))
        if abs(angle) > MIN_ROTATION_DEGREES:
            inner_width = result.width - INSET_PIXELS * 2
            inner_height = result.height - INSET_PIXELS * 2
            result = rotate_round_trip(result, angle)
            result = center_crop(result, inner_width, inner_height)
    scaled_width = max(MIN_IMAGE_DIMENSION, int(round(result.width * params.rescale)))
    scaled_height = max(MIN_IMAGE_DIMENSION, int(round(result.height * params.rescale)))
    result = result.resize((scaled_width, scaled_height), resample=Image.LANCZOS)
    return result.resize((source_width, source_height), resample=Image.LANCZOS)


def resize_field(field: np.ndarray, height: int, width: int) -> np.ndarray:
    """Smoothly interpolate a coarse displacement field to the image grid

    Args:
        field: coarse field of shape (rows, columns)
        height: target height
        width: target width

    Returns:
        Float array of shape (height, width)
    """
    field_image = Image.fromarray(field.astype(np.float32), mode="F")
    resized = field_image.resize((width, height), resample=Image.BICUBIC)
    return np.asarray(resized, dtype=np.float64)


def build_displacement_field(height: int, width: int, amplitude: float, rng: np.random.Generator) -> np.ndarray:
    """Build a smooth low frequency displacement field

    Args:
        height: image height
        width: image width
        amplitude: maximal displacement in pixels
        rng: random generator shared by the chain

    Returns:
        Float array of shape (2, height, width) holding the row and column displacement
    """
    cell_rows = max(WARP_FIELD_MIN_CELLS, int(round(height / WARP_FIELD_CELL_PIXELS)))
    cell_cols = max(WARP_FIELD_MIN_CELLS, int(round(width / WARP_FIELD_CELL_PIXELS)))
    coarse = rng.uniform(-1.0, 1.0, size=(2, cell_rows, cell_cols))
    row_field = resize_field(coarse[0], height, width)
    col_field = resize_field(coarse[1], height, width)
    return np.stack((row_field, col_field)) * amplitude


def bicubic_weights(fraction: np.ndarray) -> List[np.ndarray]:
    """Build the four Catmull-Rom tap weights of a fractional position

    Args:
        fraction: fractional part of the sampling coordinate, within [0, 1)

    Returns:
        Weights ordered from the tap before the base index to the second tap after it
    """
    squared = fraction * fraction
    cubed = squared * fraction
    weight_before = -0.5 * cubed + squared - 0.5 * fraction
    weight_base = 1.5 * cubed - 2.5 * squared + 1.0
    weight_after = -1.5 * cubed + 2.0 * squared + 0.5 * fraction
    weight_last = 0.5 * cubed - 0.5 * squared
    return [weight_before, weight_base, weight_after, weight_last]


def sample_bicubic(array: np.ndarray, sample_rows: np.ndarray, sample_cols: np.ndarray) -> np.ndarray:
    """Sample a channel last array at fractional coordinates with Catmull-Rom bicubic interpolation

    Args:
        array: float array of shape (height, width, channels)
        sample_rows: fractional row coordinate per output pixel
        sample_cols: fractional column coordinate per output pixel

    Returns:
        Float array of shape (height, width, channels) with coordinates clamped to the borders
    """
    height = array.shape[0]
    width = array.shape[1]
    row_base = np.floor(sample_rows).astype(np.int64)
    col_base = np.floor(sample_cols).astype(np.int64)
    row_weights = bicubic_weights(sample_rows - row_base)
    col_weights = bicubic_weights(sample_cols - col_base)
    accumulator = np.zeros(array.shape, dtype=np.float32)
    for row_index, row_weight in enumerate(row_weights):
        rows = np.clip(row_base + BICUBIC_TAP_OFFSETS[row_index], 0, height - 1)
        for col_index, col_weight in enumerate(col_weights):
            cols = np.clip(col_base + BICUBIC_TAP_OFFSETS[col_index], 0, width - 1)
            weight = np.float32(row_weight * col_weight)[:, :, np.newaxis]
            accumulator += array[rows, cols] * weight
    return accumulator


def warp_elastic(image: Image.Image, params: PurgeParams, rng: np.random.Generator) -> Image.Image:
    """Displace every pixel by a sub pixel amount of a smooth random field

    Args:
        image: image to warp
        params: parameters of the chain
        rng: random generator shared by the chain

    Returns:
        Warped image of the same size
    """
    if params.warp_amplitude <= 0.0:
        return image
    array = to_array(image).astype(np.float32)
    height = array.shape[0]
    width = array.shape[1]
    field = build_displacement_field(height, width, params.warp_amplitude, rng)
    grid = np.indices((height, width), dtype=np.float64)
    sample_rows = grid[0] + field[0]
    sample_cols = grid[1] + field[1]
    warped = sample_bicubic(array, sample_rows, sample_cols)
    return to_image(warped)


def jitter_color(image: Image.Image, params: PurgeParams, rng: np.random.Generator) -> Image.Image:
    """Perturb per channel gain, gamma and brightness

    Args:
        image: image to process
        params: parameters of the chain
        rng: random generator shared by the chain

    Returns:
        Image with imperceptibly shifted tone response
    """
    array = to_array(image)
    channels = array.shape[2]
    gains = 1.0 + rng.uniform(-params.color_gain, params.color_gain, size=channels)
    gamma = 1.0 + rng.uniform(-params.gamma_deviation, params.gamma_deviation)
    brightness = float(rng.uniform(-params.color_gain, params.color_gain) * PIXEL_MAX)
    normalized = array / PIXEL_MAX
    graded = np.power(normalized, gamma) * PIXEL_MAX + brightness
    scaled = graded * gains.reshape(1, 1, channels)
    return to_image(scaled)


def smooth_image(image: Image.Image, params: PurgeParams) -> Image.Image:
    """Apply the edge preserving smoothing steps

    Args:
        image: image to smooth
        params: parameters of the chain

    Returns:
        Blurred and median filtered image
    """
    result = image
    if params.blur_radius > 0.0:
        result = result.filter(ImageFilter.GaussianBlur(radius=params.blur_radius))
    if params.median_size > 1:
        result = result.filter(ImageFilter.MedianFilter(size=params.median_size))
    return result


def add_noise(image: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    """Add gaussian noise to every colour channel

    Args:
        image: image to process
        sigma: standard deviation in 0-255 units, zero disables the step
        rng: random generator shared by the chain

    Returns:
        Noisy image
    """
    if sigma <= 0.0:
        return image
    array = to_array(image)
    noise = rng.normal(0.0, sigma, array.shape)
    return to_image(array + noise)


def requantize_jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Push the image through an in memory JPEG encode and decode

    Args:
        image: image in L or RGB mode
        quality: JPEG quality, MAX_JPEG_QUALITY disables the step

    Returns:
        Requantised image
    """
    if quality >= MAX_JPEG_QUALITY:
        return image
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=JPEG_CHROMA_SUBSAMPLING)
    buffer.seek(0)
    with Image.open(buffer) as reloaded:
        return reloaded.copy()


def merge_alpha(color: Image.Image, alpha: Optional[Image.Image]) -> Image.Image:
    """Attach the transparency band back to the colour image

    Args:
        color: image in L or RGB mode
        alpha: transparency band or None

    Returns:
        Image in L, LA, RGB or RGBA mode
    """
    if alpha is None:
        return color
    if color.mode == "L":
        return Image.merge("LA", (color, alpha))
    result = color.convert("RGBA")
    result.putalpha(alpha)
    return result


def extract_alpha(image: Image.Image) -> Optional[Image.Image]:
    """Take the transparency band out of an image

    Args:
        image: image in any supported mode

    Returns:
        Transparency band or None when the image carries no transparency
    """
    if image.mode in ALPHA_MODES:
        return image.getchannel("A")
    return None


def strip_alpha(image: Image.Image) -> Image.Image:
    """Drop the transparency band, keeping the colour values untouched

    Args:
        image: image in any supported mode

    Returns:
        Image in RGB or L mode
    """
    if image.mode == "LA":
        return image.getchannel("L")
    if image.mode in ALPHA_MODES:
        return image.convert("RGB")
    return image


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparency over an opaque background

    Args:
        image: image in any supported mode

    Returns:
        Image in RGB or L mode without transparency
    """
    if image.mode == "LA":
        background = Image.new("L", image.size, FLATTEN_GRAY)
        background.paste(image.getchannel("L"), mask=image.getchannel("A"))
        return background
    if image.mode in ALPHA_MODES:
        background = Image.new("RGB", image.size, FLATTEN_COLOR)
        background.paste(image.convert("RGB"), mask=image.getchannel("A"))
        return background
    return image


def current_umask() -> int:
    """Read the process umask without changing it for the following calls

    Returns:
        Current umask value
    """
    value = os.umask(0)
    os.umask(value)
    return value


def build_metadata_options(metadata: ImageMetadata) -> Dict[str, Any]:
    """Collect the container metadata options understood by the Pillow writers

    Args:
        metadata: metadata extracted from the source image

    Returns:
        Options to pass to Image.save, absent values are left out
    """
    options = {}
    if metadata.icc_profile is not None:
        options["icc_profile"] = metadata.icc_profile
    if metadata.dpi is not None:
        options["dpi"] = metadata.dpi
    return options


def write_image(
    image: Image.Image,
    path: str,
    image_format: str,
    metadata: ImageMetadata,
    jpeg_quality: int,
) -> None:
    """Write an image in the requested format

    Args:
        image: processed image in L, LA, RGB or RGBA mode
        path: path to write
        image_format: PNG or JPEG
        metadata: container metadata to carry over
        jpeg_quality: JPEG quality for the JPEG format
    """
    options = build_metadata_options(metadata)
    if image_format == "PNG":
        image.save(path, format="PNG", optimize=True, **options)
        return
    payload = flatten_alpha(image)
    payload.save(
        path,
        format="JPEG",
        quality=jpeg_quality,
        subsampling=JPEG_CHROMA_SUBSAMPLING,
        optimize=True,
        **options,
    )


def save_result(image: Image.Image, target_path: str, metadata: ImageMetadata, jpeg_quality: int) -> None:
    """Write the processed image in the format requested by the target extension

    The image is written next to the target and moved into place afterwards, so a failure
    never leaves a half written file behind

    Args:
        image: processed image in L, LA, RGB or RGBA mode
        target_path: path to write, the extension selects the format
        metadata: container metadata to carry over
        jpeg_quality: JPEG quality for a JPEG target

    Raises:
        ValueError: when the target extension is not supported
    """
    suffix = os.path.splitext(target_path)[1].lower()
    image_format = FORMAT_BY_SUFFIX.get(suffix)
    if image_format is None:
        raise ValueError(f"unsupported target extension {suffix}, expected one of {sorted(FORMAT_BY_SUFFIX)}")
    directory = os.path.dirname(os.path.abspath(target_path))
    temporary = tempfile.mkstemp(dir=directory, prefix=TEMPORARY_FILE_PREFIX, suffix=suffix)
    os.close(temporary[0])
    temporary_path = temporary[1]
    os.chmod(temporary_path, CREATION_MODE_MASK & ~current_umask())
    try:
        write_image(image, temporary_path, image_format, metadata, jpeg_quality)
        os.replace(temporary_path, target_path)
    except BaseException:
        os.remove(temporary_path)
        raise


def read_color_image(path: str) -> Image.Image:
    """Read an image as an RGB image for comparison

    Args:
        path: path of the image

    Returns:
        Image in RGB mode
    """
    with Image.open(path) as opened:
        opened.load()
        color = opened.convert("RGB")
    return color


def compute_psnr(source_array: np.ndarray, result_array: np.ndarray) -> float:
    """Compute the peak signal to noise ratio of two equally shaped arrays

    Args:
        source_array: float array of the source image
        result_array: float array of the result, same shape as the source

    Returns:
        Ratio in decibels, infinity for identical arrays
    """
    difference = source_array - result_array
    mean_square_error = float(np.mean(difference * difference))
    if mean_square_error <= 0.0:
        return float("inf")
    return float(10.0 * np.log10(PIXEL_MAX * PIXEL_MAX / mean_square_error))


def compute_sharpness(image: Image.Image) -> float:
    """Measure high frequency energy as the variance of the discrete laplacian

    Args:
        image: image to measure

    Returns:
        Variance of the laplacian magnitude over the luminance channel
    """
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    if gray.shape[0] < LAPLACIAN_MIN_DIMENSION or gray.shape[1] < LAPLACIAN_MIN_DIMENSION:
        return 0.0
    center = 4.0 * gray[1:-1, 1:-1]
    laplacian = np.abs(center - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    return float(laplacian.var())


def downscale_for_comparison(image: Image.Image) -> Image.Image:
    """Reduce an image to a grid coarse enough to ignore a few pixels of shift

    Args:
        image: image to reduce

    Returns:
        Image of the source size divided by COARSE_COMPARISON_DIVISOR
    """
    width = max(1, image.width // COARSE_COMPARISON_DIVISOR)
    height = max(1, image.height // COARSE_COMPARISON_DIVISOR)
    return image.resize((width, height), resample=Image.BOX)


def compute_stats(source_image: Image.Image, result_image: Image.Image) -> DifferenceStats:
    """Measure how far the written image moved away from the source pixels

    Args:
        source_image: source image in RGB mode
        result_image: written image in RGB mode and of the source size

    Returns:
        Fidelity metrics in 0-255 units
    """
    source_array = to_array(source_image)
    result_array = to_array(result_image)
    difference = np.abs(source_array - result_array)
    source_sharpness = compute_sharpness(source_image)
    if source_sharpness <= 0.0:
        sharpness_ratio = 1.0
    else:
        sharpness_ratio = compute_sharpness(result_image) / source_sharpness
    stats = DifferenceStats(
        psnr_db=compute_psnr(source_array, result_array),
        coarse_psnr_db=compute_psnr(
            to_array(downscale_for_comparison(source_image)),
            to_array(downscale_for_comparison(result_image)),
        ),
        sharpness_ratio=sharpness_ratio,
        max_abs_diff=int(difference.max()),
        mean_abs_diff=float(difference.mean()),
    )
    return stats


def apply_chain(image: Image.Image, params: PurgeParams, rng: np.random.Generator) -> Image.Image:
    """Run every perturbation step once over the image

    Args:
        image: image in RGB or RGBA mode
        params: validated parameters of the chain
        rng: random generator shared by all passes

    Returns:
        Perturbed image of the source size
    """
    working = desync_geometry(image, params, rng)
    working = warp_elastic(working, params, rng)
    color = strip_alpha(working)
    alpha = extract_alpha(working)
    color = jitter_color(color, params, rng)
    color = smooth_image(color, params)
    color = add_noise(color, params.noise_sigma, rng)
    color = requantize_jpeg(color, params.jpeg_quality)
    return merge_alpha(color, alpha)


def remove_watermark(
    source_path: str,
    target_path: str,
    params: PurgeParams,
    seed: Optional[int] = None,
    passes: int = 1,
) -> PurgeReport:
    """Run the perturbation chain and write the result

    Args:
        source_path: path of the source JPEG or PNG image
        target_path: path of the image to write, the extension selects the format
        params: validated parameters of the chain
        seed: seed of the randomised steps, None picks a random one
        passes: how many times the chain is applied, every pass compounds the damage

    Returns:
        Report with the seed used and the fidelity metrics of the written image

    Raises:
        OSError: when an image cannot be read or written
        ValueError: when the image or the target extension is not supported
    """
    loaded = load_image(source_path)
    seed_value = resolve_seed(seed)
    rng = np.random.default_rng(seed_value)
    chain_result = merge_alpha(loaded.color, loaded.alpha)
    for pass_index in range(passes):
        LOGGER.debug("pass %d of %d", pass_index + 1, passes)
        chain_result = apply_chain(chain_result, params, rng)
    result = chain_result
    save_result(result, target_path, loaded.metadata, params.jpeg_quality)
    stats = compute_stats(read_color_image(source_path), read_color_image(target_path))
    report = PurgeReport(
        source_path=source_path,
        target_path=target_path,
        seed=seed_value,
        params=params,
        stats=stats,
    )
    LOGGER.info(
        "wrote %s from %s psnr %.2f dB coarse psnr %.2f dB sharpness %.0f%% mean diff %.3f seed %d",
        target_path,
        source_path,
        stats.psnr_db,
        stats.coarse_psnr_db,
        100.0 * stats.sharpness_ratio,
        stats.mean_abs_diff,
        seed_value,
    )
    return report


def build_default_output_path(source_path: str) -> str:
    """Derive the output path used when none is given

    Args:
        source_path: path of the source image

    Returns:
        Source path with a cleaned suffix in front of the extension
    """
    parts = os.path.splitext(source_path)
    return f"{parts[0]}.cleaned{parts[1]}"


def configure_logging() -> None:
    """Send the log stream to stderr at info level"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser

    Returns:
        Configured parser
    """
    parser = argparse.ArgumentParser(
        prog="sinthid_remover",
        description="Apply classical image perturbations and report fidelity metrics",
    )
    parser.add_argument("input", help="source image path")
    parser.add_argument("output", nargs="?", help="target image path, defaults to <input>.cleaned.<ext>")
    parser.add_argument("--strength", default=DEFAULT_STRENGTH, choices=sorted(PRESETS), help="perturbation preset")
    parser.add_argument("--seed", type=int, default=None, help="seed of the randomised steps, random by default")
    parser.add_argument("--rescale", type=float, default=None, help="override the downscale and upscale factor")
    parser.add_argument("--warp", type=float, default=None, help="override the warping amplitude in pixels")
    parser.add_argument("--noise", type=float, default=None, help="override the noise sigma in 0-255 units")
    parser.add_argument("--jpeg-quality", type=int, default=None, help="override the JPEG quality")
    parser.add_argument("--passes", type=int, default=1, help="how many times to apply the chain")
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
    configure_logging()
    target_path = arguments.output
    if target_path is None:
        target_path = build_default_output_path(arguments.input)
    if arguments.passes < 1:
        parser.error("--passes must be at least 1")
    overrides = {
        "rescale": arguments.rescale,
        "warp_amplitude": arguments.warp,
        "noise_sigma": arguments.noise,
        "jpeg_quality": arguments.jpeg_quality,
    }
    try:
        params = build_params(arguments.strength, overrides)
        report = remove_watermark(arguments.input, target_path, params, arguments.seed, arguments.passes)
    except (OSError, ValueError) as error:
        LOGGER.exception("failed to process %s: %s", arguments.input, error)
        return EXIT_FAILURE
    LOGGER.info(
        "strength %s seed %d psnr %.2f dB coarse psnr %.2f dB sharpness %.0f%%",
        arguments.strength,
        report.seed,
        report.stats.psnr_db,
        report.stats.coarse_psnr_db,
        100.0 * report.stats.sharpness_ratio,
    )
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
