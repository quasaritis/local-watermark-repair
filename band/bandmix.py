"""Replace only the low frequency band of a frame, keeping the original detail

A spread spectrum watermark lives in the local means, while the crispness a human notices lives in
the fine detail. This tool splits a picture into bands, keeps the fine band of the original and
takes the low band from an already cleaned donor, and mixes back a controllable share of the
original low band. That share is the visibility dial: the less of the original low band is kept,
the less of the payload survives, and the smaller the visible difference from the original
"""

import argparse
import logging
import math
import sys
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image

import sinthid_remover as image_tools

LOGGER = logging.getLogger("sinthid_bandmix")

PIXEL_MAX = 255.0
DEFAULT_SPLIT_SIGMA = 1.2
DEFAULT_KEEP_SHARE = 0.5
DEFAULT_MATCH_WINDOW = 0.0
DEFAULT_KEEP_BUSY = -1.0
DEFAULT_ALIGN_BLOCK = 16
DEFAULT_ALIGN_SEARCH = 3
DEFAULT_ALIGN_SCALE = 4
DEFAULT_THRESHOLD = 0.0
DEFAULT_SCRAMBLE = 0.0
DEFAULT_LUMA_ONLY = False
DEFAULT_BUSY_WINDOW = 8.0
DEFAULT_SHUFFLE_AMPLITUDE = 0.0
DEFAULT_SHUFFLE_CELL = 32
ENERGY_FLOOR = 1.0
CONTRAST_FLOOR = 0.5
CONTRAST_CEILING = 2.0
GAUSSIAN_REACH_SIGMAS = 3.0
PHASE_BLEND_FLOOR = np.finfo(np.float64).eps
DEFAULT_CORRECTION_SIGMA = 0.0
DEFAULT_JPEG_QUALITY = 100
DEFAULT_SEED = 20251008
EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def gaussian_kernel(sigma: float) -> np.ndarray:
    """Build a normalized one dimensional gaussian kernel

    Args:
        sigma: standard deviation in pixels

    Returns:
        Kernel weights summing to one
    """
    reach = max(1, int(round(GAUSSIAN_REACH_SIGMAS * sigma)))
    positions = np.arange(-reach, reach + 1, dtype=np.float64)
    with np.errstate(over="ignore"):
        scaled = positions / sigma
        weights = np.exp(-0.5 * scaled * scaled)
    return weights / weights.sum()


def convolve_axis(plane: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve a plane along one axis with edge replication

    Args:
        plane: float array of shape (height, width)
        kernel: normalized kernel weights
        axis: axis to convolve along

    Returns:
        Convolved plane of the source shape
    """
    reach = kernel.shape[0] // 2
    padding = [(0, 0), (0, 0)]
    padding[axis] = (reach, reach)
    padded = np.pad(plane, padding, mode="edge")
    result = np.zeros_like(plane)
    for index in range(kernel.shape[0]):
        offset = kernel.shape[0] - 1 - index
        if axis == 0:
            window = padded[index:index + plane.shape[0], :]
        else:
            window = padded[:, index:index + plane.shape[1]]
        result += window * kernel[offset]
    return result


def blur_array(array: np.ndarray, sigma: float) -> np.ndarray:
    """Blur every channel of a float array with a separable gaussian

    Args:
        array: float array of shape (height, width, channels)
        sigma: standard deviation in pixels, zero returns the array unchanged

    Returns:
        Blurred array of the same shape
    """
    if sigma <= 0.0:
        return array
    kernel = gaussian_kernel(sigma)
    result = cv2.sepFilter2D(array, -1, kernel, kernel, borderType=cv2.BORDER_REPLICATE)
    return result.reshape(array.shape)


def sample_bilinear(array: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Sample a plane at fractional coordinates with bilinear interpolation

    Args:
        array: float array of shape (height, width)
        rows: fractional row coordinate per output pixel
        cols: fractional column coordinate per output pixel

    Returns:
        Sampled plane of the source shape
    """
    height = array.shape[0]
    width = array.shape[1]
    clamped_rows = np.clip(rows, 0.0, height - 1.0)
    clamped_cols = np.clip(cols, 0.0, width - 1.0)
    row_floor = np.floor(clamped_rows).astype(np.int64)
    col_floor = np.floor(clamped_cols).astype(np.int64)
    row_next = np.minimum(row_floor + 1, height - 1)
    col_next = np.minimum(col_floor + 1, width - 1)
    row_weight = clamped_rows - row_floor
    col_weight = clamped_cols - col_floor
    top = array[row_floor, col_floor] * (1.0 - col_weight) + array[row_floor, col_next] * col_weight
    bottom = array[row_next, col_floor] * (1.0 - col_weight) + array[row_next, col_next] * col_weight
    return top * (1.0 - row_weight) + bottom * row_weight


def build_shift_field(height: int, width: int, cell: int, rng: np.random.Generator) -> tuple:
    """Build a smooth random displacement field for the band shuffle

    Args:
        height: image height
        width: image width
        cell: displacement cell size in pixels
        rng: random generator

    Returns:
        Pair of row and column displacement planes
    """
    rows = max(2, height // cell + 2)
    cols = max(2, width // cell + 2)
    coarse = rng.uniform(-1.0, 1.0, size=(2, rows, cols)).astype(np.float32)
    planes = []
    for index in range(2):
        coarse_image = Image.fromarray(coarse[index], mode="F")
        smooth = coarse_image.resize((width, height), resample=Image.BICUBIC)
        planes.append(np.asarray(smooth, dtype=np.float64))
    return planes[0], planes[1]


def shuffle_band(band: np.ndarray, amplitude: float, cell: int, rng: np.random.Generator) -> np.ndarray:
    """Displace a band locally by a smooth random field

    Args:
        band: float array of shape (height, width, channels)
        amplitude: maximal displacement in pixels
        cell: displacement cell size in pixels
        rng: random generator

    Returns:
        Displaced band of the source shape
    """
    if amplitude <= 0.0:
        return band
    height = band.shape[0]
    width = band.shape[1]
    shift_fields = build_shift_field(height, width, cell, rng)
    row_field = shift_fields[0]
    col_field = shift_fields[1]
    grid = np.indices((height, width), dtype=np.float64)
    sample_rows = grid[0] + row_field * amplitude
    sample_cols = grid[1] + col_field * amplitude
    planes = []
    for channel_index in range(band.shape[2]):
        planes.append(sample_bilinear(band[:, :, channel_index], sample_rows, sample_cols))
    return np.stack(planes, axis=2)


def downsample_plane(plane: np.ndarray, scale: int) -> np.ndarray:
    """Reduce a plane by an integer factor with a box filter

    Args:
        plane: float array of shape (height, width)
        scale: reduction factor

    Returns:
        Reduced plane

    Raises:
        ValueError: when the reduction factor cannot produce a nonempty plane
    """
    image_tools.require_range("align_scale", scale, 1, min(plane.shape))
    height = plane.shape[0] // scale
    width = plane.shape[1] // scale
    trimmed = plane[: height * scale, : width * scale]
    reshaped = trimmed.reshape(height, scale, width, scale)
    return reshaped.mean(axis=(1, 3))


def block_mean(plane: np.ndarray, block: int) -> np.ndarray:
    """Average a plane into square blocks

    Args:
        plane: float array of shape (height, width)
        block: block side in pixels

    Returns:
        Block grid of shape (height // block, width // block)
    """
    height = plane.shape[0] // block
    width = plane.shape[1] // block
    trimmed = plane[: height * block, : width * block]
    reshaped = trimmed.reshape(height, block, width, block)
    return reshaped.mean(axis=(1, 3))


def estimate_shift_field(
    source_band: np.ndarray,
    donor_band: np.ndarray,
    block: int,
    search: int,
    scale: int,
) -> tuple:
    """Estimate the local shift that aligns the donor band with the source band

    Args:
        source_band: source band array of shape (height, width, channels)
        donor_band: donor band array of the same shape
        block: block side in pixels of the shift field grid
        search: search radius in pixels at the reduced scale
        scale: reduction factor the shift is estimated at

    Returns:
        Pair of row and column shift planes in full resolution pixels

    Raises:
        ValueError: when the alignment grid or search radius is invalid
    """
    source_plane = downsample_plane(source_band.mean(axis=2), scale)
    donor_plane = downsample_plane(donor_band.mean(axis=2), scale)
    block_small = max(1, block // scale)
    image_tools.require_range("align_block", block_small, 1, min(source_plane.shape))
    image_tools.require_range("align_search", search, 0, math.inf)
    padded = np.pad(donor_plane, search, mode="edge")
    best_error = None
    best_rows = None
    best_cols = None
    for shift_row in range(-search, search + 1):
        row_start = search - shift_row
        for shift_col in range(-search, search + 1):
            col_start = search - shift_col
            shifted = padded[
                row_start:row_start + donor_plane.shape[0], col_start:col_start + donor_plane.shape[1]
            ]
            error = block_mean((source_plane - shifted) ** 2, block_small)
            if best_error is None:
                best_error = error
                best_rows = np.full(error.shape, float(shift_row))
                best_cols = np.full(error.shape, float(shift_col))
                continue
            better = error < best_error
            best_error = np.where(better, error, best_error)
            best_rows = np.where(better, float(shift_row), best_rows)
            best_cols = np.where(better, float(shift_col), best_cols)
    return upsample_shift(best_rows, source_band, scale), upsample_shift(best_cols, source_band, scale)


def upsample_shift(block_field: np.ndarray, reference: np.ndarray, scale: int) -> np.ndarray:
    """Interpolate a coarse shift grid to full resolution

    Args:
        block_field: shift values per block
        reference: band used only for the target shape
        scale: reduction factor the field was estimated at

    Returns:
        Shift plane of the band shape in full resolution pixels
    """
    height = reference.shape[0]
    width = reference.shape[1]
    image = Image.fromarray(block_field.astype(np.float32), mode="F")
    expanded = image.resize((width, height), resample=Image.BICUBIC)
    return np.asarray(expanded, dtype=np.float64) * scale


def align_donor_band(
    band_source: np.ndarray,
    band_donor: np.ndarray,
    block: int,
    search: int,
    scale: int,
) -> np.ndarray:
    """Shift the donor band locally so its structures land on the source structures

    Args:
        band_source: source band array of shape (height, width, channels)
        band_donor: donor band array of the same shape
        block: block side in pixels of the shift field grid
        search: search radius in pixels at the reduced scale
        scale: reduction factor the shift is estimated at

    Returns:
        Aligned donor band of the source shape
    """
    shift_fields = estimate_shift_field(band_source, band_donor, block, search, scale)
    shift_rows = shift_fields[0]
    shift_cols = shift_fields[1]
    height = band_source.shape[0]
    width = band_source.shape[1]
    grid = np.indices((height, width), dtype=np.float64)
    sample_rows = grid[0] - shift_rows
    sample_cols = grid[1] - shift_cols
    planes = []
    for channel_index in range(band_donor.shape[2]):
        planes.append(sample_bilinear(band_donor[:, :, channel_index], sample_rows, sample_cols))
    return np.stack(planes, axis=2)


def soft_threshold_band(band: np.ndarray, threshold: float) -> np.ndarray:
    """Shrink small band amplitudes towards zero, keeping strong texture detail

    Args:
        band: band array of shape (height, width, channels)
        threshold: amplitude below which the band is flattened

    Returns:
        Thresholded band of the source shape
    """
    if threshold <= 0.0:
        return band
    magnitude = np.abs(band)
    shrunk = np.maximum(magnitude - threshold, 0.0)
    return np.sign(band) * shrunk


def scramble_band_phase(band: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    """Randomize the phase of a band while keeping its amplitude spectrum

    Args:
        band: band array of shape (height, width, channels)
        amount: share of the random phase applied, one is fully random
        rng: random generator

    Returns:
        Band with randomized phase of the source shape
    """
    if amount <= 0.0:
        return band
    planes = []
    for channel_index in range(band.shape[2]):
        spectrum = np.fft.fft2(band[:, :, channel_index])
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)
        random_plane = rng.normal(size=phase.shape)
        random_phase = np.angle(np.fft.fft2(random_plane))
        phase_blend = (1.0 - amount) * np.exp(1j * phase) + amount * np.exp(1j * random_phase)
        mixed = np.where(np.abs(phase_blend) <= PHASE_BLEND_FLOOR, phase, np.angle(phase_blend))
        real_rows = (0, phase.shape[0] // 2) if phase.shape[0] % 2 == 0 else (0,)
        real_cols = (0, phase.shape[1] // 2) if phase.shape[1] % 2 == 0 else (0,)
        for row in real_rows:
            for col in real_cols:
                mixed[row, col] = phase[row, col]
        planes.append(np.real(np.fft.ifft2(magnitude * np.exp(1j * mixed))))
    return np.stack(planes, axis=2)


def build_keep_field(band: np.ndarray, keep_share: float, keep_busy: float, window: float) -> np.ndarray:
    """Build a per pixel share of the source band, higher where the texture is busy

    Args:
        band: source band array of shape (height, width, channels)
        keep_share: share kept in flat areas
        keep_busy: share kept in busy areas, -1 keeps the flat share everywhere
        window: gaussian sigma in pixels of the local energy window

    Returns:
        Array of shape (height, width, 1) with shares within [0, 1]
    """
    if keep_busy < 0.0 or keep_busy == keep_share:
        return np.full((band.shape[0], band.shape[1], 1), keep_share, dtype=np.float64)
    energy = blur_array(band * band, window).mean(axis=2, keepdims=True)
    level = float(np.median(energy))
    weight = energy / (energy + max(level, ENERGY_FLOOR))
    shares = keep_share + (keep_busy - keep_share) * weight
    return np.clip(shares, 0.0, 1.0)


def mix_bands_luma_only(
    original: Image.Image,
    donor: Image.Image,
    split_sigma: float,
    keep_share: float,
    correction_sigma: float,
    threshold: float,
) -> Image.Image:
    """Replace the band of the luminance channel only, keeping native colour texture

    Args:
        original: source image in RGB mode
        donor: cleaned image of the same size in RGB mode
        split_sigma: gaussian sigma that separates the fine band from the low band
        keep_share: share of the original luminance band kept
        correction_sigma: upper edge of the replaced band
        threshold: amplitude below which the source band is flattened

    Returns:
        Image of the source size with a replaced luminance band and native colour
    """
    source_ycc = original.convert("YCbCr")
    donor_ycc = donor.convert("YCbCr")
    source_luma = np.asarray(source_ycc, dtype=np.float64)[:, :, 0]
    donor_luma = np.asarray(donor_ycc, dtype=np.float64)[:, :, 0]
    luma_image = Image.fromarray(source_luma.astype(np.uint8), mode="L")
    donor_image = Image.fromarray(donor_luma.astype(np.uint8), mode="L")
    mixed_luma = mix_bands(
        original=luma_image,
        donor=donor_image,
        split_sigma=split_sigma,
        keep_share=keep_share,
        correction_sigma=correction_sigma,
        match_window=0.0,
        shuffle_amplitude=0.0,
        shuffle_cell=0,
        keep_busy=-1.0,
        busy_window=0.0,
        align_block=0,
        align_search=0,
        align_scale=1,
        threshold=threshold,
        scramble=0.0,
        rng=np.random.default_rng(0),
    ).convert("L")
    source_cb = source_ycc.getchannel("Cb")
    source_cr = source_ycc.getchannel("Cr")
    merged = Image.merge("YCbCr", (mixed_luma, source_cb, source_cr))
    return merged.convert("RGB")


def mix_bands(
    original: Image.Image,
    donor: Image.Image,
    split_sigma: float,
    keep_share: float,
    correction_sigma: float,
    match_window: float,
    shuffle_amplitude: float,
    shuffle_cell: int,
    keep_busy: float,
    busy_window: float,
    align_block: int,
    align_search: int,
    align_scale: int,
    threshold: float,
    scramble: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Mix the fine band of the original with the low band of the cleaned donor

    Args:
        original: source image in RGB mode
        donor: cleaned image of the same size in RGB mode
        split_sigma: gaussian sigma that separates the fine band from the low band
        keep_share: share of the original low band kept, zero keeps only the donor band
        correction_sigma: upper edge of the replaced band, zero replaces everything coarser than the split
        match_window: sigma of the local energy window used to match the donor contrast, zero disables it
        shuffle_amplitude: maximal displacement of the band shuffle in pixels, zero disables it
        shuffle_cell: cell size of the shuffle displacement field
        keep_busy: share of the source band kept in busy areas, -1 disables the adaptive mode
        busy_window: sigma of the local energy window that decides flat from busy
        align_block: block side in pixels of the donor alignment field, zero disables alignment
        align_search: search radius in pixels of the donor alignment
        align_scale: reduction factor of the donor alignment estimation
        threshold: amplitude below which the source band is flattened
        scramble: share of random phase applied to the source band
        rng: random generator of the shuffle field

    Returns:
        Image of the source size with the original detail and the donor low band
    """
    source = np.asarray(original.convert("RGB"), dtype=np.float64)
    cleaned = np.asarray(donor.convert("RGB"), dtype=np.float64)
    low_source = blur_array(source, split_sigma)
    low_cleaned = blur_array(cleaned, split_sigma)
    if correction_sigma > 0.0:
        band_source = low_source - blur_array(source, correction_sigma)
        band_donor = low_cleaned - blur_array(cleaned, correction_sigma)
    else:
        band_source = low_source
        band_donor = low_cleaned
    if align_block > 0:
        band_donor = align_donor_band(band_source, band_donor, align_block, align_search, align_scale)
    if match_window > 0.0:
        band_donor = match_local_energy(band_source, band_donor, match_window)
    band_source = soft_threshold_band(band_source, threshold)
    band_source = scramble_band_phase(band_source, scramble, rng)
    keep_field = build_keep_field(band_source, keep_share, keep_busy, busy_window)
    if shuffle_amplitude > 0.0:
        band_source = shuffle_band(band_source, shuffle_amplitude, shuffle_cell, rng)
    band_mix = band_source * keep_field + band_donor * (1.0 - keep_field)
    source_band = low_source - blur_array(source, correction_sigma) if correction_sigma > 0.0 else low_source
    mixed = source - source_band + band_mix
    return Image.fromarray(np.rint(np.clip(mixed, 0.0, PIXEL_MAX)).astype(np.uint8))


def match_local_energy(reference: np.ndarray, candidate: np.ndarray, window: float) -> np.ndarray:
    """Rescale a band so its local energy follows the reference band

    Args:
        reference: band that defines the wanted local contrast
        candidate: band that is rescaled
        window: gaussian sigma in pixels of the local energy window

    Returns:
        Rescaled candidate band of the source shape
    """
    reference_energy = blur_array(reference * reference, window)
    candidate_energy = blur_array(candidate * candidate, window)
    ratio = np.sqrt(
        np.maximum(reference_energy, ENERGY_FLOOR) / np.maximum(candidate_energy, ENERGY_FLOOR)
    )
    return candidate * np.clip(ratio, CONTRAST_FLOOR, CONTRAST_CEILING)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser

    Returns:
        Configured parser
    """
    parser = argparse.ArgumentParser(
        prog="bandmix",
        description="Keep the original detail, replace only the low band a watermark lives in",
    )
    parser.add_argument("input", help="source image path")
    parser.add_argument("donor", help="cleaned donor image path, same scene and size")
    parser.add_argument("output", help="output image path")
    parser.add_argument("--split-sigma", type=float, default=DEFAULT_SPLIT_SIGMA, help="band split sigma in pixels")
    parser.add_argument("--keep-share", type=float, default=DEFAULT_KEEP_SHARE, help="share of the source low band")
    parser.add_argument(
        "--correct", type=float, default=DEFAULT_CORRECTION_SIGMA, help="upper edge of the replaced band"
    )
    parser.add_argument(
        "--match-window", type=float, default=DEFAULT_MATCH_WINDOW, help="local contrast matching sigma"
    )
    parser.add_argument(
        "--shuffle", type=float, default=DEFAULT_SHUFFLE_AMPLITUDE, help="band shuffle displacement in px"
    )
    parser.add_argument(
        "--shuffle-cell", type=int, default=DEFAULT_SHUFFLE_CELL, help="band shuffle field cell size"
    )
    parser.add_argument(
        "--keep-busy", type=float, default=DEFAULT_KEEP_BUSY, help="share kept in busy texture areas"
    )
    parser.add_argument("--busy-window", type=float, default=DEFAULT_BUSY_WINDOW, help="local energy window sigma")
    parser.add_argument("--align-block", type=int, default=0, help="block side of the donor alignment field")
    parser.add_argument("--align-search", type=int, default=DEFAULT_ALIGN_SEARCH, help="donor alignment search radius")
    parser.add_argument("--align-scale", type=int, default=DEFAULT_ALIGN_SCALE, help="donor alignment reduction factor")
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="flatten source band amplitudes below this"
    )
    parser.add_argument(
        "--scramble", type=float, default=DEFAULT_SCRAMBLE, help="randomize the source band phase by this share"
    )
    parser.add_argument("--luma-only", action="store_true", help="replace the band of the luminance channel only")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the shuffle field")
    parser.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY, help="final JPEG quality")
    return parser


def validate_arguments(arguments: argparse.Namespace) -> None:
    """Validate numeric controls and reject unsupported luminance combinations

    Args:
        arguments: parsed command line options

    Raises:
        ValueError: when a control is invalid or incompatible with luminance mixing
    """
    image_tools.require_positive("split_sigma", arguments.split_sigma)
    image_tools.require_range("correct", arguments.correct, 0.0, math.inf)
    if arguments.correct > 0.0 and arguments.correct <= arguments.split_sigma:
        raise ValueError("correct must be zero or greater than split_sigma")
    image_tools.require_range("keep_share", arguments.keep_share, 0.0, 1.0)
    image_tools.require_range("keep_busy", arguments.keep_busy, DEFAULT_KEEP_BUSY, 1.0)
    if arguments.keep_busy < 0.0 and arguments.keep_busy != DEFAULT_KEEP_BUSY:
        raise ValueError("keep_busy must be -1 to disable adaptation or within [0, 1]")
    image_tools.require_range("scramble", arguments.scramble, 0.0, 1.0)
    image_tools.require_range("threshold", arguments.threshold, 0.0, math.inf)
    image_tools.require_range("match_window", arguments.match_window, 0.0, math.inf)
    image_tools.require_range("busy_window", arguments.busy_window, 0.0, math.inf)
    image_tools.require_range("shuffle", arguments.shuffle, 0.0, math.inf)
    if arguments.shuffle > 0.0:
        image_tools.require_positive("shuffle_cell", arguments.shuffle_cell)
    image_tools.require_range("align_block", arguments.align_block, 0, math.inf)
    image_tools.require_range("align_search", arguments.align_search, 0, math.inf)
    image_tools.require_positive("align_scale", arguments.align_scale)
    image_tools.require_range("jpeg_quality", arguments.jpeg_quality, 1, image_tools.MAX_JPEG_QUALITY)
    if arguments.seed < 0:
        raise ValueError("seed must be non-negative")
    if arguments.luma_only:
        require_luma_options(arguments)


def require_luma_options(arguments: argparse.Namespace) -> None:
    """Reject controls that luminance-only mixing cannot apply

    Args:
        arguments: parsed command line options

    Raises:
        ValueError: when an unsupported option has an active value
    """
    active_options = (
        arguments.match_window > 0.0,
        arguments.align_block > 0,
        arguments.align_search != DEFAULT_ALIGN_SEARCH,
        arguments.align_scale != DEFAULT_ALIGN_SCALE,
        arguments.scramble > 0.0,
        arguments.keep_busy != DEFAULT_KEEP_BUSY,
        arguments.busy_window != DEFAULT_BUSY_WINDOW,
        arguments.shuffle > 0.0,
        arguments.shuffle_cell != DEFAULT_SHUFFLE_CELL,
    )
    if any(active_options):
        raise ValueError("luma-only does not support matching, alignment, scrambling, adaptive shares or shuffling")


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
    try:
        validate_arguments(arguments)
        loaded = image_tools.load_image(arguments.input)
        donor = image_tools.load_image(arguments.donor)
        if donor.color.size != loaded.color.size:
            raise ValueError(f"donor size {donor.color.size} does not match source size {loaded.color.size}")
        if arguments.luma_only:
            mixed = mix_bands_luma_only(
                original=loaded.color,
                donor=donor.color,
                split_sigma=arguments.split_sigma,
                keep_share=arguments.keep_share,
                correction_sigma=arguments.correct,
                threshold=arguments.threshold,
            )
        else:
            mixed = mix_bands(
                original=loaded.color,
                donor=donor.color,
                split_sigma=arguments.split_sigma,
                keep_share=arguments.keep_share,
                correction_sigma=arguments.correct,
                match_window=arguments.match_window,
                shuffle_amplitude=arguments.shuffle,
                shuffle_cell=arguments.shuffle_cell,
                keep_busy=arguments.keep_busy,
                busy_window=arguments.busy_window,
                align_block=arguments.align_block,
                align_search=arguments.align_search,
                align_scale=arguments.align_scale,
                threshold=arguments.threshold,
                scramble=arguments.scramble,
                rng=np.random.default_rng(arguments.seed),
            )
        mixed = image_tools.requantize_jpeg(mixed, arguments.jpeg_quality)
        image_tools.save_result(
            image_tools.merge_alpha(mixed, loaded.alpha), arguments.output, loaded.metadata, arguments.jpeg_quality
        )
        stats = image_tools.compute_stats(
            image_tools.read_color_image(arguments.input), image_tools.read_color_image(arguments.output)
        )
        LOGGER.info(
            "wrote %s keep_share %.2f split sigma %.2f psnr %.2f dB coarse psnr %.2f dB",
            arguments.output,
            arguments.keep_share,
            arguments.split_sigma,
            stats.psnr_db,
            stats.coarse_psnr_db,
        )
    except (OSError, ValueError) as error:
        LOGGER.exception("failed to mix %s: %s", arguments.input, error)
        return EXIT_FAILURE
    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
