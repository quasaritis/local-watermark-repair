"""CUDA port of balyakin/synthid-remover's documented Canny + bandmix workflow."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PY = ROOT / '.gpu' / 'Scripts' / 'python.exe'
if not PY.exists():
    PY = Path(sys.executable)


def protect_detail(photo, result):
    """Limit strong local changes in the mixed result, including around eyes and lettering."""
    from PIL import Image
    import numpy as np
    with Image.open(photo) as source, Image.open(result) as mixed:
        original = np.asarray(source.convert('RGB'), dtype=np.float32)
        delta = np.asarray(mixed.convert('RGB'), dtype=np.float32) - original
        peak = np.max(np.abs(delta), axis=2, keepdims=True)
        corrected = original + delta / np.sqrt(1 + (peak / 5.0)**2)
        output = Image.fromarray(np.rint(corrected).astype(np.uint8))
        if 'A' in mixed.getbands():
            output.putalpha(mixed.getchannel('A'))
        profile = source.info.get('icc_profile')
    output.save(result, icc_profile=profile)


def process(source, target=None, upstream=False):
    from PIL import Image, ImageOps
    source = Path(source).resolve(strict=True)
    if target is None:
        target = source.with_name(source.stem + '_candidate.png')
        i = 1
        while target.exists():
            target = source.with_name(f'{source.stem}_candidate_{i}.png')
            i += 1
    target = Path(target).resolve()
    if target.exists() or target.suffix.lower() != '.png':
        raise ValueError('Choose a new .png output path. Existing files are protected.')
    from download_models import repos, ROOT as weights
    if any(not (weights / folder / f).is_file() for folder, _, _, files in repos for f in files.split()):
        raise RuntimeError('Missing weights. Run Setup.cmd to finish downloading them.')
    target.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        base = Path(tmp)
        photo, donor, result = (base / name for name in ['input.png','donor.png','result.png'])
        with Image.open(source) as original:
            if original.mode not in ('RGB','RGBA','L','P') or getattr(original, 'is_animated', False):
                raise ValueError('Choose a single 8-bit RGB, RGBA or grayscale photo.')
            image = ImageOps.exif_transpose(original)
            image.save(photo)
            size = image.size
        print('Creating a local reference in overlapping tiles. This can take several minutes.', flush=True)
        subprocess.run([PY, ROOT/'band/remaster.py', photo, donor,
                        '--model', weights/'sd15', '--controlnet', weights/'canny',
                        '--control-mode','canny','--control-blur','0','--pre-blur','0',
                        '--controlnet-scale','1.0','--strength','0.9','--steps','30',
                        '--tile','640','--overlap','256'], env=env, check=True)
        print('Mixing detail with the original...', flush=True)
        subprocess.run([PY, ROOT/'band/bandmix.py', photo, donor, result,
                        '--split-sigma','1.2','--correct','8','--keep-share','0.12',
                        '--match-window','12'], env=env, check=True)
        if not upstream:
            protect_detail(photo, result)
        with Image.open(result) as output:
            output.load()
            if output.size != size:
                raise RuntimeError('Unexpected output size')
        result.rename(target)
    print(f'Candidate saved to {target}', flush=True)
    print('Watermark status unknown. Inspect fine details and verify separately in Gemini.')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-i','--input')
    parser.add_argument('-o','--output')
    parser.add_argument('--upstream', action='store_true', help='Original bandmix settings. May visibly change details.')
    args = parser.parse_args()
    if not args.input:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        args.input = filedialog.askopenfilename(title='Select the ORIGINAL photo for experimental SynthID processing')
        root.destroy()
        if not args.input:
            return
    process(args.input, args.output, args.upstream)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Processing failed: {exc}')

