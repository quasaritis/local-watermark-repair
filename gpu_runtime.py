"""Install an app-private NVIDIA engine without modifying system Python or PATH."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'LocalWatermarkRepair' / 'v1'
BASE = Path(__file__).resolve().parent
PY = ROOT / 'runtime/python.exe'
ARCHIVES = [
    ('https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
     '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'),
    ('https://files.pythonhosted.org/packages/44/3c/d717024885424591d5376220b5e836c2d5293ce2011523c9de23ff7bf068/pip-25.3-py3-none-any.whl',
     '9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd')
]
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def run(args, status=print):
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    with subprocess.Popen([str(PY), '-u', *map(str,args)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                          creationflags=FLAGS, encoding='utf8', errors='replace', env=env) as proc:
        lines = []
        for line in proc.stdout:
            if line.strip():
                lines = (lines + [line.strip()])[-8:]
                status(line.strip())
    if proc.returncode:
        raise RuntimeError('\n'.join(lines)[-1200:] or 'NVIDIA worker stopped unexpectedly.')


def install(status=print):
    ready = ROOT / 'ready'
    if ready.exists() and PY.exists():
        return
    import ctypes
    try:
        cuda = ctypes.WinDLL('nvcuda.dll', winmode=0x800)
        version = ctypes.c_int()
        if cuda.cuInit(0) or cuda.cuDriverGetVersion(ctypes.byref(version)) or version.value < 12080:
            raise OSError
    except OSError as exc:
        raise RuntimeError('NVIDIA mode needs a CUDA 12.8 compatible graphics driver. '
                           'Update the NVIDIA driver or choose CPU for visible marks.') from exc
    ROOT.mkdir(parents=True, exist_ok=True)
    for url, expected in ARCHIVES:
        target = ROOT / url.split('/')[-1]
        status('Preparing private runtime  /  ' + target.name)
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            with urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Invalid runtime download. Retry setup.')
            target.write_bytes(data)
        with ZipFile(target) as archive:
            archive.extractall(PY.parent)
    (PY.parent / 'python312._pth').write_text(
        'python312.zip\n.\nLib/site-packages\n../engine\n../engine/band\nimport site\n')
    common = ['-m','pip','--isolated','install','--only-binary=:all:',
              '--disable-pip-version-check','--no-cache-dir','--no-warn-script-location',
              '--progress-bar','off','--no-compile','--timeout','180']
    status('Installing PyTorch and NVIDIA support. The first download can take several minutes.')
    run(common + ['--index-url','https://download.pytorch.org/whl/cu128',
                  'torch==2.10.0+cu128','torchvision==0.25.0+cu128'], status)
    status('Installing image and model libraries…')
    run(common + ['numpy==2.2.6','opencv-python-headless==4.12.0.88','Pillow>=11.3',
                  'diffusers==0.43.0','accelerate==1.16.0','transformers==5.23.0',
                  'requests>=2.31','imageio-ffmpeg==0.6.0'], status)
    run(['-c','import torch, cv2; from diffusers import StableDiffusionControlNetImg2ImgPipeline; print(torch.cuda.get_device_name())'], status)
    ready.write_text('1')


def prepare(status=print):
    install(status)
    engine = ROOT / 'engine'
    for name in ['main.py', 'invisible.py', 'download_models.py', 'band/remaster.py',
                 'band/sinthid_remover.py', 'band/bandmix.py', 'band/LICENSE']:
        dest = engine / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = (BASE / 'engine' if getattr(sys, 'frozen', False) else BASE) / name
        dest.write_bytes(src.read_bytes())
    return engine

