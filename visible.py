"""Interactive repair of one or more visible marks on a photo or a fixed video overlay."""
import argparse
from pathlib import Path
from tkinter import Tk, filedialog

from main import SmartWatermarkRemover, VIDEOS, cv2


def output_path(source):
    ext = '.mp4' if source.suffix.lower() in VIDEOS else '.png'
    dest = source.with_name(source.stem + '_repaired' + ext)
    index = 2
    while dest.exists():
        dest = source.with_name(f'{source.stem}_repaired_{index}{ext}')
        index += 1
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', type=Path)
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    args = parser.parse_args()
    src = args.file
    if src is None:
        window = Tk()
        window.withdraw()
        try:
            name = filedialog.askopenfilename(title='Choose a photo or video with a visible mark')
        finally:
            window.destroy()
        if not name:
            return
        src = Path(name)
    app = SmartWatermarkRemover(device=args.device)
    print('Device:', app.load_models(), flush=True)
    video = src.suffix.lower() in VIDEOS
    if video:
        print('Paint only stationary overlays. This selection applies to every frame.')
    repair = app.remove_from_video if video else app.remove_from_image
    result = repair(src, output_path(src))
    print('Saved', result.output_path)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        raise SystemExit(f'Repair stopped: {exc}')
