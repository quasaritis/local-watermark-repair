"""Default: experimental invisible image processing. Use image/video/batch for visible marks."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

if __name__ == '__main__' and (len(sys.argv) == 1 or sys.argv[1] == 'invisible'):
    if len(sys.argv) > 1:
        sys.argv.pop(1)
    from invisible import main as invisible_main
    try:
        invisible_main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Processing failed: {exc}')
    sys.exit(0)

import cv2
import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


def has_cuda():
    return torch is not None and torch.cuda.is_available()

VIDEOS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v'}


@dataclass
class ProcessingResult:
    status: str
    input_path: str
    output_path: str
    model_used: str
    processing_time_ms: float
    original_size: int
    final_size: int
    metadata: dict

    def to_dict(self):
        return asdict(self)

    def save_report(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding='utf8')


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f'Expected a readable 8-bit image: {path}')
    return image


def validate_area(area):
    fraction = area.mean()
    if not fraction:
        raise ValueError('Paint over a small visible mark first')
    if fraction > 0.10:
        raise ValueError('Selection exceeds 10% of the frame. Only cover the visible mark.')
    return area


def select_region(frame, device):
    """Paint on a preview and review a full-resolution repair before accepting."""
    h, w = frame.shape[:2]
    scale = min(1, 1100 / w, 600 / h)
    size = max(1, round(w*scale)), max(1, round(h*scale))
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    source = np.ascontiguousarray(frame[:, :, :3])
    preview = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    strokes = np.zeros(preview.shape[:2], np.uint8)
    title = 'Visible marks only | Esc cancels'
    radius = 5
    last = cursor = result = None
    message = ''
    dirty = True
    bar = 54

    def mouse(event, x, y, flags, param):
        nonlocal last, cursor, dirty, message
        if result is not None:
            return
        dirty = True
        y -= bar
        if not (0 <= x < size[0] and 0 <= y < size[1]):
            last = cursor = None
            return
        cursor = (x, y)
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            last = None
        if flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
            color = 0 if flags & cv2.EVENT_FLAG_RBUTTON else 255
            cv2.line(strokes, last or cursor, cursor, color, radius*2)
            last = cursor
            message = ''
        else:
            last = None

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(title, mouse)
        while True:
            if dirty:
                if result is None:
                    view = preview.copy()
                    active = strokes > 0
                    view[active] = view[active] * .4 + np.array([25, 40, 150])
                    if cursor:
                        cv2.circle(view, cursor, radius, (255, 255, 255), 1)
                    help_line = 'Left: paint   Right: erase   +/-: size   R: reset   Enter: preview'
                    status = message or f'Only paint the visible mark. Selected {active.mean():.2%} (max 10%).'
                else:
                    view = result
                    help_line = 'Preview   |   S: save and continue    B: back to brush    Esc: cancel'
                    status = 'Video uses this same mask on every frame.'
                canvas = np.zeros((size[1]+bar, max(650, size[0]), 3), np.uint8)
                canvas[bar:, :size[0]] = view
                for y, line in [(20, help_line), (42, status)]:
                    cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                                .48, (245, 245, 245), 1, cv2.LINE_AA)
                cv2.imshow(title, canvas)
                dirty = False
            key = cv2.waitKey(25) & 255
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError('Cancelled. No output saved.')
            if key == 255:
                continue
            dirty = True
            if result is not None:
                if key in (ord('s'), ord('S')):
                    return area
                if key in (ord('b'), ord('B')):
                    result = None
            elif key in (13, 10, 32):
                area = cv2.resize(strokes, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                try:
                    validate_area(area)
                except ValueError as exc:
                    message = str(exc)
                    continue
                repaired = Repair(area, device)(source.copy())
                result = cv2.resize(repaired, size, interpolation=cv2.INTER_AREA)
            elif key in (ord('r'), ord('R')):
                strokes.fill(0)
                message = ''
            elif key in (ord('+'), ord('=')):
                radius = min(30, radius+1)
            elif key == ord('-'):
                radius = max(1, radius-1)
    finally:
        cv2.destroyAllWindows()


def make_mask(frame, mask=None, rect=None, device="auto"):
    if mask is None and rect is None:
        if device == "auto":
            device = "cuda" if has_cuda() else "cpu"
        return select_region(frame, device)
    h, w = frame.shape[:2]
    if mask is not None:
        if rect is not None:
            raise ValueError('Choose either mask or rect')
        data = read_image(mask, cv2.IMREAD_GRAYSCALE)
        if data.shape != (h, w):
            raise ValueError(f'Mask must be {w} x {h}')
        area = data > 127
    else:
        x, y, rw, rh = rect
        if min(x, y) < 0 or min(rw, rh) <= 0 or x+rw > w or y+rh > h:
            raise ValueError(f'Rectangle must fit inside {w} x {h}')
        area = np.zeros((h, w), bool)
        area[y:y+rh, x:x+rw] = True
    return validate_area(area)


class Repair:
    """Reuse a cropped mask pyramid across frames of a fixed overlay."""
    def __init__(self, area, device):
        x, y, w, h = cv2.boundingRect(area.astype(np.uint8))
        self.crop = np.s_[max(0,y-32):y+h+32, max(0,x-32):x+w+32]
        self.mask = area[self.crop].astype(np.uint8)
        self.device = device
        if device == 'cuda':
            known = torch.as_tensor(self.mask, device=device)[None, None] == 0
            self.levels = []
            # Precompute valid sample counts for normalized downsampling.
            while True:
                counts = F.avg_pool2d(known.float(), 2, ceil_mode=True,
                                      count_include_pad=False)
                self.levels.append((known, counts.clamp_min(0.25).reciprocal()))
                known = counts > 0
                if min(counts.shape[-2:]) <= 1 or max(counts.shape[-2:]) <= 4:
                    if known.all().item():
                        break

    def __call__(self, frame):
        patch = frame[self.crop]
        if self.device == 'cpu':
            frame[self.crop] = cv2.inpaint(patch, self.mask, 3, cv2.INPAINT_TELEA)
            return frame
        values = torch.as_tensor(patch, device='cuda').permute(2, 0, 1)[None].float()
        pyramid = []
        for known, scale in self.levels:
            values = values * known
            pyramid.append((known, values))
            values = F.avg_pool2d(values, 2, ceil_mode=True, count_include_pad=False) * scale
        # Restore known pixels at every resolution while diffusing boundary colors.
        for known, original in reversed(pyramid):
            values = F.interpolate(values, size=original.shape[-2:], mode='bilinear',
                                   align_corners=False)
            values = torch.where(known, original, values)
            for _ in range(4):
                smooth = F.avg_pool2d(values, 3, stride=1, padding=1, count_include_pad=False)
                values = torch.where(known, original, smooth)
        patch[:] = values[0].permute(1, 2, 0).round().byte().cpu().numpy()
        return frame


def video_file(src, dest, device, mask, rect, fps):
    ffmpeg = str(Path(sys._MEIPASS) / 'ffmpeg.exe') if getattr(sys, 'frozen', False) else shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cap = cv2.VideoCapture(str(src))
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Cannot decode video: {src}')
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('Invalid source frame rate')
        h, w = frame.shape[:2]
        repair = Repair(make_mask(frame, mask, rect, device), device)
        args = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
                '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-framerate', str(rate),
                '-i', 'pipe:0', '-i', str(src), '-map', '0:v:0', '-map', '1:a?',
                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17',
                '-pix_fmt', 'yuv420p' if not (w%2 or h%2) else 'yuv444p', '-c:a', 'aac']
        if fps is not None:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError('FPS must be positive')
            args.extend(['-r', str(fps)])
        count = 0
        with subprocess.Popen(args + [str(dest)], stdin=subprocess.PIPE,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
            while ok:
                proc.stdin.write(memoryview(repair(frame)))
                count += 1
                if count % 100 == 0:
                    print(f'Processed {count} frames', flush=True)
                ok, frame = cap.read()
        if proc.returncode:
            raise RuntimeError('FFmpeg encoding failed')
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected > count + 1:
            raise RuntimeError(f'Video ended early at {count} of {expected} frames')
        return dict(processed_frames=count, fps=fps or rate, width=w, height=h)
    finally:
        cap.release()


class SmartWatermarkRemover:
    def __init__(self, model_dir=None, model_type='auto', *, device='auto', mask=None, rect=None):
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Device must be auto, cpu or cuda')
        self.device = ('cuda' if has_cuda() else 'cpu') if device == 'auto' else device
        self.mask, self.rect = mask, rect
        self.model_type = model_type

    def load_models(self):
        if self.device == 'cuda':
            if not has_cuda():
                raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch or use --device cpu')
            torch.ones(1, device='cuda').sum().item()
            return torch.cuda.get_device_name()
        return 'OpenCV CPU'

    def _run(self, input_path, output_path, video, method, fps=None):
        src, dest = Path(input_path), Path(output_path)
        method = self.model_type if method == 'auto' else method
        if method not in ('auto', 'openinpaint'):
            raise ValueError('No trained generative models supplied. Use auto or openinpaint.')
        device = 'cpu' if method == 'openinpaint' else self.device
        if device == 'cuda':
            self.load_models()
        if not src.is_file():
            raise FileNotFoundError(src)
        if dest.exists():
            raise FileExistsError(f'Output exists. Choose a new filename: {dest}')
        if video and dest.suffix.lower() not in ('.mp4', '.mov', '.mkv', '.avi'):
            raise ValueError('Use MP4, MOV, MKV or AVI for video output')
        dest.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path = Path(tmp) / dest.name
            if video:
                info = video_file(src, path, device, self.mask, self.rect, fps)
            else:
                image = read_image(src)
                area = make_mask(image, self.mask, self.rect, device)
                color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[:, :, :3]
                repaired = Repair(area, device)(color)
                if image.ndim == 2:
                    image = repaired[:, :, 0]
                if image.ndim == 3 and image.shape[2] == 4 and path.suffix.lower() in ('.jpg', '.jpeg'):
                    raise ValueError('Use PNG to retain transparency')
                ok, data = cv2.imencode(path.suffix, image)
                if not ok:
                    raise RuntimeError('Image encoding failed')
                data.tofile(path)
                info = dict(selected_pixels=int(area.sum()))
            if not path.stat().st_size:
                raise RuntimeError('Empty output')
            path.rename(dest)
        info['device'] = device
        return ProcessingResult('success', str(src), str(dest),
                                'CUDA multiscale fill' if device == 'cuda' else 'OpenCV Telea',
                                (time.perf_counter()-start)*1000, src.stat().st_size,
                                dest.stat().st_size, info)

    def remove_from_image(self, input_path, output_path, method='auto'):
        return self._run(input_path, output_path, False, method)

    def remove_from_video(self, input_path, output_path, method='auto', fps=None):
        return self._run(input_path, output_path, True, method, fps)

    def process_batch(self, input_paths, output_dir, method='auto'):
        results = []
        for item in input_paths:
            src = Path(item)
            video = src.suffix.lower() in VIDEOS
            dest = Path(output_dir) / (src.stem + '_cleaned' + ('.mp4' if video else '.png'))
            results.append(self._run(src, dest, video, method))
        return results


def remove_from_image(input_path, output_path, method='auto', **options):
    return SmartWatermarkRemover(**options).remove_from_image(input_path, output_path, method)


def remove_from_video(input_path, output_path, method='auto', fps=None, **options):
    return SmartWatermarkRemover(**options).remove_from_video(input_path, output_path, method, fps)


def process_batch(input_paths, output_dir, method='auto', **options):
    return SmartWatermarkRemover(**options).process_batch(input_paths, output_dir, method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('invisible', help='Experimental CUDA SynthID processing for a single photo')
    commands.add_parser('doctor', help='Test local GPU')
    for name in ('image', 'video', 'batch'):
        p = commands.add_parser(name, description='Omit mask and rect to brush over a visible mark (max 10%).')
        if name == 'batch':
            p.add_argument('-i', '--input', required=True, nargs='+')
            p.add_argument('-o', '--output-dir', default='output')
        else:
            p.add_argument('-i', '--input', required=True)
            p.add_argument('-o', '--output', required=True)
        if name == 'video':
            p.add_argument('-f', '--fps', type=float)
        p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
        p.add_argument('-m', '--method', choices=['auto', 'openinpaint'], default='auto',
                       help='openinpaint forces OpenCV CPU')
        group = p.add_mutually_exclusive_group()
        group.add_argument('--mask', help='Same size black image with white areas to repair')
        group.add_argument('--rect', nargs=4, type=int, metavar=('X','Y','WIDTH','HEIGHT'))
    args = parser.parse_args()
    if args.command == 'doctor':
        if torch is not None:
            print('PyTorch', torch.__version__, 'CUDA', torch.version.cuda)
        print('Device:', SmartWatermarkRemover().load_models())
        return
    app = SmartWatermarkRemover(device='cpu' if args.method == 'openinpaint' else args.device,
                                mask=args.mask, rect=args.rect)
    print('Device:', app.load_models(), flush=True)
    if args.command == 'batch':
        results = app.process_batch(args.input, args.output_dir)
    elif args.command == 'video':
        results = [app.remove_from_video(args.input, args.output, fps=args.fps)]
    else:
        results = [app.remove_from_image(args.input, args.output)]
    for result in results:
        print(result.model_used, '->', result.output_path)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        sys.exit(f'Error: {exc}')

