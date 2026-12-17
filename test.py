"""Run python test.py to exercise the available hardware with temporary fixtures."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from main import SmartWatermarkRemover, read_image


class TestRepair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / 'photo.png'
        self.mask = self.root / 'mask.png'
        self.dest = self.root / 'result.png'
        self.data = np.full((96, 160, 3), 64, np.uint8)
        self.data[25:42, 31:70] = 255
        self.data[80:, :] = 123
        self.area = self.data[:, :, 0] == 255
        cv2.imencode('.png', self.data)[1].tofile(self.src)
        cv2.imencode('.png', self.area.astype(np.uint8)*255)[1].tofile(self.mask)

    def verify(self, path):
        out = read_image(path)
        np.testing.assert_array_equal(out[~self.area], self.data[~self.area])
        self.assertLess(np.abs(out[self.area].astype(float)-64).mean(), 5)

    def test_visible_output_names(self):
        from visible import output_path
        self.assertEqual(output_path(self.src).name, 'photo_repaired.png')
        output_path(self.src).touch()
        self.assertEqual(output_path(self.src).name, 'photo_repaired_2.png')
        self.assertEqual(output_path(self.root / 'scene.MOV').name, 'scene_repaired.mp4')

    def test_cpu_mask(self):
        SmartWatermarkRemover(device='cpu', mask=self.mask).remove_from_image(self.src, self.dest)
        self.verify(self.dest)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_gpu_rect(self):
        app = SmartWatermarkRemover(device='cuda', rect=(31, 25, 39, 17))
        result = app.remove_from_image(self.src, self.dest)
        self.assertEqual(result.metadata['device'], 'cuda')
        self.verify(self.dest)

    def test_brush_preview(self):
        from unittest.mock import patch
        actions = iter(['paint', 13, ord('b'), ord('r'), 'paint', 13, ord('s')])
        def wait(delay):
            action = next(actions)
            if action == 'paint':
                callback.call_args.args[1](cv2.EVENT_LBUTTONDOWN, 48, 54+33,
                                            cv2.EVENT_FLAG_LBUTTON, None)
                return -1
            return action
        with patch.multiple(cv2, namedWindow=lambda *a: None, imshow=lambda *a: None,
                            waitKey=wait, getWindowProperty=lambda *a: 1,
                            destroyAllWindows=lambda: None), patch.object(cv2, 'setMouseCallback') as callback:
            result = SmartWatermarkRemover().remove_from_image(self.src, self.dest)
        self.assertTrue(0 < result.metadata['selected_pixels'] < 150)
        np.testing.assert_array_equal(read_image(self.src), self.data)

    def test_nearly_full_frame(self):
        app = SmartWatermarkRemover(rect=(1, 1, 159, 95))
        with self.assertRaisesRegex(ValueError, '10%'):
            app.remove_from_image(self.src, self.dest)
        self.assertFalse(self.dest.exists())

    def test_invalid_input(self):
        app = SmartWatermarkRemover(rect=(0, 0, 160, 96))
        with self.assertRaises(ValueError):
            app.remove_from_image(self.src, self.dest)
        self.assertFalse(self.dest.exists())
        with self.assertRaises(FileExistsError):
            app.remove_from_image(self.src, self.src)

    def test_batch_video_audio(self):
        exe = shutil.which('ffmpeg')
        if not exe:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        video = self.root / 'clip.mp4'
        subprocess.run([exe, '-loglevel', 'error', '-loop', '1', '-framerate', '12',
                        '-i', str(self.src), '-f', 'lavfi', '-i', 'sine=frequency=440',
                        '-t', '1', '-pix_fmt', 'yuv420p', str(video)], check=True)
        app = SmartWatermarkRemover(mask=self.mask)
        photo, clip = app.process_batch([self.src, video], self.root / 'results')
        self.verify(photo.output_path)
        cap = cv2.VideoCapture(clip.output_path)
        try:
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 12)
            for _ in range(12):
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertLess(abs(frame[self.area].mean()-64), 10)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()
        sound = subprocess.check_output([exe, '-loglevel', 'error', '-i', clip.output_path,
                                         '-map', '0:a:0', '-f', 's16le', 'pipe:1'])
        self.assertGreater(np.frombuffer(sound, np.int16).std(), 100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
