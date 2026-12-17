import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import subprocess
from PIL import Image
import invisible


class InvisibleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "test image.png"
        Image.new("RGB", (257, 193), "green").save(self.src)
        self.original = self.src.read_bytes()

    def test_refuse_overwrite(self):
        with self.assertRaises(ValueError):
            invisible.process(self.src, self.src)
        self.assertEqual(self.original, self.src.read_bytes())

    def test_error_cleanup(self):
        with patch('download_models.repos', []), patch('subprocess.run', side_effect=subprocess.CalledProcessError(1, 'test')):
            with self.assertRaises(subprocess.CalledProcessError):
                invisible.process(self.src)
        self.assertEqual([self.src], list(self.root.iterdir()))

    def test_bandmix_real(self):
        def fake_reference(args, **kwargs):
            if args[1].name == "remaster.py":
                Image.new("RGB", (257, 193), "blue").save(args[3])
            else:
                real(args, **kwargs)
        real = subprocess.run
        with patch('download_models.repos', []), patch('subprocess.run', side_effect=fake_reference):
            output = invisible.process(self.src)
        with Image.open(output) as image:
            self.assertEqual(image.size, (257,193))
            self.assertEqual(image.getpixel((100,100)), (0,128,0))
        self.assertEqual(self.original, self.src.read_bytes())


if __name__ == "__main__":
    unittest.main()

