# Local Watermark Repair

[**Download the Windows x64 app**](https://github.com/quasaritis/local-watermark-repair/releases/latest/download/LocalWatermarkRepair.exe) · [Release notes and checksum](https://github.com/quasaritis/local-watermark-repair/releases/latest)

Run **LocalWatermarkRepair.exe** on Windows 10 or 11 x64. No Python installation, command prompt or administrator access is needed. The first launch can take a few seconds while the app unpacks. The executable is unsigned.

## Repair a visible mark

1. Choose **Open file** or drop a photo or video onto the EXE in File Explorer.
2. In **Visible marks**, brush over just the logo or text. Right-click to erase. **Ctrl+Z** undoes a stroke.
3. Choose **Preview repair**. Hold **Space** to compare with the original.
4. Select **Save a copy** and choose a new PNG or MP4 filename. The source stays untouched.

The CPU option works offline. Photos and videos stay on your computer. The app fills selected pixels from the surrounding area. Large marks or busy backgrounds may leave artifacts. A selection may cover up to 10% of the frame. The first-frame video mask stays fixed throughout the clip. The output uses a constant frame rate with AAC audio if present.

## Optional NVIDIA features

Choose **NVIDIA GPU** for visible repair or **SynthID lab** for experimental image-only processing. On first use, confirm the download in the app. It prepares a private runtime under `%LOCALAPPDATA%\LocalWatermarkRepair\v1`. No changes to your system Python are needed.

- Allow about 3.5 GB of downloads for NVIDIA processing and another 2.9 GB for SynthID lab. Keep 20 GB of disk space free during setup.
- Use a compatible NVIDIA card and a driver supporting CUDA 12.8 or newer. The local image experiment was developed on a 6 GB RTX 3050 Laptop GPU.
- Components come from Python.org, PyPI, PyTorch and Hugging Face. Model licenses apply separately. Only the components are downloaded. No media is uploaded for processing.
- **SynthID removal is unverified.** This is an image reconstruction experiment, not a detector. It can change texture and facial details. The stronger setting increases that risk. See the verification notes below.

## Build the EXE from source

Use a fresh Windows x64 Python 3.12 environment with Tk. Run these commands in the repository folder.

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements-build.txt
    .venv\Scripts\python.exe build_windows.py

The build produces `dist/LocalWatermarkRepair.exe` and runs its offline self-test. Run `LocalWatermarkRepair.exe --self-test` to check the brush, undo, preview, photo and video exports and decoded audio. After GPU setup, `--test-installed-gpu` exercises visible repair through the installed NVIDIA engine. On failure, inspect `%TEMP%\LocalWatermarkRepair-test.log`. Third-party notices ship with the release.

## Python launchers and command line

Repair selected visible overlays in photos and videos, or experiment with an invisible image watermark workflow. Processing runs locally. Use media you own or have permission to edit.

| Launcher | Input | How it works |
| --- | --- | --- |
| Visible.cmd | Photo or video | Brush over visible marks, preview, then save a copy. CPU or NVIDIA CUDA. |
| Run.cmd | Photo only | Experimental SynthID processing. Requires NVIDIA CUDA and downloaded weights. |

## Repair visible marks

With Python 3.12 and Tk installed, install the visible-only dependencies from the project folder. For GPU support, first install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/).

    python -m pip install torch numpy opencv-python imageio-ffmpeg
    python main.py doctor

Double-click Visible.cmd and choose a photo or video. Paint only the marks using the left mouse button. Right-click to erase, use + or - to change brush size and R to reset. Press Enter to preview, B to go back, S to save, or Esc to cancel. The output is saved alongside the input as a new PNG or MP4.

The brush covers up to 10% of the frame. It estimates missing pixels from nearby colors and may soften complex details. It does not recover hidden content. Video uses a fixed first-frame mask, re-encodes frames at a constant rate and converts audio to AAC. Moving logos are not tracked. No automatic detection is claimed.

For a precise mask, supply a black image of the same dimensions with the areas to repair painted white.

    python main.py image -i photo.png -o repaired.png --mask mask.png
    python main.py video -i clip.mp4 -o repaired.mp4 --rect 20 20 80 32

## Experimental SynthID image processing

**Removal is unverified.** In one trial Gemini reported no Google SynthID on the original or the detail-preserved upload. The stronger version hit a verification limit. Gemini labeled the processed uploads as JPEG. A change in Content Credentials does not establish watermark removal.

Double-click Run.cmd and choose the original photo. No brush or rectangle is needed. Keep the window open until the output path appears. The new file ends in _candidate.png and is saved beside the source. A number is added if necessary. Existing files are protected.

This uses an NVIDIA GPU for Stable Diffusion 1.5 and Canny ControlNet and the CPU for final detail mixing. It generates a temporary reference in overlapping 640 px tiles. Only a band of the reference detail is mixed into the original. Fine textures can change, especially on faces, lettering and patterns. Use a single 8-bit photo. Check orientation, color and fine detail before using the output. Metadata may change. The program makes no network requests during processing.

The program cannot detect SynthID. A saved image only means processing finished. To test externally, compare the original and the candidate separately in Gemini using https://support.google.com/gemini/answer/16722517 . Check the SynthID result specifically. A negative result without a positive original is inconclusive. External verification uploads your photo to Google.

## Python source installation for the experimental workflow

Install Python 3.12 with CUDA-enabled torch and matching torchvision. Run Setup.cmd. It uses a local .gpu virtual environment with access to system packages, checks CUDA and downloads about 2.9 GB of pinned model files. Only the code is in the ZIP. Model licenses apply separately.

## Commands

    python main.py invisible -i "photo.png" -o "candidate.png"
    python main.py doctor
    .gpu\Scripts\python.exe -m unittest test test_invisible

The older image, video and batch subcommands only repair visible marks. They do not run this pipeline.

## Source and modifications

Adapted from https://github.com/balyakin/synthid-remover/tree/09999e131550566aa5575073926a9186686fd23b (MIT, see band/LICENSE). The files in band implement the reference and detail mixing. The port uses CUDA FP16, local safetensors, model CPU offload, tiled VAE and OpenCV separable filters. The launcher uses the upstream Canny settings. This is experimental and results vary by photo.

Models downloaded by download_models.py

- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- https://huggingface.co/lllyasviel/control_v11p_sd15_canny

The default version limits local changes to at most five RGB levels per channel after mixing. This favors visual fidelity and may reduce watermark suppression. For the upstream mixing behavior, use python main.py invisible --upstream -i photo.png. This may change important details.
