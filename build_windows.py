"""Run with a clean Windows x64 Python 3.12 environment and requirements-build.txt."""
from pathlib import Path
import shutil
import subprocess
import sys
import imageio_ffmpeg
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
build = root/'build'
build.mkdir(exist_ok=True)
icon = Image.new('RGBA',(256,256))
d = ImageDraw.Draw(icon)
d.rounded_rectangle((4,4,252,252),54,fill='#17212a')
d.ellipse((28,28,228,228),fill='#79ebca')
d.line((85,171,171,85),width=28,fill='#0b302a')
for x,y,r in [(85,171,14),(171,85,14),(98,93,11)]:
    d.ellipse((x-r,y-r,x+r,y+r),fill='#0b302a')
icon.save(build/'repair.ico',sizes=[(n,n) for n in (16,24,32,48,64,128,256)])
shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(),build/'ffmpeg.exe')
site = Path(imageio_ffmpeg.__file__).parent.parent
notices = [Path(sys.base_prefix)/'LICENSE.txt',site/'cv2/LICENSE.txt',site/'cv2/LICENSE-3RD-PARTY.txt']
for lib in ['numpy','pillow','imageio_ffmpeg','pyinstaller']:
    folder = next(site.glob(lib+'-*.dist-info'))
    notices.extend(p for p in folder.rglob('LICENSE*') if p.is_file())
for lib in ['tcl8.6','tk8.6']:
    notices.append(Path(sys.base_prefix)/'tcl'/lib/'license.terms')
with (root/'THIRD-PARTY.txt').open('w',encoding='utf8') as out:
    out.write('FFmpeg 7.1 essentials from imageio-ffmpeg 0.6.0 (Gyan, GPL v3).\n'
              'https://www.gyan.dev/ffmpeg/builds/  https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz\n'
              'https://github.com/imageio/imageio-ffmpeg/tree/v0.6.0\n')
    for p in notices:
        if p.exists():
            out.write('\n\n'+p.parent.name+'/'+p.name+'\n\n'+p.read_text(encoding='utf8',errors='replace'))
args = [sys.executable,'-m','PyInstaller','--noconfirm','--windowed','--onefile','--noupx',
        '--name','LocalWatermarkRepair','--icon','build/repair.ico','--specpath','.',
        '--add-data','build/repair.ico;.', '--add-binary','build/ffmpeg.exe;.',
        '--add-data','THIRD-PARTY.txt;.', '--exclude-module','torch','--exclude-module','imageio_ffmpeg']
for item in ['main.py','invisible.py','download_models.py','band/remaster.py','band/bandmix.py',
             'band/sinthid_remover.py','band/LICENSE']:
    args += ['--add-data',item+';engine/'+str(Path(item).parent)]
subprocess.run(args+['desktop.py'],cwd=root,check=True)
subprocess.run([root/'dist/LocalWatermarkRepair.exe','--self-test'],check=True,timeout=180)

