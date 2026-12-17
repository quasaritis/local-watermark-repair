"""Windows desktop front end. No system Python is required by the frozen app."""
from pathlib import Path
import os
import queue
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import gpu_runtime as gpu
from main import VIDEOS, Repair, SmartWatermarkRemover, read_image, validate_area

BG, PANEL, WELL, LINE = '#15191f', '#1c222b', '#10141a', '#303946'
TEXT, SOFT, MINT, INK = '#f0f4fa', '#aab8c9', '#79ebca', '#0b302a'
FONT = 'Segoe UI'


def frame(parent, bg=PANEL, **kw):
    return tk.Frame(parent, bg=bg, **kw)


def label(parent, text, size=10, color=TEXT, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent['bg'], fg=color, anchor='w',
                    font=(FONT, size, 'bold' if bold else 'normal'), **kw)


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, relief='flat', bd=0,
                     bg=MINT if primary else LINE, fg=INK if primary else TEXT,
                     activebackground='#acf5dc' if primary else '#465468',
                     activeforeground=INK if primary else TEXT, cursor='hand2',
                     disabledforeground='#737e8d', padx=14, pady=8,
                     font=(FONT, 10, 'bold'))


def segmented(parent, items, callback):
    bar = frame(parent, WELL)
    bar.pack(fill='x', pady=(5, 7))
    options = []
    for i, text in enumerate(items):
        b = button(bar, text, lambda j=i: callback(j))
        b.config(padx=2, pady=6)
        b.pack(side='left', expand=True, fill='x', padx=2, pady=2)
        options.append(b)
    return options


def highlight(items, index):
    for i, b in enumerate(items):
        b.configure(bg='#284841' if index == i else WELL, fg=MINT if index == i else SOFT)


class Studio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Local Watermark Repair')
        self.configure(bg=BG)
        self.geometry(f'{min(1140,self.winfo_screenwidth()-40)}x{min(740,self.winfo_screenheight()-85)}')
        self.minsize(860, 620)
        icon = gpu.BASE / 'repair.ico'
        if icon.exists():
            self.iconbitmap(str(icon))
        self.source = self.photo = self.mask = self.preview = self.last = None
        self.history = []
        self.busy = self.video = False
        self.mode = self.tool = self.device = 0
        self.events = queue.Queue()
        self.protocol('WM_DELETE_WINDOW', self.close_app)
        head = frame(self, PANEL)
        head.pack(fill='x')
        logo = tk.Canvas(head, width=38, height=38, bg=PANEL, highlightthickness=0)
        logo.pack(side='left', padx=(20,10), pady=14)
        logo.create_oval(2,2,36,36, fill=MINT, outline='')
        logo.create_line(11,26,26,11, width=5, fill=INK, capstyle='round')
        logo.create_oval(11,10,15,14,fill=INK, outline='')
        label(head,'Local Watermark Repair',14, bold=True).pack(side='left')
        self.open_btn = button(head,'Open file', self.choose)
        self.open_btn.pack(side='right', padx=20)
        foot = frame(self, PANEL)
        foot.pack(side='bottom',fill='x')
        self.status = label(foot,'Ready',9,SOFT)
        self.status.pack(side='left', padx=16, pady=10)
        self.progress = ttk.Progressbar(foot, mode='indeterminate', length=140)
        self.reveal = button(foot,'Open folder', self.reveal_folder)
        self.output = None
        side = frame(self, width=302)
        side.pack(side='right', fill='y', padx=(0,14), pady=14)
        side.pack_propagate(False)
        self.save_btn = button(side,'Save a copy',self.export,True)
        self.save_btn.pack(side='bottom',fill='x',padx=18,pady=(6,18))
        self.preview_btn = button(side,'Preview repair',self.toggle_preview)
        self.preview_btn.pack(side='bottom',fill='x',padx=18,pady=2)
        controls = frame(side)
        controls.pack(fill='both',padx=18,pady=8,expand=True)
        label(controls,'Repair mode',11,bold=True).pack(fill='x')
        self.modes = segmented(controls,['Visible marks','SynthID lab'], self.switch)
        self.hint = label(controls,'',10,SOFT,wraplength=261,justify='left')
        self.hint.pack(fill='x')
        frame(controls, LINE,height=1).pack(fill='x',pady=6)
        self.tools = frame(controls)
        self.tools.pack(fill='x')
        self.brushes = segmented(self.tools,['Brush','Eraser'],self.set_tool)
        self.radius = tk.IntVar(value=18)
        self.diameter = label(self.tools,'Brush size   18 px',10,bold=True)
        self.diameter.pack(fill='x')
        self.scale = tk.Scale(self.tools, from_=2,to=120,variable=self.radius,showvalue=False,
                              orient='horizontal',bg=PANEL,troughcolor=WELL,fg=TEXT,
                              highlightthickness=0,bd=0,activebackground=MINT,sliderlength=18,
                              command=lambda x:self.diameter.config(text=f'Brush size   {x} px'))
        self.scale.pack(fill='x',pady=(4,10))
        row = frame(self.tools)
        row.pack(fill='x')
        self.undo_btn = button(row,'Undo',self.undo)
        self.undo_btn.pack(side='left',expand=True,fill='x',padx=(0,4))
        self.clear_btn = button(row,'Clear',self.clear)
        self.clear_btn.pack(side='left',expand=True,fill='x')
        self.lab = frame(controls)
        self.strong = tk.BooleanVar(value=False)
        self.check = tk.Checkbutton(self.lab, text='Use stronger settings',variable=self.strong,
            bg=PANEL,fg=TEXT,activebackground=PANEL,activeforeground=MINT,selectcolor=WELL,
            font=(FONT,10))
        self.check.pack(anchor='w')
        label(self.lab,'Stronger processing can change faces and fine textures.',9,SOFT,
              wraplength=258,justify='left').pack(fill='x',pady=6)
        self.hardware = frame(controls)
        self.hardware.pack(fill='x',pady=(4,0))
        label(self.hardware,'Processor',10,bold=True).pack(fill='x')
        self.devices = segmented(self.hardware,['CPU','NVIDIA GPU'],self.set_device)
        stage = frame(self,WELL)
        stage.pack(fill='both',expand=True,padx=14,pady=14)
        top = frame(stage,PANEL)
        top.pack(fill='x')
        self.meta = label(top,'No file selected',10,SOFT)
        self.meta.pack(side='left',padx=14,pady=10)
        self.view = label(top,'',9,MINT,True)
        self.view.pack(side='right',padx=14)
        self.canvas = tk.Canvas(stage,bg=WELL,highlightthickness=0)
        self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.render())
        self.canvas.bind('<Motion>',self.cursor_ring)
        self.canvas.bind('<Leave>',lambda e:self.canvas.delete('cursor'))
        for key in [1,3]:
            self.canvas.bind(f'<ButtonPress-{key}>',self.start)
            self.canvas.bind(f'<B{key}-Motion>',self.stroke)
            self.canvas.bind(f'<ButtonRelease-{key}>',self.end)
        self.comparing = False
        self.bind('<KeyPress-space>', lambda e:self.compare(True))
        self.bind('<KeyRelease-space>', lambda e:self.compare(False))
        self.bind('<FocusOut>', lambda e:self.compare(False))
        self.bind('<Control-o>',lambda e:self.choose())
        self.bind('<Control-z>',lambda e:self.undo())
        self.bind('<Control-s>',lambda e:self.export())
        self.sync()
        self.after(90,self.pump)

    def close_app(self):
        if self.busy:
            messagebox.showinfo('Working','Wait for processing to finish before closing.')
        else:
            self.destroy()

    def sync(self):
        lab, loaded = self.mode, self.source is not None
        highlight(self.modes,lab)
        highlight(self.brushes,self.tool)
        highlight(self.devices,self.device)
        for b in [self.open_btn,*self.devices,*self.brushes,*self.modes,self.scale,self.check]:
            b.config(state='disabled' if self.busy else 'normal')
        if self.video:
            self.modes[1].config(state='disabled')
        if lab:
            self.tools.pack_forget()
            self.lab.pack(fill='x',before=self.hardware)
            self.devices[0].config(state='disabled')
            msg = ('Experimental image processing. SynthID removal is unverified. '
                   'The first run downloads the NVIDIA engine and models.')
        else:
            self.lab.pack_forget()
            self.tools.pack(fill='x',before=self.hardware)
            msg = ('Paint over a fixed logo on frame one. The same mask applies to every frame.'
                   if self.video else 'Paint over a mark. Right-click to erase. Cover up to 10% of the image.')
        self.hint.config(text=msg)
        active = not self.busy and loaded
        marked = loaded and bool(self.mask.getbbox())
        for b, enabled in [(self.save_btn,active and (lab or marked)),
                           (self.preview_btn,active and not lab and marked),
                           (self.undo_btn,not self.busy and bool(self.history)),
                           (self.clear_btn,not self.busy and marked)]:
            b.config(state='normal' if enabled else 'disabled')
        self.save_btn.config(text='Process and save' if lab else 'Save a copy')
        self.preview_btn.config(text=('Preview unavailable' if lab else
                                'Back to mask' if self.preview is not None else 'Preview repair'))
        self.view.config(text='' if not loaded else 'PREVIEW' if self.preview is not None
                         else 'ORIGINAL' if lab else 'MASK')
        self.canvas.config(cursor='hand2' if not loaded else 'arrow' if lab else 'crosshair')

    def switch(self,i):
        if self.busy or (self.video and i):
            return
        if i and not self.mode:
            self.previous_device = self.device
            self.device = 1
        elif self.mode and not i:
            self.device = self.previous_device
        self.mode = i
        self.preview = None
        self.sync()
        self.render()

    def set_device(self,i):
        self.device = i
        self.preview = None
        self.sync()
        self.render()

    def set_tool(self,i):
        self.tool = i
        self.preview = None
        self.sync()
        self.render()

    def choose(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(filetypes=[
            ('Photos and videos','*.png *.jpg *.jpeg *.webp *.bmp *.mp4 *.mov *.mkv *.avi *.webm *.m4v'),
            ('All files','*.*')])
        if path:
            try:
                self.load(Path(path))
            except Exception as exc:
                messagebox.showerror('Cannot open file',str(exc))

    def load(self,path):
        video = path.suffix.lower() in VIDEOS
        if video:
            cap = cv2.VideoCapture(str(path))
            try:
                ok,raw = cap.read()
                if not ok:
                    raise ValueError('The first video frame could not be decoded.')
            finally:
                cap.release()
        else:
            raw = read_image(path)
        photo = Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB))
        self.source,self.photo,self.video = path,photo,video
        self.mask = Image.new('L',photo.size)
        self.history.clear()
        self.preview = None
        self.output = None
        self.reveal.pack_forget()
        name = path.name if len(path.name)<32 else path.name[:25]+'â€¦'+path.suffix
        self.meta.config(text=f'{name}    /    {photo.width} Ã— {photo.height}')
        self.status.config(text='First frame  â€¢  Audio retained when present' if video else 'Original file stays untouched')
        self.switch(0 if video else self.mode)

    def compare(self,original):
        if self.comparing != original:
            self.comparing = original
            if self.preview is not None:
                self.view.config(text='ORIGINAL' if original else 'PREVIEW')
                self.render()

    def render(self):
        c = self.canvas
        w,h = c.winfo_width(),c.winfo_height()
        if min(w,h)<20:
            return
        c.delete('all')
        if self.photo is None:
            x,y = w//2,h//2-40
            c.create_rectangle(x-34,y-28,x+34,y+22,outline=MINT,width=2)
            c.create_oval(x+10,y-19,x+20,y-9,fill=MINT,outline='')
            c.create_line(x-33,y+10,x-10,y-10,x+6,y+6,x+15,y-1,x+33,y+14,fill=MINT,width=2)
            c.create_text(x,y+66,text='Open a photo or video',font=(FONT,18,'bold'),fill=TEXT)
            c.create_text(x,y+106,text='Click here to browse   /   Ctrl + O',font=(FONT,11),fill=SOFT)
            return
        ratio = min(w/self.photo.width,h/self.photo.height)
        size = tuple(max(1,round(i*ratio)) for i in self.photo.size)
        self.origin = ((w-size[0])//2,(h-size[1])//2)
        self.ratio = ratio
        im = self.photo if self.comparing else (self.preview or self.photo)
        if getattr(self,'cache',None) != (id(im),size):
            self.scaled = im.resize(size,Image.Resampling.LANCZOS)
            self.cache = (id(im),size)
        view = self.scaled
        if self.preview is None and not self.mode:
            overlay = self.mask.resize(size,Image.Resampling.NEAREST).point(lambda n:n*0.62)
            view = Image.composite(Image.new('RGB',size,'#ff5068'),view,overlay)
        self.bitmap = ImageTk.PhotoImage(view)
        c.create_image(*self.origin,anchor='nw',image=self.bitmap)

    def cursor_ring(self,event):
        self.canvas.delete('cursor')
        if self.source and not self.mode and not self.busy and self.preview is None:
            x,y,r = event.x,event.y,max(1,self.radius.get()*self.ratio/2)
            for width,color in [(3,INK),(1,'white')]:
                self.canvas.create_oval(x-r,y-r,x+r,y+r,width=width,outline=color,tags='cursor')

    def start(self,event):
        if self.busy or self.mode or self.preview is not None:
            return
        if self.source is None:
            self.choose()
            return
        self.remember()
        self.paint = 0 if self.tool or event.num==3 else 255
        self.last = None
        self.stroke(event)

    def remember(self):
        limit = max(1,min(15,64000000//(self.mask.width*self.mask.height)))
        self.history = (self.history + [self.mask.copy()])[-limit:]

    def stroke(self,event):
        if self.busy or self.mode or self.preview is not None or not hasattr(self,'paint'):
            return
        from PIL import ImageDraw
        x,y = [int((a-b)/self.ratio) for a,b in zip((event.x,event.y),self.origin)]
        r = self.radius.get()/2
        brush = ImageDraw.Draw(self.mask)
        brush.line([self.last or (x,y),(x,y)],fill=self.paint,width=self.radius.get())
        brush.ellipse((x-r,y-r,x+r,y+r),fill=self.paint)
        self.last = (x,y)
        self.render()
        self.cursor_ring(event)

    def end(self,event):
        if hasattr(self,'paint'):
            del self.paint
            self.last = None
            self.sync()

    def undo(self):
        if not self.busy and not self.mode and self.history:
            self.mask = self.history.pop()
            self.preview = None
            self.sync()
            self.render()

    def clear(self):
        self.remember()
        self.mask = Image.new('L',self.photo.size)
        self.preview = None
        self.sync()
        self.render()

    def toggle_preview(self):
        if self.preview is not None:
            self.preview = None
            self.render()
            self.sync()
        else:
            self.begin(None)

    def export(self):
        if not self.source or self.busy:
            return
        suffix = '.mp4' if self.video else '.png'
        stem = self.source.stem + ('_candidate' if self.mode else '_repaired')
        dest = filedialog.asksaveasfilename(initialdir=self.source.parent,initialfile=stem+suffix,
                    filetypes=[('Video' if self.video else 'Image','*'+suffix)],defaultextension=suffix)
        if dest:
            path = Path(dest)
            if path.exists() or path.suffix.lower()!=suffix:
                messagebox.showerror('Choose a new name',f'Use a new {suffix} file. Existing files are protected.')
                return
            self.begin(path)

    def begin(self,dest):
        if self.busy:
            return
        if not self.mode:
            try:
                validate_area(np.asarray(self.mask)>0)
            except ValueError as exc:
                messagebox.showwarning('Adjust your mask',str(exc))
                return
        if self.device:
            needs_engine = not (gpu.ROOT/'ready').is_file()
            needs_models = self.mode and not (gpu.ROOT/'models-ready').exists()
            if needs_engine or needs_models:
                prompt = 'NVIDIA processing requires a compatible driver and a one-time download.\n\n'
                if needs_engine:
                    prompt += 'â€¢ Private runtime and packages (about 3.5 GB)\n'
                if needs_models:
                    prompt += 'â€¢ Stable Diffusion 1.5 and ControlNet weights (about 2.9 GB)\n'
                if not messagebox.askokcancel('Download optional components?',prompt+
                        '\nAllow 20 GB of free space. Your media stays on this PC.'):
                    return
        self.busy = True
        self.sync()
        self.status.config(text='Preparing local processingâ€¦')
        self.reveal.pack_forget()
        self.progress.pack(side='right',padx=16)
        self.progress.start(16)
        strong = self.strong.get()
        threading.Thread(target=self.worker,args=(dest,strong),daemon=True).start()

    def worker(self,dest,strong):
        report = lambda msg:self.events.put(('status',msg))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                source = self.source
                target = dest or folder/'preview.png'
                if dest is None:
                    source = folder/'frame.png'
                    self.photo.save(source)
                if self.device:
                    engine = gpu.prepare(report)
                    if self.mode:
                        report('Checking model filesâ€¦')
                        gpu.run([engine/'download_models.py'],report)
                        (gpu.ROOT/'models-ready').write_text('1')
                        cmd = [engine/'invisible.py','-i',source,'-o',target]
                        if strong:
                            cmd.append('--upstream')
                    else:
                        self.mask.save(folder/'mask.png')
                        cmd = [engine/'main.py','video' if dest and self.video else 'image',
                               '-i',source,'-o',target,'--mask',folder/'mask.png','--device','cuda']
                    gpu.run(cmd,report)
                elif dest is None:
                    data = np.array(self.photo)
                    out = Repair(validate_area(np.asarray(self.mask)>0),'cpu')(data)
                    Image.fromarray(out).save(target)
                else:
                    self.mask.save(folder/'mask.png')
                    processor = SmartWatermarkRemover(device='cpu',mask=folder/'mask.png')
                    repair = processor.remove_from_video if self.video else processor.remove_from_image
                    repair(source,target)
                if dest is None:
                    with Image.open(target) as result:
                        self.events.put(('preview',result.convert('RGB')))
                else:
                    self.events.put(('saved',dest))
        except Exception as exc:
            self.events.put(('error',str(exc)))

    def pump(self):
        while not self.events.empty():
            kind,value = self.events.get()
            if kind=='status':
                if 'Downloading' in value and 'torch-' in value and 'whl (' in value:
                    value = 'Downloading PyTorch for NVIDIA (2.9 GB). This may take several minutes.'
                elif 'Installing collected packages' in value:
                    value = 'Installing downloaded packages. Please keep this window open.'
                self.status.config(text=value[:78])
                continue
            self.busy = False
            self.progress.stop()
            self.progress.pack_forget()
            if kind=='error':
                self.status.config(text='Processing stopped')
                messagebox.showerror('Processing stopped',value[:1400])
            elif kind=='preview':
                self.preview = value
                self.status.config(text='Preview only  â€¢  Hold Space to see the original')
            else:
                self.output = value
                self.status.config(text=('Saved â€¢ SynthID status unknown    ' if self.mode else 'Saved    ')+value.name[:54])
                self.reveal.pack(side='right',padx=12)
            self.sync()
            self.render()
        self.after(90,self.pump)

    def reveal_folder(self):
        if self.output:
            os.startfile(str(self.output.parent))


def smoke(use_gpu=False):
    """Exercise the GUI and both offline exports without a display interaction."""
    from types import SimpleNamespace
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        window = Studio()
        window.attributes('-alpha',0.0)
        window.geometry('1000x660')
        window.update()
        data = np.full((240,400,3),60,np.uint8)
        data[106:114,196:204] = 255
        src = root/'photo.png'
        cv2.imencode('.png',data)[1].tofile(src)
        window.load(src)
        window.update()
        if window.devices[1].winfo_height() < 24:
            raise RuntimeError('Processor buttons clipped')
        window.switch(1)
        window.update()
        window.switch(0)
        if window.device:
            raise RuntimeError("Mode switch changed CPU selection")
        if use_gpu:
            if not (gpu.ROOT/'ready').exists():
                raise RuntimeError('Install the optional NVIDIA engine first.')
            window.set_device(1)
        def finished():
            while True:
                kind, value = window.events.get_nowait()
                if kind!='status':
                    return kind,value
        window.canvas.configure(width=400,height=240)
        window.ratio,window.origin = 1,(0,0)
        event = SimpleNamespace(x=200,y=110,num=1)
        window.start(event)
        window.end(event)
        if not window.mask.getbbox():
            raise ValueError('Brush failed')
        window.undo()
        if window.mask.getbbox():
            raise ValueError('Undo failed')
        mask = Image.new('L',(400,240))
        mask.paste(255,(196,106,204,114))
        window.mask = mask
        window.worker(None,False)
        kind,preview = finished()
        if kind!='preview' or preview.getpixel((200,110))[0]>80:
            raise ValueError(str(preview))
        window.worker(root/'out.png',False)
        kind,path = finished()
        if kind!='saved' or read_image(path)[110,200,0]>80:
            raise RuntimeError(str(path))
        if getattr(sys,'frozen',False):
            ffmpeg = gpu.BASE/'ffmpeg.exe'
        else:
            from imageio_ffmpeg import get_ffmpeg_exe
            ffmpeg = get_ffmpeg_exe()
        clip = root/'sample.mp4'
        subprocess.run([ffmpeg,'-loglevel','error','-loop','1','-i',src,'-f','lavfi',
                        '-i','sine=frequency=440','-t','0.4','-pix_fmt','yuv420p',clip],
                       check=True,creationflags=gpu.FLAGS)
        window.load(clip)
        window.mask = mask
        window.worker(root/'out.mp4',False)
        kind,path = finished()
        if kind!='saved':
            raise RuntimeError(str(path))
        cap = cv2.VideoCapture(str(path))
        ok,pixels = cap.read()
        cap.release()
        if not ok or pixels[110,200,0]>90:
            raise ValueError('Video repair failed')
        audio = subprocess.check_output([ffmpeg,'-loglevel','error','-i',path,'-map','0:a:0',
                                         '-f','s16le','pipe:1'],creationflags=gpu.FLAGS)
        if len(audio)<1000:
            raise ValueError('Missing audio')
        window.destroy()


if __name__=='__main__':
    if sys.argv[1:] in (['--self-test'], ['--test-installed-gpu']):
        try:
            smoke(sys.argv[1]=='--test-installed-gpu')
        except Exception:
            import traceback
            log = Path(tempfile.gettempdir())/'LocalWatermarkRepair-test.log'
            log.write_text(traceback.format_exc(),encoding='utf8')
            sys.exit(1)
    else:
        app = Studio()
        if len(sys.argv)==2 and Path(sys.argv[1]).is_file():
            try:
                app.load(Path(sys.argv[1]).resolve())
            except Exception as exc:
                messagebox.showerror('Cannot open file',str(exc))
        app.mainloop()

