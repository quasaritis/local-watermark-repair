from pathlib import Path
import hashlib, requests, concurrent.futures, time
ROOT = Path(__file__).resolve().parent / 'weights'
repos = [
('sd15','stable-diffusion-v1-5/stable-diffusion-v1-5','451f4fe16113bff5a5d2269ed5ad43b0592e9a14',
'model_index.json scheduler/scheduler_config.json text_encoder/config.json text_encoder/model.fp16.safetensors tokenizer/merges.txt tokenizer/special_tokens_map.json tokenizer/tokenizer_config.json tokenizer/vocab.json unet/config.json unet/diffusion_pytorch_model.fp16.safetensors vae/config.json vae/diffusion_pytorch_model.fp16.safetensors'),
('canny','lllyasviel/control_v11p_sd15_canny','115a470d547982438f70198e353a921996e2e819','config.json diffusion_pytorch_model.fp16.safetensors')]
def fetch(job):
    folder,repo,revision,file=job
    path=ROOT/folder/file
    if path.exists(): return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial')
    for attempt in range(4):
        try:
            url=f'https://huggingface.co/{repo}/resolve/{revision}/{file}'
            with requests.get(url,stream=True,timeout=90) as r:
                r.raise_for_status()
                digest=hashlib.sha256()
                with temp.open('wb') as out:
                    for chunk in r.iter_content(1024*1024):
                        out.write(chunk)
                        digest.update(chunk)
                if file.endswith('.safetensors'):
                    expected=r.history[0].headers.get('x-linked-etag','').strip('"') if r.history else ''
                    if digest.hexdigest()!=expected: raise ValueError(f'Hash mismatch {file} {expected}')
                temp.replace(path)
                print(folder,file,path.stat().st_size,flush=True)
                return
        except Exception as e:
            print(file,type(e).__name__,str(e)[:80],flush=True)
            if attempt==3: raise
            time.sleep(3)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,[(d,r,v,f) for d,r,v,files in repos for f in files.split()]))

