"""Fetch only the pinned public model weights, never executable model code."""
from pathlib import Path
import sys,hashlib,requests,json
REG={'push':('quentinll/lewm-pusht','22b330c28c27ead4bfd1888615af1340e3fe9052','weights.pt','48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'),
     'room':('quentinll/lewm-tworooms','77adaae0bc31deab21c93740d1f8bb947cd0bdec','weights.pt','566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd'),
     'latent':('latenthorizon/lewm-pusht-pymunk','06f440d1487ebd5ac3bf3adb6053ce10cf333251','model.safetensors','7b1536298cddedf3726ae9192202fb48c7a94d1a0274300d0903d62efdfe9852')}
def download(name,root):
    repo,sha,fn,h=REG[name]
    path=root/(name+Path(fn).suffix)
    root.mkdir(exist_ok=True,parents=True)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=h:
        url=f'https://huggingface.co/{repo}/resolve/{sha}/{fn}'
        for i in range(3):
            try:
                r=requests.get(url,timeout=70,stream=True)
                r.raise_for_status()
                tmp=path.with_suffix('.partial')
                with tmp.open('wb') as f:
                    for block in r.iter_content(1024*128):f.write(block)
                if hashlib.sha256(tmp.read_bytes()).hexdigest()!=h:raise ValueError('digest mismatch')
                tmp.replace(path)
                break
            except Exception as e:
                print(name,type(e).__name__,flush=True)
                if i==2:raise
    print(name,path.stat().st_size,'verified',flush=True)
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as exe:list(exe.map(lambda n:download(n,Path(sys.argv[1])),sys.argv[2:] or REG))

