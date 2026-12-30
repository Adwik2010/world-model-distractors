"""Static ONNX image-encoder check. Optional DirectML dependency on Windows only."""
import argparse,time,torch,numpy as np,json,os
from pathlib import Path
from frozen import WM,images
def make(model,x,path):
    model.manual=True
    torch.onnx.export(model,(x,),str(path),opset_version=17,dynamo=False,
        input_names=['pixels'],output_names=['embedding'],do_constant_folding=True)
    model.manual=False
def run(root,case,name,out,bs,all_images):
    import onnxruntime as ort
    torch.set_num_threads(4)
    with np.load(case) as f:
        rgb=f['context'].reshape(-1,224,224,3)
        if all_images:rgb=np.concatenate([rgb,f['target'].reshape(-1,224,224,3)])
    if not all_images:rgb=rgb[:bs*3]
    model=WM(root,name)
    x=images(rgb[:bs])
    path=out/(name+str(bs)+'.onnx')
    if not path.exists():make(model,x,path)
    opt=ort.SessionOptions()
    opt.enable_mem_pattern=False
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opt.enable_profiling=True
    opt.profile_file_prefix=str(out/('profile_'+name))
    opt.intra_op_num_threads=2
    opt.log_severity_level=3
    s=ort.InferenceSession(str(path),sess_options=opt,providers=[('DmlExecutionProvider',{'device_id':'0'}),'CPUExecutionProvider'])
    print(s.get_providers(),flush=True)
    if 'DmlExecutionProvider' not in s.get_providers():raise RuntimeError('GPU not initialized')
    t=time.perf_counter()
    gpu=[]
    for i in range(0,len(rgb),bs):
        x=images(rgb[i:i+bs])
        y=s.run(None,{'pixels':x.numpy()})[0]
        gpu.append(y)
    dt=time.perf_counter()-t
    print('GPU',len(rgb),dt,flush=True)
    g=np.concatenate(gpu)
    with torch.no_grad():c=np.concatenate([model(images(rgb[i:i+bs])).numpy() for i in range(0,min(len(rgb),bs*3),bs)])
    from collections import Counter
    providers=Counter(a['args'].get('provider') for a in json.loads(Path(s.end_profiling()).read_text()) if a.get('args',{}).get('provider'))
    print(providers,flush=True)
    assert providers.get('DmlExecutionProvider',0)
    v=g[:len(c)]
    stats=dict(model=name,batch=bs,total=len(g),compared=len(v),providers=dict(providers),seconds=dt,
      max_abs=float(np.max(np.abs(c-v))),rmse=float(np.sqrt(np.mean((v-c)**2))),
      min_cos=float(np.min((v*c).sum(1)/(np.linalg.norm(c,axis=1)*np.linalg.norm(v,axis=1)))))
    assert np.isfinite(g).all()
    print(stats)
    np.save(out/(name+'-gpu.npy'),g)
    (out/(name+'-gpu.json')).write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path);p.add_argument('cases',type=Path)
    p.add_argument('name');p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--all',action='store_true')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    run(args.weights,args.cases,args.name,args.out,args.batch,args.all)
