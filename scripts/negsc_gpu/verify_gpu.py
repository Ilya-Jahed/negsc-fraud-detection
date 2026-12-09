"""Installation verification only: no dataset training or optimizer steps."""
import argparse,hashlib,importlib,importlib.metadata as md,json,os,platform,sys
from pathlib import Path
import torch,dgl
import dgl.function as fn

ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True);ap.add_argument('--out',required=True)
a=ap.parse_args();repo=Path(a.repo);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo))
packages=['torch','dgl','torchdata','numpy','pandas','scikit-learn','category_encoders','scipy','networkx','statsmodels','matplotlib','seaborn','PyYAML','pydantic','psutil','tqdm','requests','pytest','jupyterlab','ipykernel']
versions={p:md.version(p) for p in packages}
assert sys.version_info[:2]==(3,10)
assert versions['torch']=='2.3.0+cu121' and versions['dgl']=='2.2.0+cu121'
assert versions['numpy']=='1.26.4' and versions['torchdata']=='0.8.0'
for name in ['numpy','pandas','sklearn','category_encoders','scipy','networkx','statsmodels','matplotlib','seaborn','yaml','pydantic','psutil','tqdm','requests','pytest','jupyterlab','ipykernel','torchdata.datapipes','dgl.graphbolt']:
    importlib.import_module(name)
for name in ['data','negat','negsc','predict','sparse_adj','experiments.endpoint_pilot.core','experiments.endpoint_pilot.stage1','experiments.endpoint_pilot.pilot']:
    importlib.import_module(name)
assert torch.cuda.is_available(),'CUDA unavailable'
dev=torch.device('cuda:0');torch.cuda.set_device(dev)
x=torch.randn(128,128,device=dev,requires_grad=True)
(x@x.T).square().mean().backward()
assert torch.isfinite(x.grad).all()
g=dgl.graph(([0,1,1,2],[1,0,2,1]),num_nodes=3).to(dev)
source_features=torch.ones(3,1,device=dev,requires_grad=True)
g.ndata['x']=source_features
g.update_all(fn.copy_u('x','m'),fn.sum('m','y'))
assert g.ndata['y'].flatten().tolist()==[1,2,1]
g.ndata['y'].square().sum().backward()
assert source_features.grad is not None
assert torch.equal(source_features.grad,torch.full_like(source_features,4.0))
from negat import GAT
from negsc import MLPPredictor
torch.manual_seed(1)
model=GAT(39,39,39,3).to(dev)
edge=torch.randn(4,39,device=dev)
h,_=model(g,torch.ones(3,39,device=dev),edge)
head=MLPPredictor(39,5).to(dev)
scores=head(g,h)
scores.square().mean().backward()
assert scores.shape==(4,5) and all(p.grad is not None for p in model.parameters())
assert all(torch.isfinite(p.grad).all() for p in model.parameters())
torch.cuda.synchronize()
cache=repo/'data_raw/sample_3pct.csv'
cache_info={'present':cache.exists()}
if cache.exists():
    digest=hashlib.sha256()
    with cache.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):digest.update(b)
    cache_info.update(bytes=cache.stat().st_size,sha256=digest.hexdigest())
    assert cache_info['sha256']=='e2157235acae8f34f35c7f81391dd143bf1fddeacb16c3c641eec2b9950ff0a9'
result={'date':'2026-12-09','environment':sys.prefix,'python':sys.version,'platform':platform.platform(),
    'gpu':torch.cuda.get_device_name(dev),'gpu_total_bytes':torch.cuda.get_device_properties(dev).total_memory,
    'cuda_runtime':torch.version.cuda,'versions':versions,'checks':{'all_project_imports':True,'graphbolt_import':True,
        'torch_cuda_forward_backward':True,'dgl_cuda_message_passing':True,'dgl_cuda_update_all_backward':True,'project_GAT_cuda_forward_backward':True},
    'dgl_update_all_audit':{'device':str(g.device),'source_requires_grad':True,'update_all_outputs':[1.,2.,1.],'source_grad':source_features.grad.detach().flatten().cpu().tolist()},
    'dataset_cache':cache_info,'training_runs_started':False,'stage2_started':False,'stage3_started':False}
(out/'environment_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
