"""Isolated graph/sampler/readout variants. Baseline imports are read-only.

The detached edge projector deliberately preserves the existing gradient defect.
Only the ragged parallel-edge handling is replaced by an explicit per-pair mean.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, random, socket, struct, time
import numpy as np
import pandas as pd
import torch
from torch import nn
import dgl
from sklearn.metrics import accuracy_score, classification_report, f1_score
import data as baseline_data
import negsc
import negat

ROOT = Path(__file__).resolve().parents[2]
BASELINE_FILES = ['data.py','negat.py','negsc.py','predict.py','main.py','seed.py','device.py','sparse_adj.py']
HEADS = ['linear_pair','mlp_pair','mlp_pair_flow','mlp_flow_only']

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def baseline_hashes():return {f:sha_file(ROOT/f) for f in BASELINE_FILES}

def write_json(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Forbid silently writing NaN into experimental results.
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def state_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def endpoint_ids(raw, topology, topology_seed=42):
    """Full row order, before split. A separate RNG cannot consume model RNG."""
    source=raw.IPV4_SRC_ADDR.astype(str)+':'+raw.L4_SRC_PORT.astype(str)
    if topology=='native':dest=raw.IPV4_DST_ADDR.astype(str)
    elif topology=='random_dst':
        rng=random.Random(topology_seed)
        dest=pd.Series([socket.inet_ntoa(struct.pack('>I',rng.randint(0xac100001,0xac1f0001))) for _ in range(len(raw))],index=raw.index)
    else:raise ValueError(topology)
    return source.to_numpy(),(dest+':'+raw.L4_DST_PORT.astype(str)).to_numpy()

@dataclass
class FlowGraph:
    graph: object
    nodes: np.ndarray
    row_ids: np.ndarray
    original_eids: np.ndarray
    reverse_eids: np.ndarray

def build_graph(source, destination, x, y, row_ids):
    """One arc per direction, except loops; all original rows stay distinct."""
    source=np.asarray(source);destination=np.asarray(destination)
    nodes,inv=np.unique(np.r_[source,destination],return_inverse=True)
    n=len(source);s=inv[:n];d=inv[n:];nonloop=np.flatnonzero(s!=d)
    u=np.r_[s,d[nonloop]];v=np.r_[d,s[nonloop]]
    g=dgl.graph((u,v),num_nodes=len(nodes))
    # Keep row metadata outside encoder feature columns as well as on graph arcs.
    x=np.asarray(x,dtype=np.float32);y=np.asarray(y,dtype=np.int64);rows=np.asarray(row_ids,dtype=np.int64)
    if x.ndim!=2 or x.shape!=(n,39):raise ValueError('Expected 39 input features per original flow')
    g.edata['h']=torch.from_numpy(np.concatenate([x,x[nonloop]]))
    g.edata['label']=torch.from_numpy(np.r_[y,y[nonloop]])
    g.edata['row_id']=torch.from_numpy(np.r_[rows,rows[nonloop]])
    g.edata['original_direction']=torch.from_numpy(np.r_[np.ones(n,dtype=bool),np.zeros(len(nonloop),dtype=bool)])
    rev=np.arange(n,dtype=np.int64);rev[nonloop]=n+np.arange(len(nonloop))
    return FlowGraph(g,nodes,rows,np.arange(n,dtype=np.int64),rev)

class Sampler:
    def __init__(self, graph, seed=1, k=3):
        if graph.device.type!='cpu':raise ValueError('Build sampler from CPU graph')
        self.k=k;self.rng=np.random.default_rng(seed);self.n=graph.num_nodes()
        self.adj=[set() for _ in range(self.n)]
        a,b=graph.edges()
        for u,v in zip(a.tolist(),b.tolist()):self.adj[u].add(v)
        self.eligible=np.array([u for u,s in enumerate(self.adj) if len(s)>=k and len(s-{u})>=k-1],dtype=np.int64)
        self.neighbors={u:np.array(sorted(self.adj[u]-{u}),dtype=np.int64) for u in self.eligible}

    def from_draws(self, draws):
        out=[]
        for u in draws:
            u=int(u)
            if u in self.neighbors:
                ns=self.rng.choice(self.neighbors[u],size=self.k-1,replace=False).tolist()
                out.append(ns+[u])
        return out

    def sample(self, mode, accepted=64, draws=20000):
        t=time.perf_counter()
        if not len(self.eligible):raise RuntimeError('No eligible centers; do not silently skip optimizer steps')
        if mode=='matched':centers=self.rng.choice(self.eligible,size=accepted,replace=True)
        elif mode=='default':centers=self.rng.integers(0,self.n,size=draws)
        else:raise ValueError(mode)
        out=self.from_draws(centers)
        if len(out)<2:raise RuntimeError(f'Only {len(out)} accepted subgraphs; original contrastive shuffle requires >=2. Abort rather than change budget.')
        return out,dict(accepted=len(out),unique_centers=len({sg[-1] for sg in out}),
            unique_eligible_nodes=len(self.eligible),center_sampling_with_replacement=True,neighbors_with_replacement=False,
            candidate_draws=len(centers),draw_space='eligible_centers' if mode=='matched' else 'all_nodes',sampling_seconds=time.perf_counter()-t)

class DetachedPairMeanModel(negsc.Model):
    """Keep fresh projector + detach; only make multiplicity handling explicit."""
    def _edge_features(self, enc_graph, gen_graph, subgraphs, enc_node_emb, gen_node_emb):
        projection=negsc.MLPPredictor(enc_graph.edata['h'].shape[1],39).to(enc_node_emb.device)
        a=projection(enc_graph,enc_node_emb);b=projection(gen_graph,gen_node_emb)
        aa=[];bb=[]
        for sg in subgraphs:
            for neighbor in sg[:-1]:
                ids=enc_graph.edge_ids(sg[-1],neighbor,return_uv=True)[2]
                # Detach AND CPU reconstruction behavior intentionally retained.
                aa.append(a[ids].detach().cpu().mean(0))
                bb.append(b[ids].detach().cpu().mean(0))
        return torch.stack(aa).reshape(len(subgraphs),-1,39),torch.stack(bb).reshape(len(subgraphs),-1,39)

def new_model(seed, device):
    seed_all(seed)
    negsc.DEVICE=torch.device(device)
    return DetachedPairMeanModel(negat.GAT(39,39,39,3),negat.GAT(39,39,39,3)).to(device)

def prepare_data(csv, topology_seed=42):
    """Use the actual baseline TargetEncoder/scaler, fit on train labels only."""
    raw=baseline_data.load_cache(str(csv))
    ids={t:endpoint_ids(raw,t,topology_seed) for t in ['native','random_dst']}
    working=raw.drop(columns=['L4_SRC_PORT','L4_DST_PORT']).copy()
    working['IPV4_SRC_ADDR'],working['IPV4_DST_ADDR']=ids['native']
    working,le=baseline_data.encode_labels(working)
    train,test,yt,yv=baseline_data.split_data(working,test_size=.3,random_state=123)
    te=baseline_data.fit_target_encoder(train,yt)
    train=baseline_data.transform_with_encoder(train,te)
    train,scaler,cols=baseline_data.fit_scale_and_build_feature_vector(train)
    test=baseline_data.transform_with_encoder(test,te)
    test=baseline_data.scale_and_build_feature_vector(test,scaler,cols)
    result=dict(x_train=np.asarray(train['h'].tolist(),dtype=np.float32),x_test=np.asarray(test['h'].tolist(),dtype=np.float32),
        y_train=yt.to_numpy(dtype=np.int64),y_test=yv.to_numpy(dtype=np.int64),
        train_ids=train.index.to_numpy(dtype=np.int64),test_ids=test.index.to_numpy(dtype=np.int64),
        ids=ids,classes=le.classes_.tolist(),feature_columns=cols,target_encoder=te,scaler=scaler,label_encoder=le,
        preprocess_policy='Baseline TargetEncoder(y_train) and StandardScaler unchanged; row_id is external metadata')
    if len(cols)!=39:raise AssertionError(cols)
    if len(np.intersect1d(result['train_ids'],result['test_ids'])):raise AssertionError('Split overlap')
    return result

def graph_for(prepared, topology, split='train', selection=None):
    rows=prepared[f'{split}_ids'];x=prepared[f'x_{split}'];y=prepared[f'y_{split}']
    if selection is not None:rows=rows[selection];x=x[selection];y=y[selection]
    source,dest=prepared['ids'][topology]
    return build_graph(source[rows],dest[rows],x,y,rows)

def pair_groups(source,dest,y):
    """Unordered endpoint groups match the baseline symmetrized graph."""
    nodes,inv=np.unique(np.r_[source,dest],return_inverse=True);n=len(source)
    a=inv[:n].astype(np.uint64);b=inv[n:].astype(np.uint64)
    key=np.minimum(a,b)*np.uint64(len(nodes))+np.maximum(a,b)
    pairs,group,count=np.unique(key,return_inverse=True,return_counts=True)
    k=int(np.max(y))+1
    classes=np.unique(group.astype(np.uint64)*np.uint64(k)+np.asarray(y,dtype=np.uint64))
    ng=np.bincount((classes//np.uint64(k)).astype(np.int64),minlength=len(pairs))
    ordered=np.unique(a*np.uint64(len(nodes))+b,return_inverse=True)[1]
    return dict(group=group,ordered_group=ordered,single=count[group]==1,repeated=count[group]>1,conflict=ng[group]>1)

def classification(y,logits,classes):
    if not len(y):return dict(support=0,accuracy=None,macro_f1=None,weighted_f1=None,benign_fpr=None,per_class={})
    pred=np.asarray(logits).argmax(1);y=np.asarray(y)
    report=classification_report(y,pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
    benign=classes.index('Benign') if 'Benign' in classes else None
    normal=(y==benign) if benign is not None else np.zeros(len(y),dtype=bool)
    return dict(support=len(y),accuracy=float(accuracy_score(y,pred)),
        macro_f1=float(f1_score(y,pred,labels=list(range(len(classes))),average='macro',zero_division=0)),
        weighted_f1=float(f1_score(y,pred,labels=list(range(len(classes))),average='weighted',zero_division=0)),
        benign_fpr=float((pred[normal]!=benign).mean()) if normal.any() else None,
        per_class={name:report[name] for name in classes})

def evaluate(y,forward,reverse,classes,groups):
    out={'overall':classification(y,forward,classes)}
    for key in ['single','repeated','conflict']:
        mask=groups[key];out[key]=classification(np.asarray(y)[mask],forward[mask],classes)
    delta=np.abs(forward-reverse)
    out['reverse_direction_logit_delta']=dict(mean=float(delta.mean()),max=float(delta.max()),
        prediction_disagreement=float((forward.argmax(1)!=reverse.argmax(1)).mean()))
    _,first,back=np.unique(groups['ordered_group'],return_index=True,return_inverse=True)
    within=np.abs(forward-forward[first][back])
    out['within_ordered_pair_logit_delta']=dict(mean=float(within.mean()),max=float(within.max()))
    return out

class Readout(nn.Module):
    def __init__(self,kind,nclasses,hidden=128):
        super().__init__();self.kind=kind
        self.net=nn.Linear(78,nclasses) if kind=='linear_pair' else nn.Sequential(nn.Linear(117,hidden),nn.ReLU(),nn.Linear(hidden,nclasses))
    def forward(self,pair,x):
        if self.kind=='linear_pair':return self.net(pair)
        if self.kind=='mlp_pair':features=torch.cat([pair,torch.zeros_like(x)],1)
        elif self.kind=='mlp_pair_flow':features=torch.cat([pair,x],1)
        elif self.kind=='mlp_flow_only':features=torch.cat([torch.zeros_like(pair),x],1)
        else:raise ValueError(self.kind)
        return self.net(features)

def summarize_budget(rows):
    values=[r['accepted'] for r in rows]
    return dict(optimizer_steps=len(rows),accepted_subgraphs_per_step_mean=float(np.mean(values)) if values else 0.,
        accepted_subgraphs_per_step_min=min(values) if values else 0,
        accepted_subgraphs_per_step_max=max(values) if values else 0,total_accepted_subgraphs=sum(values),
        per_step_accepted=values,unique_centers_per_step=[r['unique_centers'] for r in rows],
        sampling_seconds=sum(r['sampling_seconds'] for r in rows))


SOURCE_FINGERPRINT_FORMAT = 'sha256-crlf-to-lf-v1'

def source_sha_file(path):
    """Normalize CRLF only for source text. Data/model SHA-256 stays byte-exact."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def baseline_source_hashes():
    return {f:source_sha_file(ROOT/f) for f in BASELINE_FILES}

class CoverageAudit:
    """Coverage is per chunk; neighbor order does not create a new ego-subgraph."""
    def __init__(self,sampler):
        from math import comb
        self.eligible=sorted(int(u) for u in sampler.eligible)
        self.neighbor_counts={str(u):len(sampler.neighbors[u]) for u in self.eligible}
        self.possible=sum(comb(n,sampler.k-1) for n in self.neighbor_counts.values())
        self.centers=Counter();self.signatures=Counter();self.accepted=0;self.steps=0

    def update(self,subgraphs):
        self.steps+=1;self.accepted+=len(subgraphs)
        for sg in subgraphs:
            center=int(sg[-1]);neighbors=tuple(sorted(int(x) for x in sg[:-1]))
            assert center in self.eligible and len(set(neighbors))==len(neighbors)
            self.centers[center]+=1;self.signatures[(center,*neighbors)]+=1
        return {'cumulative_unique_subgraphs':len(self.signatures),
                'cumulative_unique_eligible_centers':len(self.centers)}

    def summary(self):
        return {'optimizer_steps':self.steps,'accepted_subgraphs':self.accepted,
            'unique_eligible_nodes':len(self.eligible),'eligible_node_ids':self.eligible,
            'eligible_neighbor_counts':self.neighbor_counts,
            'unique_eligible_nodes_sampled':len(self.centers),
            'eligible_center_coverage_fraction':len(self.centers)/len(self.eligible),
            'unique_subgraphs':len(self.signatures),'possible_unique_subgraphs':self.possible,
            'unique_subgraph_coverage_fraction':len(self.signatures)/self.possible,
            'unique_fraction_of_accepted':len(self.signatures)/self.accepted if self.accepted else 0.,
            'duplicate_subgraph_draws':self.accepted-len(self.signatures),
            'subgraph_identity':'(center, sorted selected neighbors), local to this chunk'}
