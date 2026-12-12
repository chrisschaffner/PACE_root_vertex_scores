#!/usr/bin/env python3
"""Collect one DAgger round for the multi-task tree-depth GCN.

Oracle interface: vertex_quality SOLVER < graph.gr
stdout: CSV with columns vertex,quality

Only root.gr from training groups is rolled out. Novel encountered states
are written separately; --augmented-dataset optionally creates a copy of the
original dataset with those states added to their original group folders.
"""
import argparse, csv, hashlib, json, math, random, shutil, subprocess, sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES = ["degree", "normalized_degree", "log_degree"]

class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__(); self.linear = nn.Linear(in_features, out_features, bias=False); self.bias = nn.Parameter(torch.zeros(out_features))
    def forward(self, x, edge_index):
        n=x.size(0); loops=torch.arange(n,device=x.device,dtype=torch.long); edge_index=torch.cat([edge_index,torch.stack([loops,loops])],dim=1)
        src,dst=edge_index; deg=torch.bincount(dst,minlength=n).to(dtype=x.dtype); inv=deg.clamp(min=1).pow(-0.5); norm=inv[src]*inv[dst]
        z=self.linear(x); out=torch.zeros_like(z); out.index_add_(0,dst,z[src]*norm.unsqueeze(1)); return out+self.bias

class RootQualityGCN(nn.Module):
    def __init__(self,input_dim=3,hidden_dim=64,dropout=0.2):
        super().__init__(); self.conv1=GraphConvolution(input_dim,hidden_dim); self.conv2=GraphConvolution(hidden_dim,hidden_dim); self.conv3=GraphConvolution(hidden_dim,hidden_dim); self.dropout=dropout
        self.quality_head=nn.Sequential(nn.Linear(hidden_dim,hidden_dim//2),nn.ReLU(),nn.Linear(hidden_dim//2,1))
        self.depth_head=nn.Sequential(nn.Linear(2*hidden_dim+1,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,hidden_dim//2),nn.ReLU(),nn.Linear(hidden_dim//2,1))
    def forward(self,x,edge_index):
        x=F.relu(self.conv1(x,edge_index)); x=F.dropout(x,p=self.dropout,training=self.training); x=F.relu(self.conv2(x,edge_index)); x=F.dropout(x,p=self.dropout,training=self.training); x=F.relu(self.conv3(x,edge_index))
        q=self.quality_head(x).squeeze(-1); mean=x.mean(0); maximum=x.max(0).values; size=torch.log1p(torch.tensor(float(x.size(0)),dtype=x.dtype,device=x.device)).view(1)
        d=self.depth_head(torch.cat([mean,maximum,size])).squeeze(-1); return q,d

def load_graph(path):
    n=None; es=set()
    with open(path) as f:
        for raw in f:
            s=raw.strip()
            if not s or s.startswith(('c','#','%')): continue
            p=s.split()
            if p[0]=='p': n=int(p[-2]); continue
            if p[0] in ('e','a'): p=p[1:]
            if len(p)<2: continue
            u,v=int(p[0])-1,int(p[1])-1
            if n is None or not(0<=u<n and 0<=v<n): raise ValueError(f'Bad edge in {path}: {raw}')
            if u!=v: es.add((min(u,v),max(u,v)))
    if n is None or n<1: raise ValueError(f'Invalid graph: {path}')
    return n,sorted(es)

def graph_text(n,edges): return '\n'.join([f'p tdp {n} {len(edges)}']+[f'{u+1} {v+1}' for u,v in edges])+'\n'
def graph_key(n,edges): return hashlib.sha256((str(n)+'|'+ ';'.join(f'{u},{v}' for u,v in sorted(edges))).encode()).hexdigest()
def components(vertices,edges):
    adj={v:[] for v in vertices}
    for u,v in edges: adj[u].append(v); adj[v].append(u)
    unseen=set(vertices); out=[]
    for s in vertices:
        if s not in unseen: continue
        unseen.remove(s); stack=[s]; c=[]
        while stack:
            u=stack.pop(); c.append(u)
            for v in adj[u]:
                if v in unseen: unseen.remove(v); stack.append(v)
        out.append(sorted(c))
    return out

def local_edges(comp,edges):
    ix={v:i for i,v in enumerate(comp)}; ss=set(comp); out=[]
    for u,v in edges:
        if u in ss and v in ss: out.append((min(ix[u],ix[v]),max(ix[u],ix[v])))
    return len(comp),sorted(set(out))

def make_inputs(n,edges,device):
    deg=[0]*n
    for u,v in edges: deg[u]+=1; deg[v]+=1
    md=max(max(deg,default=0),1)
    x=torch.tensor([[float(d),d/md,math.log1p(d)] for d in deg],dtype=torch.float32,device=device)
    pairs=[p for u,v in edges for p in ((u,v),(v,u))]
    ei=torch.tensor(pairs,dtype=torch.long,device=device).t().contiguous() if pairs else torch.empty((2,0),dtype=torch.long,device=device)
    return x,ei

def read_scores(text,n):
    rows=list(csv.DictReader(text.splitlines()))
    if not rows or not {'vertex','quality'}.issubset(rows[0]): raise RuntimeError('Oracle must print CSV header vertex,quality')
    d={int(r['vertex']):int(float(r['quality'])) for r in rows}
    if set(d)!=set(range(1,n+1)): raise RuntimeError(f'Oracle labels incomplete: {len(d)}/{n}')
    return [d[i] for i in range(1,n+1)]

def oracle(n,edges,helper,solver):
    p=subprocess.run([str(helper),str(solver)],input=graph_text(n,edges),text=True,capture_output=True)
    if p.returncode: raise RuntimeError(f'Oracle failed ({p.returncode}):\n{p.stderr[-4000:]}')
    return read_scores(p.stdout,n)

def load_cache(dataset):
    cache={}
    for folder in (p for p in dataset.iterdir() if p.is_dir()):
        for gp in folder.glob('*.gr'):
            cp=gp.with_suffix('.csv')
            if not cp.exists(): continue
            try:
                n,e=load_graph(gp)
                with open(cp,newline='') as f: rows=list(csv.DictReader(f))
                d={int(r['vertex']):int(float(r['quality'])) for r in rows}
                if set(d)==set(range(1,n+1)): cache[graph_key(n,e)]=[d[i] for i in range(1,n+1)]
            except Exception as ex: print(f'[warning] skip cache {gp}: {ex}',file=sys.stderr)
    return cache

def write_state(folder,stem,n,edges,qs):
    folder.mkdir(parents=True,exist_ok=True); (folder/f'{stem}.gr').write_text(graph_text(n,edges))
    with open(folder/f'{stem}.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['vertex','quality']); w.writerows((i+1,q) for i,q in enumerate(qs))

def _tuple_tree(value):
    if isinstance(value, list):
        return tuple(_tuple_tree(v) for v in value)
    return value


def _atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(description='Collect one resumable DAgger round using Bute-Plus-Plus labels')
    ap.add_argument('--dataset',default='dataset'); ap.add_argument('--split-file',default='checkpoints_ranking/split.json')
    ap.add_argument('--checkpoint',default='checkpoints_forest_set/best_model.pt'); ap.add_argument('--vertex-quality',required=True); ap.add_argument('--solver',required=True)
    ap.add_argument('--output-dir',default='dagger_round_1'); ap.add_argument('--augmented-dataset',default=None)
    ap.add_argument('--beta',type=float,default=0.5); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    ap.add_argument('--max-instances',type=int,default=0)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--resume',action='store_true',help='Resume from output-dir/checkpoint.json')
    mode.add_argument('--overwrite',action='store_true',help='Delete an existing output directory and start over')
    a=ap.parse_args()

    dataset=Path(a.dataset).resolve(); split=Path(a.split_file).resolve(); ckptp=Path(a.checkpoint).resolve()
    helper=Path(a.vertex_quality).resolve(); solver=Path(a.solver).resolve(); out=Path(a.output_dir).resolve()
    if not dataset.is_dir(): ap.error(f'Dataset not found: {dataset}')
    for p in (split,ckptp,helper,solver):
        if not p.exists(): ap.error(f'Path not found: {p}')
    if not 0<=a.beta<=1: ap.error('--beta must be in [0,1]')

    state_path=out/'checkpoint.json'
    if a.resume:
        if not state_path.exists(): ap.error(f'Cannot resume: {state_path} does not exist')
        state=json.loads(state_path.read_text())
    else:
        if out.exists() and any(out.iterdir()):
            if not a.overwrite:
                ap.error(f'{out} is nonempty; use --resume to continue or --overwrite to start over')
            shutil.rmtree(out)
        out.mkdir(parents=True,exist_ok=True)
        state=None

    splits=json.loads(split.read_text())
    groups=list(splits['train'])
    if set(groups)&(set(splits['validation'])|set(splits['test'])):
        raise RuntimeError('Split groups overlap')
    if a.max_instances: groups=groups[:a.max_instances]

    config={'beta':a.beta,'seed':a.seed,'dataset':str(dataset),'split_file':str(split),
            'checkpoint':str(ckptp),'max_instances':a.max_instances}
    if state is not None:
        for k,v in config.items():
            if state.get('config',{}).get(k)!=v:
                ap.error(f'Resume configuration mismatch for {k}: saved {state.get("config",{}).get(k)!r}, requested {v!r}')
        if state.get('training_groups')!=groups:
            ap.error('Training group list differs from the saved run')
    else:
        state={'config':config,'training_groups':groups,'completed_groups':[],
               'new_unique_states':0,'oracle_calls':0,'action_counts':{'expert':0,'learner':0},
               'next_state_id':1,'records':[],'python_random_state':None}
        _atomic_json(state_path,state)

    if a.device=='auto':
        device=torch.device('cuda' if torch.cuda.is_available() else
                            ('mps' if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available() else 'cpu'))
    else:
        device=torch.device(a.device)

    ck=torch.load(ckptp,map_location=device,weights_only=True)
    if ck.get('architecture')!='multitask_tree_depth_v1':
        raise RuntimeError(f"Expected multitask_tree_depth_v1 checkpoint; found {ck.get('architecture')!r}")
    model=RootQualityGCN(ck['input_dim'],ck['hidden_dim'],ck['dropout']).to(device)
    model.load_state_dict(ck['model_state_dict'],strict=True)
    model.eval()

    print(f'Device: {device}\nIndexing original graph states...')
    cache=load_cache(dataset)
    original_keys=set(cache)
    print(f'Original cached states: {len(cache)}')

    new_root=out/'new_states'
    new_root.mkdir(parents=True,exist_ok=True)
    saved_new_keys=set()
    for gp in new_root.rglob('*.gr'):
        cp=gp.with_suffix('.csv')
        if not cp.exists(): continue
        try:
            n,e=load_graph(gp)
            with open(cp,newline='') as f: rows=list(csv.DictReader(f))
            d={int(r['vertex']):int(float(r['quality'])) for r in rows}
            if set(d)==set(range(1,n+1)):
                key=graph_key(n,e)
                cache[key]=[d[i] for i in range(1,n+1)]
                if key not in original_keys: saved_new_keys.add(key)
        except Exception as ex:
            print(f'[warning] skip saved state {gp}: {ex}',file=sys.stderr)

    if state['python_random_state'] is None:
        random.seed(a.seed)
        torch.manual_seed(a.seed)
    else:
        random.setstate(_tuple_tree(state['python_random_state']))

    completed=set(state['completed_groups'])
    count=len(saved_new_keys)
    calls=int(state['oracle_calls'])
    actions=dict(state['action_counts'])
    next_id=int(state['next_state_id'])
    # Avoid reusing an ID if the process died after writing a state but before
    # updating checkpoint.json.
    for saved_file in new_root.rglob('dagger_*.gr'):
        try:
            next_id=max(next_id, int(saved_file.stem.split('_')[-1])+1)
        except ValueError:
            pass
    records=list(state.get('records',[]))
    record_keys={(r['original_graph'],r['hash']) for r in records}
    meta_path=out/'dagger_states.jsonl'

    def save_checkpoint():
        state.update({'completed_groups':[g for g in groups if g in completed],
                      'new_unique_states':count,'oracle_calls':calls,
                      'action_counts':actions,'next_state_id':next_id,
                      'records':records,'python_random_state':random.getstate()})
        _atomic_json(state_path,state)
        tmp=meta_path.with_suffix('.jsonl.tmp')
        with open(tmp,'w') as f:
            for recd in records: f.write(json.dumps(recd)+'\n')
        tmp.replace(meta_path)

    def rec(group,n,edges,lineage):
        nonlocal count,calls,next_id
        key=graph_key(n,edges)
        if key in cache:
            qs=cache[key]
        else:
            qs=oracle(n,edges,helper,solver)
            cache[key]=qs
            calls+=1

        if key not in original_keys:
            if key not in saved_new_keys:
                stem=f'dagger_{next_id:07d}'
                next_id+=1
                write_state(new_root/group,stem,n,edges,qs)
                saved_new_keys.add(key)
                count+=1
            pair=(group,key)
            if pair not in record_keys:
                records.append({'original_graph':group,'n':n,'m':len(edges),
                                'hash':key,'beta':a.beta,'lineage':lineage})
                record_keys.add(pair)

        best=min(qs)
        opt=[i for i,q in enumerate(qs) if q==best]
        x,ei=make_inputs(n,edges,device)
        with torch.no_grad():
            pred,_=model(x,ei)
            learner=int(torch.argmin(pred).item())
        if random.random()<a.beta:
            root=random.choice(opt)
            actions['expert']+=1
        else:
            root=learner
            actions['learner']+=1
        remv=[v for v in range(n) if v!=root]
        reme=[(u,v) for u,v in edges if u!=root and v!=root]
        for comp in components(remv,reme):
            cn,ce=local_edges(comp,reme)
            rec(group,cn,ce,lineage+[root+1])

    print(f"Completed groups: {len(completed)}/{len(groups)}; saved novel states: {len(saved_new_keys)}; oracle calls: {calls}")
    try:
        for idx,group in enumerate(groups,1):
            if group in completed: continue
            rp=dataset/group/'root.gr'
            if not rp.exists(): raise FileNotFoundError(f'Missing initial graph {rp}')
            n,e=load_graph(rp)
            print(f'[{idx}/{len(groups)}] {group}: n={n}, m={len(e)}')
            for comp in components(list(range(n)),e):
                cn,ce=local_edges(comp,e)
                rec(group,cn,ce,[])
            completed.add(group)
            save_checkpoint()
            print(f'  checkpoint saved; completed {len(completed)}/{len(groups)}; new states={count}; oracle calls={calls}')
    finally:
        save_checkpoint()

    summary={'beta':a.beta,'seed':a.seed,'processed_training_instances':len(completed),
             'new_unique_states':count,'oracle_calls_this_round':calls,
             'action_counts':actions,'training_groups':groups,
             'completed_groups':[g for g in groups if g in completed],
             'validation_or_test_rollouts':False,'checkpoint':str(ckptp)}
    _atomic_json(out/'summary.json',summary)
    print('\n'+json.dumps(summary,indent=2))

    if a.augmented_dataset:
        aug=Path(a.augmented_dataset).resolve()
        if aug.exists(): raise FileExistsError(f'Augmented dataset already exists: {aug}')
        shutil.copytree(dataset,aug)
        for gd in new_root.iterdir():
            if gd.is_dir():
                dest=aug/gd.name
                dest.mkdir(parents=True,exist_ok=True)
                for f in gd.iterdir(): shutil.copy2(f,dest/f.name)
        print(f'Created augmented dataset copy: {aug}\nOriginal dataset unchanged.')

if __name__=='__main__': main()
