"""Two-fold MT-VAE training with fixed fold configurations."""
import argparse,copy,signal,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
from common import seed_all,save_json,read_json,atomic_torch,array_hash,file_hash,signature,splits,metrics,rows,rng_state,restore_rng
from .model import build_model
from .dataloader import PreparedWindows,evaluation_loader
from .losses import objective,backward,shared_parameters,schedule

class QuotaSampler:
    def __init__(self,y,ids,seed,positive_count):
        self.ids=np.asarray(ids); self.pos=self.ids[y[self.ids]==1]; self.neg=self.ids[y[self.ids]==0]
        if not len(self.pos) or not len(self.neg): raise ValueError('Training requires both labels')
        self.q=positive_count; self.pg=np.random.default_rng(seed+1); self.ng=np.random.default_rng(seed+2); self.og=np.random.default_rng(seed+4)
        self.order=self.ng.permutation(self.neg); self.cursor=0; self.epochs=0
    def next(self):
        pos=self.pg.choice(self.pos,self.q,replace=True); need=32-self.q; parts=[]
        while need:
            n=min(need,len(self.order)-self.cursor); parts.append(self.order[self.cursor:self.cursor+n]); self.cursor+=n; need-=n
            if self.cursor==len(self.order): self.order=self.ng.permutation(self.neg); self.cursor=0; self.epochs+=1
        return np.r_[pos,np.concatenate(parts)][self.og.permutation(32)]
    def state_dict(self):
        return dict(pg=self.pg.bit_generator.state,ng=self.ng.bit_generator.state,og=self.og.bit_generator.state,order=self.order,cursor=self.cursor,epochs=self.epochs,q=self.q,train_hash=array_hash(self.ids))
    def load_state_dict(self,s):
        if s['q']!=self.q or s['train_hash']!=array_hash(self.ids): raise RuntimeError('Sampler scope changed')
        for name in ['pg','ng','og']: getattr(self,name).bit_generator.state=s[name]
        for name in ['order','cursor','epochs']: setattr(self,name,s[name])

class EMA:
    def __init__(self,m,decay): self.model=copy.deepcopy(m).eval(); self.decay=decay; self.initialized=False; self.updates=0
    @torch.no_grad()
    def update(self,m,u):
        if u<1000: return
        if u==1000: self.model.load_state_dict(m.state_dict()); self.initialized=True
        else:
            if not self.initialized: raise RuntimeError('EMA initialization missing')
            alpha=.001 if self.decay==.999 else 1-self.decay
            for a,b in zip(self.model.parameters(),m.parameters()): a.mul_(self.decay).add_(b,alpha=alpha)
            for a,b in zip(self.model.buffers(),m.buffers()): a.copy_(b)
        self.updates+=1
    def state_dict(self): return dict(model=self.model.state_dict(),decay=self.decay,initialized=self.initialized,updates=self.updates)
    def load_state_dict(self,s):
        if s['decay']!=self.decay: raise RuntimeError('EMA decay changed')
        self.model.load_state_dict(s['model']); self.initialized=s['initialized']; self.updates=s['updates']

class Stop:
    def __init__(self): self.requested=False
    def __call__(self,*_): self.requested=True

def optimizer(m,c):
    ci={id(p) for p in m.classifier.parameters()}; ei={id(p) for p in shared_parameters(m)}|{id(p) for p in m.logvar.parameters()}; ei-=ci
    groups=[dict(params=[p for p in m.parameters() if id(p) not in ei|ci],role='other'),dict(params=[p for p in m.parameters() if id(p) in ei],role='encoder'),dict(params=[p for p in m.parameters() if id(p) in ci],role='classifier')]
    return torch.optim.AdamW(groups,lr=c['lr'],weight_decay=c['weight_decay'])

def group_lrs(c,u):
    lr=schedule(u,c)[0]; w=c['supervised_warmup']; lr*=min(1.,u/w) if w else 1.
    return dict(other=lr,encoder=lr*c['encoder_lr_ratio'],classifier=lr)

def update_step(m,opt,b,c,u):
    m.train(); opt.zero_grad(set_to_none=True); out=m(b['x']); loss,cls,aux,t=objective(out,b,c,u)
    if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
    backward(loss,cls,aux,m,c); opt.step(); return {k:float(v.detach()) for k,v in t.items()}


def spectrum(x):
 x=x-x.mean(1,keepdim=True);w=torch.hann_window(x.shape[1],periodic=True,device=x.device,dtype=x.dtype)
 p=torch.fft.rfft(x*w[None,:,None],dim=1).abs().square()/(64*w.square().sum());p=p*2
 # One-sided DC and Nyquist have no negative-frequency partners.
 factors=torch.ones((p.shape[1],),device=x.device,dtype=x.dtype);factors[0]=.5;factors[-1]=.5
 return p*factors[None,:,None]


def cross_nce(a,b,tau=.2):
 a=F.normalize(a,dim=1,eps=1e-6);b=F.normalize(b,dim=1,eps=1e-6);logits=a@b.T/tau;labels=torch.arange(len(a),device=a.device)
 return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))


def ntxent(a,b,tau=.2):
 n=len(a);z=F.normalize(torch.cat([a,b]),dim=1,eps=1e-6);scores=z@z.T/tau;scores=scores.masked_fill(torch.eye(2*n,device=z.device,dtype=torch.bool),float('-inf'));positive=(torch.arange(2*n,device=z.device)+n)%(2*n)
 return F.cross_entropy(scores,positive)


def tf_pretrain_step(m,opt,x,c,u):
 m.train();opt.zero_grad(set_to_none=True)
 views=[]
 for _ in range(2):
  gain=(1+c.get('aug_gain',.05)*torch.randn((len(x),1,3),device=x.device)).clamp(.8,1.2);views.append(x*gain+c.get('aug_noise',.01)*torch.randn_like(x))
 outputs=[m(v) for v in views];times=[m.tf_aux.time_project(o['H_fusion']) for o in outputs]
 f=torch.log1p(spectrum(x)).detach();freqs=[]
 for _ in range(2):
  fv=f*(torch.rand_like(f)>c.get('freq_dropout',.1))+c.get('freq_noise',.01)*torch.randn_like(f);freqs.append(m.tf_aux.frequency(fv))
 tw=c.get('time_contrast_weight',.5);tau=c.get('contrast_temperature',.2);intra=tw*ntxent(*times,tau=tau)+(1-tw)*ntxent(*freqs,tau=tau);cross=torch.stack([cross_nce(t,ff) for t in times for ff in freqs]).mean()
 rec=torch.stack([(o['reconstruction']-x).square().mean() for o in outputs]).mean();kl=torch.stack([(-.5*(1+o['Logvar']-o['Mu'].square()-o['Logvar'].exp())).mean() for o in outputs]).mean()
 weight=1. if c['tf_pretrain']=='aligned' else 0.;loss=intra+weight*cross+c['rec']*rec+min(1.,u/c['kl_warmup'])*c['beta']*kl
 if not torch.isfinite(loss):raise FloatingPointError('Nonfinite time-frequency warmup loss')
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip'],error_if_nonfinite=True);opt.step()
 return dict(loss=float(loss.detach()),intra=float(intra.detach()),cross=float(cross.detach()),cross_weight=weight,reconstruction=float(rec.detach()),KL=float(kl.detach()),global_grad_norm=float(norm))

def distillation_targets(data,train_ids,fold,folder):
    import xgboost as xgb
    data=Path(data); path=folder/'distillation'; path.mkdir(parents=True,exist_ok=True)
    raw=np.load(data/'distill34.npy',mmap_mode='r',allow_pickle=False); valid=np.load(data/'distill34_valid.npy',mmap_mode='r',allow_pickle=False)
    y=np.load(data/'y.npy',allow_pickle=False)
    if raw.shape!=(len(y),34) or valid.shape!=raw.shape or valid.dtype!=np.bool_: raise ValueError('Invalid prepared distillation descriptors or validity mask')
    key=signature(dict(train_hash=array_hash(train_ids),features=file_hash(data/'distill34.npy'),valid=file_hash(data/'distill34_valid.npy'),labels=file_hash(data/'y.npy'),fold=fold))
    marker=path/'manifest.json'; target=path/'probability.npy'
    if marker.exists():
        s=read_json(marker)
        if s['signature']!=key or s['probability_hash']!=file_hash(target): raise RuntimeError('Distillation cache scope changed')
        return np.load(target,mmap_mode='r')
    x=np.where(valid&np.isfinite(raw),raw,np.nan); prob=np.full(len(y),np.nan,dtype='float32')
    k=min(5,int((y[train_ids]==0).sum()),int((y[train_ids]==1).sum()))
    if k<2: raise ValueError('Insufficient labels for OOF distillation')
    for j,(a,b) in enumerate(StratifiedKFold(k,shuffle=True,random_state=20262117+fold*100).split(train_ids,y[train_ids]),1):
        fit,held=train_ids[a],train_ids[b]
        if np.intersect1d(fit,held).size: raise RuntimeError('OOF producer leakage')
        model=xgb.XGBClassifier(objective='binary:logistic',n_estimators=600,learning_rate=.03,subsample=.8,colsample_bytree=.8,reg_lambda=10.,reg_alpha=0.,gamma=0.,scale_pos_weight=1.,tree_method='hist',max_bin=256,n_jobs=4,max_depth=5,min_child_weight=1,random_state=20263117+fold*100+j)
        model.fit(x[fit],y[fit]); p=model.predict_proba(x[held])[:,1]
        if not np.isfinite(p).all(): raise FloatingPointError('Nonfinite distillation targets')
        prob[held]=p; model.save_model(path/f'producer{j}.ubj'); np.savez_compressed(path/f'producer{j}_rows.npz',fit=fit,held=held)
        print('DISTILLATION',fold,j,'/',k,flush=True)
    excluded=np.ones(len(y),dtype=bool); excluded[train_ids]=False
    if not np.isfinite(prob[train_ids]).all() or not np.isnan(prob[excluded]).all(): raise RuntimeError('OOF scope violation')
    np.save(target,prob); save_json(marker,dict(signature=key,probability_hash=file_hash(target),training_ids_hash=array_hash(train_ids)))
    return prob

def pretrain(m,data,ids,c,fold,seed,folder,token,device,stop,stop_after=None):
    path=folder/'pretrain_last.pt'; seed_all(20000+seed); g=np.random.default_rng(300000+10000*fold+seed)
    opt=torch.optim.AdamW(m.parameters(),lr=c['pretrain_lr'],weight_decay=c['weight_decay']); u=0; total=c['pretrain_steps']
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=False)
        if state['signature']!=token: raise RuntimeError('Pretraining configuration changed')
        m.load_state_dict(state['model']); u=state['update']
        if state['completed']:
            if u!=total: raise RuntimeError('Completed pretraining budget mismatch')
            return
        opt.load_state_dict(state['optimizer']); g.bit_generator.state=state['sampler_rng']; restore_rng(state['rng'])
    def snapshot(completed=False):
        atomic_torch(path,dict(signature=token,update=u,total=total,completed=completed,model=m.state_dict(),optimizer=opt.state_dict(),sampler_rng=g.bit_generator.state,rng=rng_state()))
    while u<total:
        batch_ids=g.choice(ids,32,replace=False); x=data.signals(batch_ids).to(device); tf_pretrain_step(m,opt,x,c,u+1); u+=1
        if u%100==0 or u==total or stop.requested or stop_after is not None and u>=stop_after:
            snapshot(u==total); print('PRETRAIN',fold,seed,u,'/',total,flush=True)
        if stop.requested or stop_after is not None and u>=stop_after: raise InterruptedError('Pretraining checkpoint saved')
    snapshot(True)

def fit(data,c,fold,seed,train_ids,test_ids,folder,device,input_signature,workers=2,stop_after=None,pre_stop_after=None,evaluate_test=True):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    resolved=dict(config=c,fold=fold,seed=seed,train_hash=array_hash(train_ids),test_hash=array_hash(test_ids),input_signature=input_signature)
    token=signature(resolved); old=folder/'config.json'
    if old.exists() and read_json(old)!=resolved: raise RuntimeError('Existing run has a different configuration, input or split')
    save_json(old,resolved)
    marker=folder/'metrics.json'
    if marker.exists():
        result=read_json(marker)
        if result['signature']!=token: raise RuntimeError('Result signature mismatch')
        return result
    stats=data.fit_teacher_scaler(train_ids); save_json(folder/'teacher_scaler.json',stats)
    soft=distillation_targets(data.folder,train_ids,fold,folder) if c['distill'] else None
    m=build_model(c,seed,device); last=folder/'last.pt'; stop=Stop()
    previous={sig:signal.getsignal(sig) for sig in [signal.SIGINT,signal.SIGTERM]}
    for sig in previous: signal.signal(sig,stop)
    try:
        if c['pretrain_steps'] and not last.exists(): pretrain(m,data,train_ids,c,fold,seed,folder,token,device,stop,pre_stop_after)
        ema=EMA(m,c['ema_decay']); opt=optimizer(m,c); sampler=QuotaSampler(data.y,train_ids,100000+10000*fold+seed,c['positive_quota']); seed_all(10000+seed); u=0
        if last.exists():
            state=torch.load(last,map_location=device,weights_only=False)
            if state['signature']!=token: raise RuntimeError('Checkpoint signature mismatch')
            m.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); ema.load_state_dict(state['ema']); sampler.load_state_dict(state['sampler']); u=state['update']; restore_rng(state['rng'])
        def snapshot(completed=False): atomic_torch(last,dict(signature=token,update=u,completed=completed,model=m.state_dict(),optimizer=opt.state_dict(),ema=ema.state_dict(),sampler=sampler.state_dict(),rng=rng_state()))
        while u<c['steps']:
            ids=sampler.next(); b=data.batch(ids,stats,device,soft); lrs=group_lrs(c,u+1)
            for group in opt.param_groups: group['lr']=lrs[group['role']]
            terms=update_step(m,opt,b,c,u+1); u+=1; ema.update(m,u)
            if u%100==0 or u==c['steps'] or stop.requested or stop_after is not None and u>=stop_after:
                snapshot(u==c['steps']); print('TRAIN',fold,seed,u,'/',c['steps'],terms,flush=True)
            if stop.requested or stop_after is not None and u>=stop_after: raise InterruptedError('Training checkpoint saved')
        if not evaluate_test: return dict(update=u)
        if not ema.initialized: raise RuntimeError('Main training must reach EMA initialization before test evaluation')
        ema.model.eval(); probabilities=[]; state=rng_state()
        try:
            with torch.inference_mode():
                for x in evaluation_loader(data.folder,test_ids,workers): probabilities.append(ema.model.predict_logits(x.to(device)).double().sigmoid().cpu().numpy())
        finally: restore_rng(state)
        p=np.concatenate(probabilities)
        if not np.isfinite(p).all(): raise FloatingPointError('Nonfinite predictions')
        np.savez_compressed(folder/'predictions.npz',window_id=test_ids,y=data.y[test_ids],probability=p)
        atomic_torch(folder/'model.pt',dict(config=c,seed=seed,model=ema.model.state_dict()))
        result=dict(fold=fold,seed=seed,signature=token,**metrics(data.y[test_ids],p)); save_json(marker,result); return result
    finally:
        for sig,handler in previous.items(): signal.signal(sig,handler)

def fingerprint(data,cfg):
    names=['x.npy','y.npy','teacher34.npy']
    if any(c['distill'] for c in cfg['folds'].values()): names+=['distill34.npy','distill34_valid.npy']
    return {name:file_hash(Path(data)/name) for name in names}

def run(data,out,config_path,device,seeds=None,folds=None,workers=2):
    data=PreparedWindows(data); out=Path(out); out.mkdir(parents=True,exist_ok=True); cfg=read_json(config_path); inputs=fingerprint(data.folder,cfg); partitions=splits(data.folder,data.y); records=[]; seeds=seeds or cfg['seeds']; folds=folds or [1,2]
    for fold in folds:
        tr,te=partitions[fold-1]; c=cfg['folds'][str(fold)]
        for seed in seeds:
            result=fit(data,c,fold,seed,tr,te,out/f'fold{fold}'/f'seed{seed}',device,inputs,workers); records.append(result); print('EVALUATION',result,flush=True)
    rows(out/'fold_metrics.csv',records)
    if set(folds)=={1,2}:
        values=[float(np.mean([r['auc'] for r in records if r['seed']==s])) for s in seeds]
        save_json(out/'summary.json',dict(seeds=seeds,seed_twofold_auc=values,mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True,type=Path); p.add_argument('--output',default=Path('outputs/mtvae'),type=Path); p.add_argument('--config',default=Path(__file__).resolve().parents[1]/'configs/mtvae.json',type=Path); p.add_argument('--device',default='cuda'); p.add_argument('--seeds',nargs='+',type=int); p.add_argument('--folds',nargs='+',type=int,choices=[1,2]); p.add_argument('--workers',type=int,default=2); a=p.parse_args(); torch.set_num_threads(2)
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; install a matching PyTorch build or use --device cpu')
    try: run(a.data,a.output,a.config,a.device,a.seeds,a.folds,a.workers)
    except InterruptedError as e: print(str(e),flush=True); raise SystemExit(130)
if __name__=='__main__': main()
