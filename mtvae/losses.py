import math
import torch
from torch.nn import functional as F

def schedule(u,c):
    lr=max(1e-5,c['lr']+(1e-5-c['lr'])*.5*(1-math.cos(math.pi*min(max(u-1,0),38676)/38676)))
    beta=c['beta']*min(1.,u/c['kl_warmup'])
    return lr,beta

def objective(out,b,c,u):
    y=b['y'].float(); logit=out['Logit']
    hard=F.binary_cross_entropy_with_logits(logit,y,pos_weight=logit.new_tensor(c['w']),reduction='none')
    if c['loss']=='FOCAL':
        pt=torch.where(y==1,logit.sigmoid(),(-logit).sigmoid()); hard=4*(1-pt).square()*hard
    hard=hard.mean()/((1-c['q'])+c['q']*c['w'])
    soft=hard.new_zeros(())
    if c['distill']: soft=F.binary_cross_entropy_with_logits(logit,b['soft'].detach().clamp(1e-4,1-1e-4))
    cls=(1-c['distill_alpha'])*hard+c['distill_alpha']*soft if c['distill'] else hard
    rec=(out['reconstruction']-b['x']).square().mean(); feat=(out['F_pred']-b['features']).square().mean()
    mu,lv=out['Mu'],out['Logvar']; kl=(-.5*(1+lv-mu.square()-lv.exp())).mean()
    aux=c['rec']*rec+c['teacher']*feat+schedule(u,c)[1]*kl
    return cls+aux,cls,aux,dict(classification=cls,hard=hard,soft=soft,reconstruction=rec,teacher=feat,KL=kl)

def shared_parameters(m):
    modules=[m.branches,m.modality_fusion,m.fusion,m.mu]
    if hasattr(m,'slow_branches'): modules.extend([m.slow_branches,m.slow_gates])
    ids={id(p) for module in modules for p in module.parameters()}
    return [p for p in m.parameters() if id(p) in ids]

def backward(total,cls,aux,m,c):
    if c['priority']:
        ps=shared_parameters(m); gc=torch.autograd.grad(cls,ps,retain_graph=True,allow_unused=True); ga=torch.autograd.grad(aux,ps,retain_graph=True,allow_unused=True)
        gc=[torch.zeros_like(p) if g is None else g for p,g in zip(ps,gc)]; ga=[torch.zeros_like(p) if g is None else g for p,g in zip(ps,ga)]
        nc2=sum(g.double().square().sum() for g in gc); nc=nc2.sqrt(); dot=sum(a.double().mul(b.double()).sum() for a,b in zip(ga,gc))
        if nc<=1e-12: gp=[torch.zeros_like(g) for g in ga]
        elif dot<0: gp=[a-(dot/nc2).to(a.dtype)*b for a,b in zip(ga,gc)]
        else: gp=ga
        pn=sum(g.double().square().sum() for g in gp).sqrt(); ratio=0. if nc<=1e-12 else min(1.,float(.30*nc/max(float(pn),1e-12)))
        combined=[a+ratio*b for a,b in zip(gc,gp)]
    total.backward()
    if c['priority']:
        for p,g in zip(ps,combined): p.grad=g
    torch.nn.utils.clip_grad_norm_(m.parameters(),c['clip'],error_if_nonfinite=True)
