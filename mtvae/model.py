"""Waveform MT-VAE. Input: [batch,3840,3] in PPG, EDA, ACC order."""
import copy
import torch
from torch import nn

class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for ci,co,k in zip([1,32,64,128],[32,64,128,128],[7,5,3,3]):
            layers.extend([nn.Conv1d(ci,co,k,2,k//2),nn.ReLU()])
        self.conv=nn.Sequential(*layers)
        self.attn=nn.MultiheadAttention(128,4,batch_first=True)
        self.norm=nn.LayerNorm(128)

class TimePool(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(128,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.score[-1].weight); nn.init.zeros_(self.score[-1].bias)
    def forward(self,h):
        return (self.score(h).softmax(1)*h).sum(1)

class Concat(nn.Module):
    def forward(self,h): return h.flatten(1)

def stable(module):
    for name,child in list(module.named_children()):
        if isinstance(child,nn.ReLU): setattr(module,name,nn.LeakyReLU(.1))
        elif isinstance(child,nn.Dropout): setattr(module,name,nn.Dropout(.1))
        else: stable(child)

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches=nn.ModuleList([Branch() for _ in range(3)])
        self.fusion=nn.Sequential(nn.Linear(384,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,100),nn.ReLU())
        self.mu=nn.Linear(100,44); self.logvar=nn.Linear(100,44)
        self.classifier=nn.Sequential(nn.Linear(44,32),nn.GELU(),nn.Dropout(.3),nn.Linear(32,1))
        self.feature_heads=nn.ModuleList([nn.Sequential(nn.Linear(44,32),nn.ReLU(),nn.Linear(32,n)) for n in [10,17,7]])
        self.decoder=nn.Sequential(nn.Linear(44,100),nn.ReLU(),nn.Linear(100,128),nn.ReLU(),nn.Linear(128,256),nn.ReLU(),nn.Linear(256,11520))
        stable(self)
        nn.init.normal_(self.logvar.weight,std=.001); nn.init.zeros_(self.logvar.bias)
        for branch in self.branches: branch.time_pool=TimePool()
        for branch in self.branches:
            for index,k,stride in zip([0,2,4,6],[7,5,5,5],[2,2,4,4]):
                old=branch.conv[index]
                if old.kernel_size!=(k,): old=nn.Conv1d(old.in_channels,old.out_channels,k,bias=old.bias is not None); branch.conv[index]=old
                old.stride=(stride,); old.dilation=(1,); old.padding=(k//2,)
        self.modality_fusion=Concat()

class MultiFirst(nn.Module):
    def __init__(self,kernels):
        super().__init__()
        self.paths=nn.ModuleList([nn.Conv1d(1,n,k,2,k//2) for n,k in zip([11,11,10],kernels)])
    def forward(self,x): return torch.cat([p(x) for p in self.paths],1)

def configure_backbone(m,c):
    for layer in m.classifier.modules():
        if isinstance(layer,nn.Dropout): layer.p=c['dropout']
    if c['multiscale']:
        for branch,kernels in zip(m.branches,[[3,7,15],[7,15,31],[3,7,15]]): branch.conv[0]=MultiFirst(kernels)

class ResidualFusion(nn.Module):
    def __init__(self,base):
        super().__init__(); self.base=base
        self.residual=nn.Sequential(nn.Linear(100,100),nn.GELU(),nn.Linear(100,100))
        nn.init.zeros_(self.residual[-1].weight); nn.init.zeros_(self.residual[-1].bias)
    def forward(self,x):
        h=self.base(x); return h+self.residual(h)

class SlowBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.AvgPool1d(64,64),nn.Conv1d(1,32,5,padding=2),nn.GELU(),nn.Conv1d(32,64,5,padding=2),nn.GELU(),nn.Conv1d(64,128,3,padding=2,dilation=2),nn.GELU())
        self.score=nn.Linear(128,1)
    def forward(self,x):
        h=self.net(x[:,None]).transpose(1,2); return (h*self.score(h).softmax(1)).sum(1)

class TimeFrequencyAux(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_project=nn.Sequential(nn.Linear(100,128),nn.GELU(),nn.Linear(128,64))
        self.freq_encoder=nn.Sequential(nn.Conv1d(3,32,7,4,3),nn.GELU(),nn.Conv1d(32,64,5,4,2),nn.GELU(),nn.Conv1d(64,128,3,padding=1),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        self.freq_project=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,64))
    def frequency(self,f): return self.freq_project(self.freq_encoder(f.transpose(1,2)).squeeze(-1))

class MTVAE(Backbone):
    def __init__(self,c,training_modules=True):
        super().__init__(); self.config=copy.deepcopy(c); configure_backbone(self,c)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261118)
            if c['novel']=='residual': self.fusion=ResidualFusion(self.fusion)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261120)
            if c['structure']=='dual':
                self.slow_branches=nn.ModuleList([SlowBranch() for _ in range(3)])
                self.slow_gates=nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(3)])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261122); dz=c['latent_dim']
            if dz!=44:
                def out_layer(old):
                    layer=nn.Linear(old.in_features,dz); n=min(44,dz)
                    layer.weight.data[:n]=old.weight.data[:n]; layer.bias.data[:n]=old.bias.data[:n]; return layer
                def in_layer(old):
                    layer=nn.Linear(dz,old.out_features); nn.init.zeros_(layer.weight); n=min(44,dz)
                    layer.weight.data[:,:n]=old.weight.data[:,:n]; layer.bias.data.copy_(old.bias.data); return layer
                self.mu=out_layer(self.mu); self.logvar=out_layer(self.logvar)
                self.classifier[0]=in_layer(self.classifier[0]); self.decoder[0]=in_layer(self.decoder[0])
                for head in self.feature_heads: head[0]=in_layer(head[0])
        if c['encoder']=='dilation1124':
            for branch in self.branches:
                for layer,d in zip([branch.conv[4],branch.conv[6]],[2,4]): layer.dilation=(d,); layer.padding=(d*(layer.kernel_size[0]-1)//2,)
        if training_modules:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20261125); self.tf_aux=TimeFrequencyAux()

    def representations(self,x,supervised=True):
        if x.ndim!=3 or x.shape[1:]!=(3840,3) or not torch.isfinite(x).all(): raise ValueError('Expected finite [batch,3840,3] waveform input')
        embeds=[]
        for j,branch in enumerate(self.branches):
            h=branch.conv(x[:,:,j:j+1].transpose(1,2)).transpose(1,2)
            a,_=branch.attn(h,h,h,need_weights=False); h=branch.norm(h+a); pooled=branch.time_pool(h)
            if hasattr(self,'slow_branches'): pooled=pooled+self.slow_gates[j].tanh()*self.slow_branches[j](x[:,:,j])
            embeds.append(pooled)
        f=self.fusion(self.modality_fusion(torch.stack(embeds,1))); mu=self.mu(f)
        out=dict(H_fusion=f,Mu=mu,Logvar=self.logvar(f).clamp(-8,8))
        if supervised: out.update(Logit=self.classifier(mu).squeeze(1),F_pred=torch.cat([head(mu) for head in self.feature_heads],1))
        return out

    def forward(self,x):
        out=self.representations(x,supervised=False); z=out['Mu']+(.5*out['Logvar']).exp()*torch.randn_like(out['Mu'])
        out['reconstruction']=self.decoder(z).reshape(-1,3840,3)
        out['Logit']=self.classifier(out['Mu']).squeeze(1); out['F_pred']=torch.cat([head(out['Mu']) for head in self.feature_heads],1)
        return out

    def predict_logits(self,x): return self.representations(x)['Logit']

def build_model(c,seed=42,device='cpu'):
    from common import seed_all
    seed_all(seed); initial=Backbone().state_dict()
    seed_all(seed); base=Backbone(); configure_backbone(base,c); state=base.state_dict()
    for k,v in initial.items():
        if c['multiscale'] and any(k==f'branches.{j}.conv.0.{p}' for j in range(3) for p in ['weight','bias']): continue
        state[k]=v
    base.load_state_dict(state); m=MTVAE(c); target=m.state_dict()
    for k,v in base.state_dict().items():
        name='fusion.base.'+k[len('fusion.'):] if c['novel']=='residual' and k.startswith('fusion.') else k
        if target[name].shape!=v.shape:
            n=min(44,c['latent_dim'])
            if name in ['mu.weight','mu.bias','logvar.weight','logvar.bias']: target[name][:n]=v[:n]; continue
            if name in ['classifier.0.weight','decoder.0.weight'] or name.startswith('feature_heads.') and name.endswith('.0.weight'): target[name][:,:n]=v[:,:n]; continue
            raise RuntimeError('Incompatible parameter shape: '+name)
        target[name]=v
    m.load_state_dict(target); return m.to(device)
