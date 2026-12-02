"""Read prepared DAAD arrays. No filtering, resampling, normalization or segmentation."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from common import labels

class PreparedWindows:
    def __init__(self,folder):
        self.folder=Path(folder); self.y=labels(folder)
        self.x=np.load(self.folder/'x.npy',mmap_mode='r',allow_pickle=False)
        self.teacher=np.load(self.folder/'teacher34.npy',mmap_mode='r',allow_pickle=False)
        if self.x.shape!=(len(self.y),3840,3) or self.x.dtype!=np.float32: raise ValueError('x.npy must be float32 [N,3840,3]')
        if self.teacher.shape!=(len(self.y),34) or not np.isfinite(self.teacher).all(): raise ValueError('teacher34.npy must be finite [N,34]')

    def signals(self,ids):
        x=np.array(self.x[np.asarray(ids)],dtype='float32',copy=True)
        if not np.isfinite(x).all(): raise ValueError('Nonfinite prepared waveform')
        return torch.from_numpy(x)

    def fit_teacher_scaler(self,ids):
        values=np.asarray(self.teacher[ids],dtype='float64'); sd=values.std(0); sd[sd<1e-8]=1.
        return dict(mean=values.mean(0).tolist(),std=sd.tolist())

    def batch(self,ids,stats,device,soft=None):
        ids=np.asarray(ids); f=np.asarray(self.teacher[ids],dtype='float64')
        f=np.clip((f-np.asarray(stats['mean']))/np.asarray(stats['std']),-10,10).astype('float32')
        batch=dict(x=self.signals(ids).to(device),y=torch.from_numpy(np.asarray(self.y[ids],dtype='int64')).to(device),features=torch.from_numpy(f).to(device))
        if soft is not None:
            values=np.asarray(soft[ids],dtype='float32')
            if not np.isfinite(values).all(): raise ValueError('Missing training-only distillation target')
            batch['soft']=torch.from_numpy(values).to(device)
        return batch

class EvaluationWindows(Dataset):
    def __init__(self,folder,ids):
        self.x=np.load(Path(folder)/'x.npy',mmap_mode='r',allow_pickle=False); self.ids=np.asarray(ids)
    def __len__(self): return len(self.ids)
    def __getitem__(self,i): return torch.from_numpy(np.array(self.x[int(self.ids[i])],dtype='float32',copy=True))

def evaluation_loader(folder,ids,workers=2):
    return DataLoader(EvaluationWindows(folder,ids),batch_size=128,num_workers=workers,pin_memory=torch.cuda.is_available(),generator=torch.Generator().manual_seed(50042))
