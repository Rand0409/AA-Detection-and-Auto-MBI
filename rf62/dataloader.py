"""Read the supplied DAAD feature matrix and labels, in matching row order."""
from pathlib import Path
import numpy as np
from common import labels

def load(folder):
    y=labels(folder); x=np.load(Path(folder)/'features67.npy',mmap_mode='r',allow_pickle=False)
    if x.shape!=(len(y),62) or not np.isfinite(x).all(): raise ValueError('features62.npy must be a finite [N,62] matrix aligned with y.npy')
    return x,y
