"""Scikit-learn RF-62 classifier, with training-partition feature scaling."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

class RF62:
    def __init__(self,n_estimators=90,max_features=14,seed=42,n_jobs=2):
        self.model=RandomForestClassifier(n_estimators=n_estimators,max_features=max_features,class_weight=None,random_state=seed,n_jobs=n_jobs,bootstrap=True,criterion='gini')
    def fit(self,x,y):
        x=np.array(x,dtype='float64',copy=True); y=np.asarray(y)
        if x.ndim!=2 or x.shape[1]!=62 or not np.isfinite(x).all() or set(np.unique(y))!={0,1}: raise ValueError('RF-62 requires finite training features and both labels')
        self.mean=x.mean(0); self.std=x.std(0,ddof=1); self.std=np.where(self.std>0,self.std,1.)
        ratio=float((y==0).sum()/(y==1).sum()); self.model.set_params(class_weight={0:1.,1:ratio}); self.model.fit((x-self.mean)/self.std,y); return self
    def predict_proba(self,x):
        x=np.asarray(x,dtype='float64')
        if not np.isfinite(x).all(): raise ValueError('Nonfinite RF input')
        return self.model.predict_proba((x-self.mean)/self.std)[:,list(self.model.classes_).index(1)]
