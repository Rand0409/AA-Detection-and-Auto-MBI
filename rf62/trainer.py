"""Train fixed RF-62 configurations using two outer folds."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from common import labels,splits,read_json,save_json,rows,metrics,array_hash,signature,file_hash
from .dataloader import load
from .model import RF62

def run(data,out,cfg,seeds=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); x,y=load(data); partitions=splits(data,y); config=read_json(cfg); seeds=seeds or config['seeds']; records=[]
    inputs=dict(features=file_hash(Path(data)/'features67.npy'),labels=file_hash(Path(data)/'y.npy'))
    for fold,(tr,te) in enumerate(partitions,1):
        for seed in seeds:
            folder=out/f'fold{fold}'/f'seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
            resolved=dict(config=config,seed=seed,fold=fold,train_hash=array_hash(tr),test_hash=array_hash(te),inputs=inputs); token=signature(resolved); result=folder/'metrics.json'
            if result.exists():
                saved=read_json(result)
                if saved['signature']!=token: raise RuntimeError('Existing RF run has a different configuration or input')
                records.append(saved); continue
            model=RF62(config['n_estimators'],config['max_features'],seed,config['n_jobs']).fit(x[tr],y[tr]); p=model.predict_proba(x[te])
            joblib.dump(model,folder/'model.joblib'); np.savez_compressed(folder/'predictions.npz',window_id=te,y=y[te],probability=p)
            record=dict(fold=fold,seed=seed,signature=token,**metrics(y[te],p)); save_json(folder/'config.json',resolved); save_json(result,record); records.append(record); print('RF',record,flush=True)
    rows(out/'fold_metrics.csv',records)
    values=[float(np.mean([r['auc'] for r in records if r['seed']==s])) for s in seeds]
    save_json(out/'summary.json',dict(seeds=seeds,seed_twofold_auc=values,mean=float(np.mean(values)),sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True,type=Path); p.add_argument('--output',default=Path('outputs/rf62'),type=Path); p.add_argument('--config',default=Path(__file__).resolve().parents[1]/'configs/rf62.json',type=Path); p.add_argument('--seeds',nargs='+',type=int); a=p.parse_args(); run(a.data,a.output,a.config,a.seeds)
if __name__=='__main__': main()
