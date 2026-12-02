"""Synthetic tests. No DAAD data or trained assets required."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from common import splits,array_hash,seed_all
from mtvae.model import build_model,MTVAE
from mtvae.dataloader import PreparedWindows
from mtvae.trainer import QuotaSampler,EMA,optimizer,update_step,tf_pretrain_step,fit
from rf62.model import RF62
from rf62.trainer import run as fit_rf

class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.root=Path(__file__).resolve().parents[1]
        cls.config=json.loads((cls.root/'configs/mtvae.json').read_text())
    def test_splits_and_rf_training(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder); data=folder/'data';data.mkdir();g=np.random.default_rng(5);y=np.tile([0,1],32);x=g.normal(size=(64,67));np.save(data/'y.npy',y);np.save(data/'features67.npy',x)
            pair=splits(data,y)
            self.assertFalse(np.intersect1d(*pair[0]).size)
            model=RF62(n_estimators=3,max_features=14,n_jobs=1).fit(x[:32],y[:32]);p=model.predict_proba(x[32:]);self.assertTrue(np.isfinite(p).all())
            cfg=folder/'config.json';cfg.write_text(json.dumps(dict(seeds=[42],n_estimators=3,max_features=14,n_jobs=1)));fit_rf(data,folder/'rf',cfg)
            self.assertTrue((folder/'rf/summary.json').exists())
            fit_rf(data,folder/'rf',cfg)
    def test_model_training_and_sampler_resume(self):
        for fold in ['1','2']:
            c=self.config['folds'][fold];m=build_model(c);seed_all(11);b=dict(x=torch.randn(4,3840,3),y=torch.tensor([0,1,0,1]),features=torch.randn(4,34),soft=torch.tensor([.1,.8,.2,.9]))
            opt=optimizer(m,c);tf_pretrain_step(m,opt,b['x'],c,1);update_step(m,optimizer(m,c),b,c,1)
            m.eval();state={k:v.clone() for k,v in m.state_dict().items()};other=MTVAE(c);other.load_state_dict(state);other.eval()
            with torch.no_grad():torch.testing.assert_close(m.predict_logits(b['x']),other.predict_logits(b['x']),rtol=0,atol=0)
        y=np.tile([0,1],32);ids=np.arange(48);a=QuotaSampler(y,ids,42,12)
        for _ in range(7):self.assertEqual(int(y[a.next()].sum()),12)
        b=QuotaSampler(y,ids,42,12);b.load_state_dict(copy.deepcopy(a.state_dict()));np.testing.assert_array_equal(a.next(),b.next())
    def test_ema_resume(self):
        for decay in [.999,.9995]:
            m=torch.nn.Linear(2,2);a=EMA(m,decay)
            for u in range(1,1002):a.update(m,u)
            b=EMA(m,decay);b.load_state_dict(copy.deepcopy(a.state_dict()));a.update(m,1002);b.update(m,1002)
            for k,v in a.model.state_dict().items():torch.testing.assert_close(v,b.model.state_dict()[k],rtol=0,atol=0)
    def test_teacher_feature_interface(self):
        from mtvae.teacher_features import descriptors,teacher_features,prepare_file,ALL_NAMES
        g=np.random.default_rng(9);x=g.normal(size=(2,3840,3)).astype('float32');x[1]=0
        raw,valid=descriptors(x);targets=teacher_features(x)
        self.assertEqual(raw.shape,(2,34));self.assertEqual(len(ALL_NAMES),34);self.assertTrue(np.isfinite(targets).all())
        self.assertFalse(valid[1,19:21].any());self.assertFalse(valid[1,23:27].any())
        np.testing.assert_array_equal(targets[:1],teacher_features(x[:1]))
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);np.save(folder/'x.npy',x);prepare_file(folder/'x.npy',folder,chunk_size=1)
            np.testing.assert_array_equal(np.load(folder/'teacher34.npy'),targets)
            np.testing.assert_array_equal(np.load(folder/'distill34_valid.npy'),valid)
            prepare_file(folder/'x.npy',folder,chunk_size=1,resume=True)
            with self.assertRaises(RuntimeError):prepare_file(folder/'x.npy',folder,chunk_size=1)

    def test_actual_trainer_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);g=np.random.default_rng(7);np.save(root/'x.npy',g.normal(size=(64,3840,3)).astype('float32'));np.save(root/'y.npy',np.tile([0,1],32));np.save(root/'teacher34.npy',g.normal(size=(64,34)).astype('float32'))
            data=PreparedWindows(root);tr,te=splits(root,data.y)[0]
            for fold in ['1','2']:
                c=copy.deepcopy(self.config['folds'][fold]);c.update(pretrain_steps=2,steps=3,distill=False);a=root/('a'+fold);b=root/('b'+fold)
                fit(data,c,int(fold),42,tr,te,a,'cpu',dict(synthetic=True),workers=0,evaluate_test=False)
                with self.assertRaises(InterruptedError):fit(data,c,int(fold),42,tr,te,b,'cpu',dict(synthetic=True),workers=0,pre_stop_after=1,evaluate_test=False)
                with self.assertRaises(InterruptedError):fit(data,c,int(fold),42,tr,te,b,'cpu',dict(synthetic=True),workers=0,stop_after=1,evaluate_test=False)
                fit(data,c,int(fold),42,tr,te,b,'cpu',dict(synthetic=True),workers=0,evaluate_test=False)
                aa=torch.load(a/'last.pt',map_location='cpu',weights_only=False);bb=torch.load(b/'last.pt',map_location='cpu',weights_only=False)
                for k,v in aa['model'].items():torch.testing.assert_close(v,bb['model'][k],rtol=0,atol=0)
                self.assertEqual(aa['sampler']['cursor'],bb['sampler']['cursor'])

if __name__=='__main__':unittest.main()
