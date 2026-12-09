"""Run saved digits models on an included held-out image; outputs are not clinical decisions."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from benchmark import Net,probs,features,unit
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--sample',type=int,default=0,help='position in fixed test split');p.add_argument('--seed',type=int,default=11);a=p.parse_args();d=np.load(R/'data/digits.npz');i=d['test'][a.sample];x=torch.from_numpy(d['images'][i:i+1]);ck=torch.load(R/'results/checkpoints'/f'seed_{a.seed}.pt',weights_only=True,map_location='cpu');models={}
for name in ('initial_target','transfer_surrogate','weighted'):
 m=Net();m.load_state_dict(ck['models'][name]);models[name]=m.eval()
p0=probs(models['initial_target'],x)[0];p1=probs(models['transfer_surrogate'],x)[0];score=float(abs(p0-p1).sum());flag=score>ck['thresholds']['pd_tdl'];z=features(models['transfer_surrogate'],x);logit=z@ck['attribution_coef'].numpy().T+ck['attribution_intercept'].numpy();q=torch.from_numpy(logit).softmax(1).numpy();cos=unit(z)@ck['reference_means'].numpy().T;at=int((ck['eta']*cos+(1-ck['eta'])*q).argmax(1).item());print(json.dumps({'scope':'Nonclinical digit demo','sample_id':int(i),'true_digit':int(d['labels'][i]),'target_digit':int(p0.argmax()),'screen_score':score,'flagged':flag,'attribution_if_flagged':['clean','fgsm','bim'][at] if flag else None,'robust_model_digit':int(probs(models['weighted'],x).argmax(1))},indent=2))
