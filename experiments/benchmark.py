"""Independent nonclinical experiment on public sklearn digits, not historical TCIA results."""
import argparse,copy,csv,json,hashlib,platform,sys,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
R=Path(__file__).resolve().parent; E=.15; ATT=['clean','fgsm','bim','pgd']
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Flatten(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU());self.head=nn.Linear(64,10)
 def forward(self,x):return self.head(self.enc(x))
def seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)
def attack(m,x,y,k,steps=None,other=None):
 if k=='clean':return x.detach()
 n=steps or {'fgsm':1,'bim':5,'pgd':10,'adaptive':10}[k];a=E if k=='fgsm' else E/4
 z=(x+torch.empty_like(x).uniform_(-E,E)).clamp(0,1) if k in ['pgd','adaptive'] else x.clone();m.eval()
 for _ in range(n):
  z=z.detach().requires_grad_(True);p=m(z);loss=F.cross_entropy(p,y,reduction='sum')
  if other is not None:loss=loss-2*(p.softmax(1)-other(z).softmax(1)).abs().sum()
  g=torch.autograd.grad(loss,z)[0];z=(z.detach()+a*g.sign()).maximum(x-E).minimum(x+E).clamp(0,1)
 return z.detach()
def probs(m,x):
 m.eval()
 with torch.no_grad():return m(x).softmax(1).numpy()
def acc(m,x,y):return float((probs(m,x).argmax(1)==y.numpy()).mean())
def fit(m,x,y,v,w,epochs,s,mode,log,weights=(1,1)):
 seed(s);opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=1e-4);best=-1
 for e in range(epochs):
  total=0
  for ix in torch.randperm(len(y)).split(64):
   xx,yy=x[ix],y[ix];opt.zero_grad();m.train()
   if mode in ('uniform','weighted'):
    a=attack(m,xx,yy,'fgsm');b=attack(m,xx,yy,'bim');m.train();loss=F.cross_entropy(m(xx),yy)+.5*(weights[0]*F.cross_entropy(m(a),yy)+weights[1]*F.cross_entropy(m(b),yy))
   elif mode=='pgd_at':
    a=attack(m,xx,yy,'pgd',steps=5);m.train();loss=F.cross_entropy(m(xx),yy)+F.cross_entropy(m(a),yy)
   elif mode=='trades':
    a=(xx+torch.empty_like(xx).uniform_(-E,E)).clamp(0,1);m.eval();p=m(xx).softmax(1).detach()
    for _ in range(5):
     a=a.detach().requires_grad_(True);kl=F.kl_div(m(a).log_softmax(1),p,reduction='batchmean');g=torch.autograd.grad(kl,a)[0];a=(a.detach()+E/4*g.sign()).maximum(xx-E).minimum(xx+E).clamp(0,1)
    m.train();q=m(xx);loss=F.cross_entropy(q,yy)+6*F.kl_div(m(a.detach()).log_softmax(1),q.softmax(1),reduction='batchmean')
   else:loss=F.cross_entropy(m(xx),yy)
   loss.backward();opt.step();total+=float(loss.detach())*len(ix)
  vc=acc(m,v,w);vr=acc(m,attack(m,v,w,'bim'),w) if mode in ['uniform','weighted','pgd_at','trades','clean_continuation'] else vc;sel=(vc+vr)/2
  log.append(dict(seed=s,stage=mode,epoch=e+1,loss=total/len(y),val_clean=vc,val_bim_or_clean=vr,selection_score=sel))
  if sel>best:best=sel;state=copy.deepcopy(m.state_dict())
 m.load_state_dict(state);return m.eval()
def write(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prepare():
 p=R/'data';p.mkdir(exist_ok=True);d=load_digits();x=(d.images/16).astype('float32')[:,None];y=d.target.astype('int64');ids=np.arange(len(y));tr,te=train_test_split(ids,test_size=.2,stratify=y,random_state=2026);tr,va=train_test_split(tr,test_size=.25,stratify=y[tr],random_state=2026)
 np.savez_compressed(p/'digits.npz',images=x,labels=y,train=tr,val=va,test=te);write(p/'manifest.csv',[dict(sample_id=int(i),label=int(y[i]),split=k) for k,ix in [('train',tr),('val',va),('test',te)] for i in ix]);print('split',len(tr),len(va),len(te),flush=True)
def ds(m,s,r,x):
 p=probs(m,x);return {'pd_tdl':abs(p-probs(s,x)).sum(1),'random_disagreement':abs(p-probs(r,x)).sum(1),'confidence':1-p.max(1),'squeeze':abs(p-probs(m,torch.round(x*7)/7)).sum(1)}
def features(m,x):
 with torch.no_grad():return m.enc(x).numpy()
def unit(z):return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
def run(s,d,out):
 seed(s);logs=[];rob=[];det=[];attr=[];times=[];raw=[];dr=[];ar=[];xx=torch.from_numpy(d['images']);yy=torch.from_numpy(d['labels']);it,iv,ie=[d[k] for k in ['train','val','test']];x,y=xx[it],yy[it];v,w=xx[iv],yy[iv];t,u=xx[ie],yy[ie]
 m=fit(Net(),x,y,v,w,15,s,'target',logs);seed(s+100);su=fit(Net(),torch.rot90(x,1,(2,3)),y,torch.rot90(v,1,(2,3)),w,10,s+100,'rotated_source',logs);su=fit(su,x,y,v,w,15,s+101,'transfer_surrogate',logs);seed(s+200);ra=fit(Net(),x,y,v,w,15,s+200,'random_surrogate',logs)
 vv=ds(m,su,ra,v);th={k:float(np.sort(a)[int(np.ceil(.95*len(a)))-1]) for k,a in vv.items()};va={k:attack(m,v,w,k) for k in ATT};ta={k:attack(m,t,u,k) for k in ATT};ta['adaptive']=attack(m,t,u,'adaptive',other=su)
 z=np.concatenate([features(su,attack(m,x,y,k)) for k in ATT[:3]]);ac=np.repeat(np.arange(3),len(y));mu=z.mean(0);sd=np.maximum(z.std(0),1e-6);head=LogisticRegression(max_iter=2000,random_state=s).fit((z-mu)/sd,ac);refs=np.stack([unit(z[ac==i][:100]).mean(0) for i in range(3)])
 def sc(a):
  zz=features(su,a);return unit(zz)@refs.T,head.predict_proba((zz-mu)/sd)
 vs=[sc(va[k]) for k in ATT[:3]];labels=np.repeat(np.arange(3),len(w));etas=[0,.25,.5,.75,1];eta_scores=[f1_score(labels,np.concatenate([(e*a+(1-e)*b).argmax(1) for a,b in vs]),average='macro') for e in etas];eta=etas[int(np.argmax(eta_scores))]
 for k,a in ta.items():
  scores=ds(m,su,ra,a)
  for method,p in scores.items():
   for i,j in enumerate(ie):dr.append(dict(seed=s,method=method,attack=k,sample_id=int(j),is_attack=int(k!='clean'),score=float(p[i]),threshold=th[method],flag=int(p[i]>th[method])))
  if k in ATT[:3]:
   a1,b1=sc(a);flags=scores['pd_tdl']>th['pd_tdl']
   for method,e in [('confidence_only',0),('similarity_only',1),('selected_fusion',eta)]:
    ap=(e*a1+(1-e)*b1).argmax(1)
    for i,j in enumerate(ie):ar.append(dict(seed=s,method=method,attack=k,sample_id=int(j),true_attack=ATT.index(k),pred_attack=int(ap[i]),flag=int(flags[i]),eta=e,similarities=json.dumps(a1[i].tolist()),probabilities=json.dumps(b1[i].tolist())))
 for method in th:
  cl=[a for a in dr if a['method']==method and a['attack']=='clean']
  for k in ['fgsm','bim','pgd','adaptive']:
   at=[a for a in dr if a['method']==method and a['attack']==k];q=cl+at;lab=[a['is_attack'] for a in q];p=[a['score'] for a in q];det.append(dict(seed=s,method=method,attack=k,threshold=th[method],val_fpr=float((vv[method]>th[method]).mean()),test_fpr=np.mean([a['flag'] for a in cl]),sensitivity=np.mean([a['flag'] for a in at]),auroc=roc_auc_score(lab,p),auprc=average_precision_score(lab,p)))
 for method in ['confidence_only','similarity_only','selected_fusion']:
  q=[a for a in ar if a['method']==method];l=np.array([a['true_attack'] for a in q]);p=np.array([a['pred_attack'] for a in q]);f=np.array([a['flag'] for a in q],bool);attr.append(dict(seed=s,method=method,eta=q[0]['eta'],accuracy=float((l==p).mean()),macro_f1=f1_score(l,p,average='macro'),flagged_n=int(f.sum()),flagged_accuracy=float((l[f]==p[f]).mean()) if f.any() else None))
 er=np.array([1-acc(m,va[k],w)+.01 for k in ['fgsm','bim']]);weights=er/er.mean();models={'initial_target':m}
 for mode in ['clean_continuation','pgd_at','trades','uniform','weighted']:models[mode]=fit(copy.deepcopy(m),x,y,v,w,10,s+300,mode,logs,weights if mode=='weighted' else (1,1))
 for method,model in models.items():
  pc=probs(model,t);cc=pc.argmax(1)==u.numpy()
  for k in ATT:
   seed(s+400+ATT.index(k));a=attack(model,t,u,k);p=probs(model,a);ok=p.argmax(1)==u.numpy();delta=(a-t).abs().flatten(1).max(1).values.numpy();rob.append(dict(seed=s,method=method,attack=k,accuracy=float(ok.mean()),macro_f1=f1_score(u.numpy(),p.argmax(1),average='macro'),asr=float((~ok[cc]).mean()) if k!='clean' and cc.any() else None,max_linf=float(delta.max())))
   for i,j in enumerate(ie):raw.append(dict(seed=s,method=method,attack=k,sample_id=int(j),true_label=int(u[i]),clean_pred=int(pc[i].argmax()),pred=int(p[i].argmax()),linf=float(delta[i]),probabilities=json.dumps(p[i].tolist())))
  for _ in range(5):probs(model,t)
  for i in range(30):start=time.perf_counter();probs(model,t);times.append(dict(seed=s,method=method,repeat=i,images=len(t),batch_ms=(time.perf_counter()-start)*1000))
 (out/'checkpoints').mkdir(exist_ok=True);torch.save(dict(models={k:v.state_dict() for k,v in {**models,'transfer_surrogate':su,'random_surrogate':ra}.items()},thresholds=th,eta=eta,weights=weights.tolist(),attribution_coef=torch.tensor(head.coef_/sd),attribution_intercept=torch.tensor(head.intercept_-(head.coef_/sd)@mu),reference_means=torch.tensor(refs),seed=s),out/'checkpoints'/f'seed_{s}.pt')
 for name,a in [('predictions',raw),('detector_predictions',dr),('attribution_predictions',ar)]:write(out/f'{name}_{s}.csv',a)
 print('completed seed',s,flush=True);return rob,det,attr,times,logs,[dict(seed=s,thresholds=th,eta=eta,weights=weights.tolist(),eta_validation_f1=eta_scores)]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[11,23,37]);ap.add_argument('--output',type=Path,default=R/'results');args=ap.parse_args();out=args.output;out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True);data=R/'data/digits.npz'
 if not data.exists():prepare()
 d=np.load(data);allr=[[] for _ in range(6)]
 for s in args.seeds:
  for a,b in zip(allr,run(s,d,out)):a.extend(b)
 for name,a in zip(['robustness','detection','attribution','timing','training_log'],allr[:5]):write(out/(name+'.csv'),a)
 import sklearn
 (out/'run_metadata.json').write_text(json.dumps(dict(scope='Non-clinical digits benchmark, not original medical experiment',seeds=args.seeds,epsilon=E,python=sys.version,torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,platform=platform.platform(),device='CPU',threads=2,dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),config=allr[5]),indent=2))
if __name__=='__main__':main()
