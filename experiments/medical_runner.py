"""Prospective CPU adaptation of the independent benchmark to prepared medical arrays.
Not a reproduction of the unavailable historical clinical code. No result is shipped for this runner.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np, torch
from torch import nn
import benchmark as b
class Compact(nn.Module):
 def __init__(self,n):
  super().__init__();self.enc=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(512,64),nn.ReLU());self.head=nn.Linear(64,n)
 def forward(self,x):return self.head(self.enc(x))
class ResNet(nn.Module):
 def __init__(self,n):
  super().__init__();from torchvision.models import resnet101
  backbone=resnet101(weights=None);backbone.fc=nn.Identity();self.enc=nn.Sequential(nn.Conv2d(1,3,1),backbone);self.head=nn.Linear(2048,n)
 def forward(self,x):return self.head(self.enc(x))
def main():
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('output',type=Path);p.add_argument('--backbone',choices=['compact','resnet101'],default='compact');p.add_argument('--seeds',nargs='+',type=int,default=[11,23,37]);p.add_argument('--epsilon',type=float,default=8/255);a=p.parse_args();d=np.load(a.data,allow_pickle=False);n=len(np.unique(d['labels']));assert set(np.unique(d['labels']))==set(range(n));assert d['images'].ndim==4 and d['images'].shape[1]==1;assert 0<a.epsilon<=1
 b.E=a.epsilon;b.Net=lambda:Compact(n) if a.backbone=='compact' else ResNet(n)
 # Limit activation-memory use during attack generation and inference on the CPU.
 attack,probs,features=b.attack,b.probs,b.features
 b.attack=lambda m,x,y,k,steps=None,other=None:torch.cat([attack(m,xx,yy,k,steps,other) for xx,yy in zip(x.split(16),y.split(16))])
 b.probs=lambda m,x:np.concatenate([probs(m,xx) for xx in x.split(16)])
 b.features=lambda m,x:np.concatenate([features(m,xx) for xx in x.split(16)])
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);a.output.mkdir(parents=True,exist_ok=True);allr=[[] for _ in range(6)]
 for s in a.seeds:
  for out,rows in zip(allr,b.run(s,d,a.output)):out.extend(rows)
 for name,rows in zip(['robustness','detection','attribution','timing','training_log'],allr[:5]):b.write(a.output/(name+'.csv'),rows)
 (a.output/'run_metadata.json').write_text(json.dumps(dict(scope='New medical run, not original historical experiment',dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),backbone=a.backbone,initialization='random; rotated training-only transfer source',epsilon=a.epsilon,seeds=a.seeds,python=sys.version,torch=torch.__version__,config=allr[5]),indent=2))
if __name__=='__main__':main()
