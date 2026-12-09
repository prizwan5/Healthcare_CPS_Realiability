"""Calculate summaries and audit reported values directly from per-image results."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.stats import t
from sklearn.metrics import f1_score,roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent/'results'; r=pd.read_csv(R/'robustness.csv');d=pd.read_csv(R/'detection.csv');a=pd.read_csv(R/'attribution.csv');rows=[]
for (method,attack),g in r.groupby(['method','attack']):
 v=g.accuracy;n=len(v);sd=v.std(ddof=1);ci=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan;rows.append(dict(method=method,attack=attack,n=n,mean_accuracy=v.mean(),sd_accuracy=sd,ci95_halfwidth=ci))
s=pd.DataFrame(rows);s.to_csv(R/'robustness_summary.csv',index=False);d.groupby(['method','attack'])[['test_fpr','val_fpr','sensitivity','auroc','auprc']].agg(['mean','std']).to_csv(R/'detection_summary.csv');a.groupby('method')[['accuracy','macro_f1','flagged_accuracy']].agg(['mean','std']).to_csv(R/'attribution_summary.csv');tm=pd.read_csv(R/'timing.csv');tm.groupby('method').batch_ms.agg(median='median',p95=lambda x:np.percentile(x,95)).to_csv(R/'timing_summary.csv')
# Audit all raw diagnostic rows and detector AUROCs against summary files.
raw=pd.concat([pd.read_csv(p) for p in sorted(R.glob('predictions_*.csv'))]);dr=pd.concat([pd.read_csv(p) for p in sorted(R.glob('detector_predictions_*.csv'))]);ar=pd.concat([pd.read_csv(p) for p in sorted(R.glob('attribution_predictions_*.csv'))]);checks=0
for q in r.itertuples():
 g=raw[(raw.seed==q.seed)&(raw.method==q.method)&(raw.attack==q.attack)];assert len(g)==360;assert abs((g.pred==g.true_label).mean()-q.accuracy)<1e-10;assert abs(f1_score(g.true_label,g.pred,average='macro')-q.macro_f1)<1e-10;assert g.linf.max()<=.150001;checks+=1
for q in d.itertuples():
 g=dr[(dr.seed==q.seed)&(dr.method==q.method)&(dr.attack.isin(['clean',q.attack]))];assert abs(roc_auc_score(g.is_attack,g.score)-q.auroc)<1e-10;checks+=1
for q in a.itertuples():
 g=ar[(ar.seed==q.seed)&(ar.method==q.method)];assert abs(f1_score(g.true_attack,g.pred_attack,average='macro')-q.macro_f1)<1e-10;checks+=1
(R/'audit.json').write_text(json.dumps({'assertions_groups_passed':checks,'diagnostic_rows':len(raw),'detector_rows':len(dr),'attribution_rows':len(ar),'scope':'Nonclinical digits only'},indent=2))
fig,ax=plt.subplots(figsize=(9,4));s.pivot(index='method',columns='attack',values='mean_accuracy')[['clean','fgsm','bim','pgd']].mul(100).plot.bar(ax=ax);ax.set_ylabel('Accuracy (%)');ax.set_title('Independent digits benchmark — 3 seeds');ax.set_ylim(0,105);fig.tight_layout();fig.savefig(R/'robustness_comparison.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4));d.groupby(['method','attack']).sensitivity.mean().unstack().mul(100).plot.bar(ax=ax);ax.set_ylabel('Detection sensitivity (%)');ax.set_title('Independent digits benchmark — detector sensitivity');ax.set_ylim(0,100);fig.tight_layout();fig.savefig(R/'detector_comparison.png',dpi=200);plt.close(fig)
print((R/'audit.json').read_text())
