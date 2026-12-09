"""Reproduce arithmetic from the reported tables and Fig. 3, 5, 6.
No model training or new patient data. All inputs transcribed from the supplied manuscript.
"""
from decimal import Decimal as D, ROUND_HALF_UP
from statistics import mean
import json
from pathlib import Path

DATA = {
 'Lung CT': dict(clean='97.23', before=['45.37','11.23','4.90','1.70'], after=['97.1','96.8','96.5','96.2'], detection=['97.56','96.36','97.34'], attribution=['98.08','98.35','94.96','97.78','98.79'], rdr=['96.14','95.69','95.08','94.63'], matrix=[[36,4,0,0,0],[6,32,2,0,0],[0,1,33,6,0],[0,0,4,32,4],[0,0,0,2,38]]),
 'Breast Mammogram': dict(clean='98.23', before=['55.37','12.23','5.70','2.10'], after=['98.2','97.9','97.4','97.0'], detection=['98.67','97.89','96.78'], attribution=['98.67','97.61','89.82','96.10','94.67'], rdr=['97.06','96.59','96.14','95.71'], matrix=[[36,4,0,0,0],[8,25,7,0,0],[0,7,29,4,0],[0,0,7,28,5],[0,0,0,10,30]]),
 'Brain MRI': dict(clean='98.88', before=['33.37','10.23','4.30','1.50'], after=['96.8','96.3','96.1','96.0'], detection=['96.54','93.56','94.91'], attribution=['99.12','79.15','85.35','94.98','92.12'], rdr=['92.88','92.14','91.58','90.82'], matrix=None)
}
WORKLOAD={'Proposed':D('5618.73'),'Centralized CNN':D('13547.91'),'Ensemble':D('50872.99'),'Autoencoder':D('30396.53'),'Adversarial training':D('20759.49')}
def fmt(x): return str(D(x).quantize(D('0.01'),rounding=ROUND_HALF_UP))
def avg(values): return mean(map(D,values))
def div(a,b): return D(a)/D(b)
results={}
for name,d in DATA.items():
 before,after=map(avg,(d['before'],d['after'])); _,p,r=map(D,d['detection'])
 z=dict(mean_undefended_pct=fmt(before),mean_recovered_pct=fmt(after),mean_recovery_gain_pp=fmt(after-before),worst_reported_recovered_pct=fmt(min(map(D,d['after']))),recovery_by_attack_pp=[fmt(D(a)-D(b)) for a,b in zip(d['after'],d['before'])],binary_f1_from_reported_precision_recall_pct=fmt(2*p*r/(p+r)),attribution_five_class_mean_pct=fmt(avg(d['attribution'])),attribution_four_attack_mean_pct=fmt(avg(d['attribution'][1:])),mean_rdr_pct=fmt(avg(d['rdr'])))
 m=d['matrix']
 if m:
  n=sum(map(sum,m)); col=[sum(row[j] for row in m) for j in range(5)]; rows=list(map(sum,m)); attacks=sum(rows[1:]); z.update(matrix_n=n,matrix_accuracy_pct=fmt(100*div(sum(m[j][j] for j in range(5)),n)),matrix_macro_f1_pct=fmt(100*mean(div(2*m[j][j],rows[j]+col[j]) for j in range(5))),matrix_exact_attack_recall_pct=fmt(100*div(sum(m[j][j] for j in range(1,5)),attacks)),matrix_collapsed_attack_sensitivity_pct=fmt(100*(1-div(sum(m[j][0] for j in range(1,5)),attacks))),matrix_normal_specificity_pct=fmt(100*div(m[0][0],rows[0])))
 results[name]=z
results['workload_model']={name:{'duration_ms':str(t),'throughput_equivalent_samples_per_s':fmt(D(1000000)/t),'time_reduction_vs_baseline_pct':fmt(100*(1-WORKLOAD['Proposed']/t)),'proposed_relative_throughput':fmt(t/WORKLOAD['Proposed'])} for name,t in WORKLOAD.items()}
print(json.dumps(results,indent=2))
