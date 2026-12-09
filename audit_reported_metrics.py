"""Arithmetic checks from the supplied manuscript and Figure 3, not model training."""
from statistics import mean
rows = [
 ('Lung CT',96.36,97.34,95.89,[98.08,98.35,94.96,97.78,98.79]),
 ('Breast Mammogram',97.89,96.78,98.10,[98.67,97.61,89.82,96.10,94.67]),
 ('Brain MRI',93.56,94.91,97.00,[99.12,79.15,85.35,94.98,92.12]),
]
for name,p,r,old,cls in rows:
 print(f'{name}: reported F1={old:.2f}; binary F1 from P,R={2*p*r/(p+r):.2f}; five-class mean={mean(cls):.2f}; four-attack mean={mean(cls[1:]):.2f}')
matrices = {'Lung CT':[[36,4,0,0,0],[6,32,2,0,0],[0,1,33,6,0],[0,0,4,32,4],[0,0,0,2,38]], 'Breast Mammogram':[[36,4,0,0,0],[8,25,7,0,0],[0,7,29,4,0],[0,0,7,28,5],[0,0,0,10,30]]}
for name,m in matrices.items():
 n=sum(map(sum,m)); correct=sum(row[i] for i,row in enumerate(m)); print(f'{name}: Figure 3 {correct}/{n} = {100*correct/n:.2f}%')
for name,times in [('Lung CT',[18.80,18.90,18.30,18.50]),('Breast Mammogram',[19.80,19.90,19.30,19.50])]:
 print(f'{name} N=5: Min/Q1/Median/Max={times}; ordered={times==sorted(times)}')
T=5618.73; base=13547.91
print(f'Workload: {1000/(T/1000):.2f} samples/s; {T/1000:.2f} ms/sample throughput equivalent; time reduction={100*(base-T)/base:.2f}%; throughput ratio={base/T:.2f}')
