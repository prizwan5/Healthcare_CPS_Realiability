# Executed nonclinical benchmark: result report

This report summarizes actual runs on public handwritten digits. It is not a clinical experiment and does not replace the three original TCIA cohorts. Three independent training seeds share a fixed test split. Values below are mean ± sample SD across seeds.

| Model | Clean | FGSM | BIM | PGD |
|---|---:|---:|---:|---:|
| initial_target | 96.48 ± 0.32% | 18.24 ± 2.16% | 13.80 ± 2.64% | 11.85 ± 2.26% |
| clean_continuation | 96.76 ± 0.42% | 19.81 ± 0.64% | 14.44 ± 1.00% | 12.22 ± 0.83% |
| pgd_at | 96.57 ± 0.42% | 56.39 ± 0.28% | 53.06 ± 0.83% | 51.02 ± 1.43% |
| trades | 95.19 ± 1.12% | 57.78 ± 1.73% | 56.30 ± 1.85% | 55.00 ± 1.73% |
| uniform | 96.57 ± 0.64% | 58.98 ± 1.67% | 54.26 ± 1.85% | 53.43 ± 2.43% |
| weighted | 96.67 ± 0.73% | 58.61 ± 0.83% | 53.61 ± 1.11% | 52.13 ± 0.89% |

PGD attacks were independently regenerated on each frozen model. Weighted AL-RDL does not outperform the uniform or TRADES controls in this benchmark.

| Detector | PGD AUROC | PGD sensitivity | Clean test FPR | Adaptive sensitivity |
|---|---:|---:|---:|---:|
| pd_tdl | 0.866 | 43.15% | 6.20% | 0.00% |
| random_disagreement | 0.829 | 31.39% | 7.13% | 1.85% |
| confidence | 0.816 | 22.13% | 5.65% | 0.83% |
| squeeze | 0.832 | 29.54% | 4.54% | 1.02% |

The adaptive stress test produces zero mean PD-TDL sensitivity; thus ordinary attack detection results do not establish adaptive robustness.

| Attribution | Accuracy | Macro-F1 |
|---|---:|---:|
| confidence_only | 53.02% | 52.06% |
| selected_fusion | 53.18% | 52.69% |
| similarity_only | 34.35% | 27.91% |

The attribution test covers clean, FGSM and BIM only. The OJ-CS robustness article (Nuhu et al., DOI 10.1109/OJCS.2025.3650722) uses different datasets and architectures; Dong et al. (DOI 10.1145/3702638) motivates matched defense comparison; Yinusa and Faezipour use clinical MRI and different defense protocols. Published figures are not head-to-head rankings.

See the seed-level CSVs, audit JSON, checkpoint files and source for full reproducibility. Medical runner and clinical protocol are separate prospective resources.
