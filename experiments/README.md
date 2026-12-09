# Executed independent benchmark and medical replication tools

**Evidence boundary.** This is a new implementation of the three algorithmic ideas, not the authors' original TensorFlow training code. The original archive has manuscript, figures and bibliography only. The local run used public sklearn digits, NOT Lung CT, mammography or brain MRI. No synthetic medical data are represented as clinical records. The medical loader and runner are supplied for new experiments once the actual author-prepared data are available. They are not verified on the original clinical cohorts.

## Environment and execution
The benchmark was actually executed in a temporary Python venv with installed scientific packages made available via PYTHONPATH (offline runtime; no installation from the internet). Python 3.13.5, PyTorch 2.10.0+cpu, sklearn 1.8.0, numpy 2.3.5; CPU, two Torch threads. Exact versions and data hash are in `results/run_metadata.json`. A portable environment is recreated using `setup_env.sh` (Linux/macOS, CPU wheel support depends on platform) or `setup_env.ps1` (Windows); package installation requires internet or a wheel cache. The original ephemeral venv is not portable and is not bundled. Use Python 3.13 where possible.

```bash
bash setup_env.sh
source .venv/bin/activate
python benchmark.py --seeds 11 23 37 --output results_reproduced
python summarize.py  # analyzes included results/; change R if analyzing a separate rerun
python demo.py --seed 11 --sample 0
```

## Executed protocol
- Fixed disjoint, stratified digit-image split: 1077 training, 360 validation, 360 test. Three independent training seeds (11,23,37), same test cohort. No patient-level or clinical inference. 8x8 inputs, [0,1], two-hidden-layer MLP 64-128-64-10; Adam 0.003, batch 64, L2 optimizer decay 1e-4. Initial target 15 epochs, transfer surrogate 10 rotated-source epochs + 15 fine-tuning epochs, random surrogate 15 epochs. Rotated training-only source is a proxy for transfer (extra pretraining compute is a confound). Clean checkpoints selected by validation clean accuracy; continued models selected by mean clean and BIM validation accuracy. All continued models start from same target and train 10 additional epochs. Equal epochs are not equal computation.
- FGSM, BIM-5 and random-start PGD-10, L-infinity 0.15, step 0.0375 except FGSM. Single random start, no restarts or AutoAttack. Attacks are regenerated against each frozen model. PGD-AT uses 5 steps, equal clean and adversarial loss; TRADES uses 5-step KL inner optimization, beta=6; uniform and weighted AL-RDL-style training use dynamic FGSM/BIM samples, lambda=1, weights=1 or normalized initial validation attack errors + 0.01. This differs from the original reported medical protocol. JSMA and C&W are not executed in this benchmark.
- PD-TDL L1 output disagreement vs random-initialized surrogate, confidence and 3-bit quantization feature squeezing. Thresholds fixed using 95th percentile of clean validation scores; test rates may exceed 5%. Defense-aware stress test on initial target jointly encourages misclassification and low disagreement (single-start, not a certified or exhaustive attack). Not a robustness guarantee.
- Attribution model: standardized surrogate features, multinomial logistic classifier, cosine similarity to 100 training features per class, eta selected from {0,.25,.5,.75,1} by validation macro-F1. Only clean, FGSM and BIM classes, PGD not attributed. Stage-wise results, not full-system clinical routing validation. Model coefficients folded back to original feature scale in saved checkpoint. No held-out attack classification claims for PGD.
- Results saved as per-seed metrics, per-image probabilities and labels, detector scores, thresholds and flags, attribution scores and predictions, 315 training-epoch records, and 30 CPU batch timing repeats per model/seed after five warmups. Batch timing is single-model CPU inference, not clinical edge/cloud latency. Confidence intervals from three seed means quantify variation across initialization on one fixed split, not patient sampling or external validity.

## Data and medical run
See `data/DATA_SOURCES.md`. Obtain datasets and true diagnosis labels via original author manifests. Follow `../supplement/replication_protocol.md` for exact prospective clinical study requirements. For a new CPU adaptation with actual preprocessed images:

```bash
python medical_data.py /path/to/private_manifest.csv /path/to/medical_prepared.npz --size 224
python medical_runner.py /path/to/medical_prepared.npz /path/to/new_medical_results --backbone resnet101 --seeds 11 23 37 --epsilon 0.031372549
```

`medical_runner.py` reuses the independent benchmark algorithm, including its training schedule, attack families and rotation-source surrogate; the ResNet101 option starts from random weights, not the original ImageNet checkpoint. It is a configurable new comparison, not the full prospective clinical replication protocol. It keeps preprocessed images in RAM, uses CPU, and can be expensive. Start with `--backbone compact` for integration testing. It requires real patient-disjoint manifests; no new medical results are claimed. The additional JSMA/C&W, AutoAttack, external patient validation and actual edge/cloud timing remain separate study work.

## Comparison to publications
Dong et al., ACM Computing Surveys (doi:10.1145/3702638) motivates PGD-AT/TRADES standardized comparison; Nuhu et al., IEEE OJ-CS vol. 7 (2026), doi:10.1109/OJCS.2025.3650722, evaluates robustness-guided sample selection on CIFAR/ImageNet; Yinusa and Faezipour, Scientific Reports (2025), uses feature squeezing and adversarial training on brain MRI. Their reported values are external context; no direct numerical superiority is inferred. These papers' original implementations were not rerun; our matched controls implement the method families under a shared digits protocol.

All raw outputs and checkpoints in `results/` were generated by the included executable benchmark. The audit confirms consistency from raw rows. No original medical artifacts are available in this package.
