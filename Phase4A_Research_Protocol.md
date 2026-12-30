# LightPestFormer — Phase 4A research protocol and cached ablations

**20 December 2026 | Draft protocol for author approval; not yet a preregistration**

## 1. Decision and evidence

Proceed with research development, not manuscript resubmission or a claim of methodological superiority. Phase 3C retained 15,577 validation images (29 exclusions) and 15,847 historical test images (33 exclusions) after decoded-pixel duplicate filtering; near-duplicate and cross-source independence remain unresolved. Phase 3E locked 9,268/3,033/3,276 fit/tune/internal-holdout images, with all 204 taxa represented and all 32 smoke images in fit. The holdout yielded 2,557 correct global predictions (78.05%), 2,386 crop-with-fallback (72.83%), 2,566 learned direct-correctness (78.33%), and 2,573 recognition-gain predictions (78.54%). Recognition gain corrected 27 and corrupted 11 relative to global; +0.488 percentage points, exploratory paired 95% bootstrap interval +0.122 to +0.855. Improvement over direct correctness was +0.214 pp, interval 0.000 to +0.427. The original validation set selected the old classifier checkpoint. The historical test is not independent new evidence.

For global correctness G and candidate correctness A, the target A−G is −1 (corruption), 0 (neutral), +1 (correction). Expected signed gain P(correction)−P(corruption) is mathematically identical to P(A=1)−P(G=1) conditional on the same information. Three-outcome estimation can differ in modelling, but the formula alone does not establish novelty. Investigate explicit outcome-distribution modelling, calibrated corruption-control, and robustness to localization perturbations.

## 2. Completed local development ablations

Used the verified Phase 3E cached probabilities, partition fingerprint and geometry. Restricted all analysis to 9,268 fit and 3,033 previously reused tuning rows. No new GPU inference, old holdout analysis or test classification. Three stratified cross-fitting folds (seed 42) on fit; train routing models only on spatially reduced crops, choose margin by pooled out-of-fold fit accuracy from [0, .01, .025, .05, .1, .2, .5, 1] with conservative ties, refit on fit and evaluate the reused tune. Logistic C=1, unweighted, fold-local standardization; Ridge alpha=1 for direct signed-target comparator. No valid or full-frame crop always uses global. These are post-pilot development diagnostics, not independent confirmation; group-controlled folds are not currently available. The original Phase 3E tune-selected margin (.025) is not reused for these variants.

| Method | OOF margin | Reused tune accuracy | Gain vs global (pp) | Corrected | Corrupted | Non-global routes |
|---|---:|---:|---:|---:|---:|---:|
| Three outcomes, all features | 0.050 | 79.459% | +0.462 | 20 | 6 | 40 |
| Remove detector confidence + geometry | 0.025 | 79.426% | +0.429 | 19 | 6 | 43 |
| Remove probability uncertainty features | 0.100 | 79.492% | +0.495 | 21 | 6 | 39 |
| Remove disagreement features | 1.000 | 78.998% | +0.000 | 0 | 0 | 0 |
| Detector confidence + geometry only | 1.000 | 78.998% | +0.000 | 0 | 0 | 0 |
| Probability uncertainty only | 0.050 | 79.591% | +0.593 | 28 | 10 | 61 |
| Direct signed-target Ridge, all features | 0.010 | 79.459% | +0.462 | 20 | 6 | 703 |
| Direct correctness logistic, all features | 0.025 | 79.327% | +0.330 | 16 | 6 | 223 |
| Global only | — | 78.998% | +0.000 | 0 | 0 | 0 |
| Crop with fallback | — | 74.250% | -4.748 | 65 | 209 | 1721 |
| Equal fusion | — | 79.591% | +0.593 | 47 | 29 | 1721 |
| Maximum classifier confidence | — | 79.591% | +0.593 | 45 | 27 | 709 |

**Interpretation:** geometry/confidence alone selected no intervention, as did removal of disagreement. Uncertainty-only gained 0.593 pp, tied with equal fusion and maximum confidence. The full proposed feature set has not shown consistent accuracy advantage on reused tune. Full three-outcome and signed Ridge have the same 79.459% accuracy and correction/corruption counts but 40 vs 703 non-global routes (routing behaviour, NOT computation saving because views were already computed). Full gain reduces corruptions vs equal fusion but makes fewer corrections. Focus independent research on reliable corruption control and robustness. The accompanying ablation package contains reproducible code, exact CSV, source hash and software versions.

## 3. Phase 4A next execution: CPU candidate audit

Run the supplied near-duplicate notebook on the same INSECT204-preprocessed Kaggle dataset, CPU, internet off. Scan all 104,632 original images (including previously excluded rows) to measure original and Phase 3C-retained overlap. Old test images are read solely for integrity fingerprints, never classified or used to tune. Source CSV SHA-256 and ordered image-byte digests must match Phase 3C.

- Candidate retrieval: 64-bit dHash and DCT pHash (63 informative AC bits), radius <= 4 on either. Five disjoint bit blocks guarantee any hash-radius pair shares a block; enumerate block candidates and check exact Hamming distance. No silent bucket skipping. Caps 250 million matrix comparisons and 250,000 distinct pairs; explicit incomplete status at a cap. This is a conservative engineering threshold, not a true duplicate decision rule.
- Exact decoded RGB equality is marked exact; other pairs are unreviewed candidates. Candidate components may contain false chain links. Review retained cross-split and label-conflict pairs first. The first 250 enter the review queue; all pairs are saved, first 24 have contact sheets if generated. Mark confirmed duplicate, different image, or uncertain, record reviewer and rationale. Do not delete or relabel solely on hash distance. Inspect chain links; conflicting labels require author adjudication.
- Complete hash search does not guarantee all real duplicates are found: large crops, rotations, background/source/subject changes can evade detection. Follow up with fixed embedding nearest-neighbour retrieval across classes and datasets, confidence-calibrated manual review of candidates, and raw-source/specimen identifiers. Quarantine uncertain groups or keep defensibly related rows together. Document remaining limitations. If search reaches a cap, partial counts are lower bounds; do not infer independence.
- Approve confirmed group decisions and independently audit final group-disjoint manifests before training. Do not change historical results retroactively.

## 4. Phase 4B — Independent-data gate

**Unconfirmed resources:** native-resolution INSECT204, IP102 access/labels/provenance and bounding-box annotation subset, GPU budget. The existing INSECT204 prepared images are 224x224 centre crops; they cannot prove native-resolution localization. The existing AgroPest-12 detector uses 12 broad categories; verify detector-training provenance and overlap with both recognition datasets.

1. Inventory original dataset versions, licensing, source identifiers, dimensions, official splits, species labels and detector annotations. Preserve raw files and derive crops without overwriting inputs. Audit overlap across datasets, including detector training sources.
2. Freeze confirmed and conservatively grouped/quarantined uncertain duplicates; groups wholly within partitions. Preserve official membership when possible; document corrected group split separately when official splits contain leakage. Enforce class support and audit group disjointness.
3. INSECT204 is historically inspected: report a group-controlled historical re-evaluation only. Resplitting inspected data does not create an untouched benchmark. Seek external untouched IP102 or a genuinely new collection, audit cross-source overlap, and lock its final test. Train IP102 classifiers on its own taxonomy; do not apply a 204-class checkpoint directly to 102-class labels without a validated mapping.
4. Separate group-level backbone training, checkpoint-selection validation, routing fit/calibration, routing selection validation, and locked final test. If official development split must be subdivided, an illustrative development allocation is 70/10/10/10, subject to group/class support and official split constraints; final allocation requires author approval. Use group and class counts, group IDs, seeds, preprocessing/versions and manifest hashes recorded before fitting. No final test samples for threshold, hyperparameter, feature, checkpoint or early-stopping choices.
5. If no truly untouched external data are available, disclose that the evaluation remains historical. Do not claim independent confirmation.

## 5. Phase 4C — Methodological strengthening (proposed, not completed)

**Candidate principle:** perturbation-aware correction/corruption distribution with constrained routing. Estimate separate correction and corruption probabilities. Choose alternative if expected benefit is adequate and estimated corruption risk meets a tune-selected threshold. An example score is q(correction)−λ q(corruption); λ=1 is the expected-gain baseline. For risk-sensitive analysis use declared λ settings (e.g., 1,2,4) and risk coverage thresholds selected only on independent routing development data. Compare at comparable intervention/coverage, with calibration and cost, not just accuracy. If the full method does not reliably improve risk/coverage or accuracy, do not claim it is novel or superior.

- Fit and compare on permitted development data only: nominal crop; predeclared center shifts ±10%, ±20% of box extent, box-scale multipliers 0.8,1.0,1.2, clipping to boundary and minimum valid crop size/fallback. These are illustrative locked-design candidates, not empirically validated perturbation magnitudes. Train perturbation-aware outcome estimator on paired image/view correctness outcomes, keeping views from the same image in the same group. Any stability features needing additional views need matched multi-view average/ensemble comparators and reported latency. Test fixed perturbation levels on untouched groups separately from nominal. Resample the source group, not individual perturbed views. On independently annotated detection subset, assess localization and optionally ground-truth-box oracle (nondeployable diagnostic).
- Full ablation: remove detector/geometry, uncertainty, disagreement, and stability descriptors; compare three outcomes vs direct correctness logistic and signed Ridge; correction-only vs corruption-aware, nominal vs perturbation-aware, no constraint vs constrained routing. Match feature availability, model/selection budgets, candidate actions, and training rows. Compare global, crop/fallback, equal fusion, tuned fixed fusion, max confidence, detector confidence, direct correctness and signed regression. Use separate calibration predictions or cross-fitting for probability calibration; compare multiclass Brier/NLL, estimated vs observed correction/corruption, intervention fractions and risk–coverage curves.
- Primary endpoints to lock before evaluation: top-1 gain over global and tune-selected strongest conventional comparator, plus specified corruption-control target. Secondary macro-F1, balanced accuracy, per-class support, cost, and robustness. Preselect comparator on routing tune only; report all results, not cherry-picked rows. Do not choose methods using the old Phase 3E holdout or new sealed test. Recheck current related literature before claiming novelty—neither this distribution nor the risk score alone guarantees it.

## 6. Phase 4D — Multi-backbone and repeated training

Proposed classifiers: EfficientNet-B2 (historical continuity), ResNet-50, MobileNetV3-Large. Seeds 42, 123, 2026; each is an actual independent training run, not a repeated evaluation or bootstrap. Minimum 3x3 = 9 classifier trainings per dataset; 18 if both INSECT204 and IP102 are feasible. First run a one-seed feasibility benchmark after data audit and lock, then complete every seed without cherry-picking. If budget precludes this, disclose and do not describe single runs as repeated training.

- Same group-locked data per dataset, class map, standardized classifier input-resolution policy, train augmentations, loss/head convention, ImageNet initialization where available, schedule, optimizer, epoch budget, tuning budget and checkpoint selection metric. Choose actual hyperparameters on development and freeze in versioned config prior to locked test. Document model/weight versions, params/FLOPs, run time, software versions and checkpoint hashes; where architecture-specific pretraining differs record it. Raw image detector inputs preserved.
- Fixed auditable detector across backbone comparisons, with no final-test group training overlap and no test threshold tuning. This isolates classifier sensitivity conditional on detector. Retrain detector if training overlap cannot be excluded; repeat detector seeds if claiming detector-training robustness. Do not count backbone seeds as detector seeds. Report detector coverage/full-frame/no detection.
- For each backbone/seed fit routing on separate calibration predictions, tune on disjoint router selection, freeze before test. If claiming transfer across backbones, add a held-out-backbone routing experiment (trained on others, separate reporting).
- Report all per-seed metrics and mean ± SD, paired method differences on same groups, top-1/macro-F1/balanced accuracy, corrections, corruptions and net gain, per-class support, routing fractions, calibration/cost/robustness. Record device, batch, image size, warm-up and cost protocol; routing fraction is not compute savings when both views are already computed. Group-level paired bootstrap intervals and seed-level SD reported separately; repeated predictions on the same images are dependent. Identify exploratory multiplicity; predeclare primary comparison and inference plan before locked test.
- Prospective success conditions: consistent positive gains vs global and conventional reference across untouched groups, backbones and seeds; credible corruption control at comparable intervention coverage, no unexplained adverse macro-F1/class effects, practical cost tradeoff. Lock quantitative effect/risk criteria on development in agreement with the author. Negative results remain reportable; redesign or reject method if gains fail to generalize, not by changing test.

## 7. Editor-response gates

| Editorial concern | Required evidence |
|---|---|
| Merely combines known models | Correction/corruption and perturbation/risk-control method compared with mathematically related baselines, verified novelty review |
| Single classification backbone | Three matched backbones |
| Single configuration training run | Three independent training seeds per backbone |
| Broader significance | Group-audited independent dataset, crop robustness, class/quality/cost/calibration analysis |

**Next:** run CPU near-duplicate notebook and upload output, then review and approve candidate decisions, compare raw/source access and estimate GPU budget. Do not train additional backbones before data protocol approval. No independent test or manuscript resubmission before the locked study. Model choices, seed numbers, hash radius, perturbation levels, endpoints and illustrative split allocation are assistant-proposed protocol choices subject to author approval, not results from work not yet performed.
