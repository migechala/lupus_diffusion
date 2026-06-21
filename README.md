# Diffusion Counterfactuals for Interpretable Lupus Nephritis Histopathology

## Technical Project Plan and Progress Tracker

Last updated: 2026-06-21

Status legend:

- `[x]` completed and verified
- `[ ]` not started or incomplete
- `BLOCKED` requires data, infrastructure, or a project decision

### Note: These requirements and progress checks are written fully by AI as a test for myself to see if having such an AI PM is useful or not.

## 1. Project objective

Develop a counterfactual explanation system for glomerular histopathology. Given a
glomerulus image `x`, a trained classifier `f`, and a target class `y_target`, the
system should generate an image `x_cf` that:

1. changes the classifier prediction to `y_target`;
2. remains histologically realistic;
3. preserves patient- and specimen-independent tissue structure not relevant to the
   class change;
4. introduces the smallest plausible pathological change;
5. exposes where and how the classifier's decision changes;
6. supports quantitative and expert evaluation rather than relying only on visual
   examples.

The current normal-versus-sclerosed public glomerulus dataset is a prototype used to
validate the complete pipeline before lupus nephritis-specific data is available.
The intended long-term system is:

```text
glomerulus patch
    -> quality control and normalization
    -> pathology classifier
    -> baseline attribution
    -> target-conditioned generative model
    -> constrained counterfactual optimization
    -> realism, minimality, and validity evaluation
    -> pathologist-facing explanation
```

## 2. Current verified baseline

### 2.1 Dataset and split

- [x] Dataset contains 2,340 images: 1,170 normal and 1,170 sclerosed.
- [x] Augmented variants are grouped by specimen/case identity.
- [x] Train/validation/test splitting is group-aware; random image-level splitting is
      prohibited.
- [x] Selected split seed is `197`; split score is `0.0797`.
- [x] Split manifests are stored under
      `data/processed/mendeley_b_grouped/splits/`.

| Split | Images | Groups | Normal | Sclerosed |
|---|---:|---:|---:|---:|
| Train | 1,630 | 31 | 828 | 802 |
| Validation | 319 | 7 | 152 | 167 |
| Test | 391 | 7 | 190 | 201 |

### 2.2 ResNet18 classifier

- [x] Model: torchvision ResNet18 with a two-class output layer.
- [x] Initialization: random; ImageNet pretrained weights were not used.
- [x] Input size: `224 x 224` RGB.
- [x] Batch size: `32`.
- [x] Optimizer: AdamW, learning rate `1e-4`, weight decay `1e-4`.
- [x] Training duration: 20 epochs.
- [x] Best checkpoint selected by validation AUC.
- [x] Final evaluation performed once on the held-out test split.
- [x] CHTC job `8017305` completed with return status `0`.

Test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.9463 |
| Balanced accuracy | 0.9447 |
| F1, sclerosed positive class | 0.9504 |
| ROC AUC | 0.9975 |

Test confusion matrix, with rows as true labels and columns as predictions:

```text
                 predicted normal   predicted sclerosed
true normal              169                  21
true sclerosed             0                 201
```

### 2.3 CHTC workflow

- [x] Job creates a clean virtual environment in Condor scratch space.
- [x] Dataset images and grouped split manifests are transferred with the job.
- [x] CSV image paths can be resolved against a portable transferred image root.
- [x] Output directory is created before environment setup and training.
- [x] PyTorch checkpoints use safe-load-compatible metadata.
- [x] Required outputs are transferred back even when later workflow stages fail.

Verified classifier artifacts:

```text
output/best_model.pt
output/history.csv
output/test_metrics.json
output/confusion_matrix.txt
output/classification_report.txt
```

## 3. Scientific and engineering principles

These constraints apply to all subsequent work.

1. **No specimen leakage.** Every split, selection, cross-validation fold, and
   bootstrap procedure must preserve specimen/case grouping.
2. **Test-set discipline.** The test set is for final evaluation and auditing, not
   model selection or counterfactual hyperparameter tuning.
3. **Separate classifier and generator evaluation.** A classifier flip alone is not
   evidence of a valid pathological counterfactual.
4. **Report image- and group-level results.** Augmented variants create correlated
   observations and can otherwise overstate confidence.
5. **Freeze model versions and preprocessing.** Counterfactual optimization must use
   exactly the normalization, class mapping, and checkpoint used for evaluation.
6. **Preserve provenance.** Every generated image must be traceable to its source
   image, source group, model checkpoints, target class, random seed, and generation
   parameters.
7. **Avoid causal language without evidence.** The output explains the trained
   model's decision boundary; it does not establish biological causality.
8. **Prefer validation-set development.** Thresholds and objective weights are chosen
   on validation groups and locked before test evaluation.

## 4. Milestone 1: classifier audit and prediction manifest

Goal: verify that the baseline is reproducible, calibrated, and suitable as a target
model before building counterfactuals.

### 4.1 Implement deterministic inference

- [ ] Add `src/evaluation/predict_classifier.py`.
- [ ] Load model architecture and preprocessing configuration from the checkpoint.
- [ ] Require explicit checkpoint, split CSV, image root, and output path arguments.
- [ ] Use evaluation transforms only; disable stochastic augmentation.
- [ ] Use `model.eval()` and `torch.inference_mode()`.
- [ ] Preserve dataset row order and identifiers.
- [ ] Assert that class index `0 = normal` and `1 = sclerosed`.
- [ ] Verify that repeated inference produces identical logits within numerical
      tolerance.

Required `test_predictions.csv` schema:

| Column | Meaning |
|---|---|
| `patch_id` | Unique patch identifier |
| `filename` | Source filename |
| `image_path` | Resolved source path |
| `group_id` | Specimen/case group |
| `split` | Dataset split |
| `label` | Integer ground truth |
| `label_name` | Ground-truth class name |
| `logit_normal` | Raw class-0 logit |
| `logit_sclerosed` | Raw class-1 logit |
| `prob_normal` | Softmax probability for normal |
| `prob_sclerosed` | Softmax probability for sclerosed |
| `prediction` | Predicted integer class |
| `prediction_name` | Predicted class name |
| `confidence` | Maximum class probability |
| `margin` | Absolute probability difference |
| `correct` | Boolean correctness flag |

### 4.2 Audit metrics

- [ ] Reproduce current image-level metrics from the prediction manifest.
- [ ] Calculate per-group counts, accuracy, balanced accuracy, sensitivity,
      specificity, F1, and AUC where defined.
- [ ] Aggregate augmented variants per group using both mean probability and majority
      vote; document which method is primary.
- [ ] Calculate 95% confidence intervals with a group-level bootstrap, sampling groups
      rather than images.
- [ ] Add precision-recall AUC because the eventual lupus nephritis classes may be
      imbalanced.
- [ ] Plot ROC and precision-recall curves.
- [ ] Plot probability distributions by true class and specimen group.
- [ ] Produce a reliability diagram and expected calibration error.
- [ ] Fit temperature scaling on validation data only if calibrated probabilities are
      needed for counterfactual stopping criteria.
- [ ] Lock and record any confidence threshold chosen on validation data.

### 4.3 Error and artifact audit

- [ ] Create montages of all 21 normal-to-sclerosed errors.
- [ ] Create montages of the lowest-confidence correct examples in each class.
- [ ] Compare errors by group, stain appearance, crop quality, background proportion,
      and augmentation suffix.
- [ ] Check whether predictions are invariant across rotations/flips derived from the
      same base patch.
- [ ] Check for duplicated pixels or hashes across train, validation, and test splits.
- [ ] Inspect whether class-correlated borders, text, scanner artifacts, or background
      color are present.
- [ ] Record findings in `reports/classifier_audit.md`.

Acceptance criteria:

- Prediction manifest exactly reproduces reported test metrics.
- All test records resolve to existing files and receive one prediction.
- Group-level metrics and confidence intervals are reported.
- No cross-split exact duplicate or group leakage is detected.
- Any systematic artifact is documented before interpretability work continues.

Planned outputs:

```text
output/evaluation/test_predictions.csv
output/evaluation/group_metrics.csv
output/evaluation/metrics_with_ci.json
output/evaluation/roc_curve.png
output/evaluation/pr_curve.png
output/evaluation/reliability_diagram.png
output/evaluation/error_montages/
reports/classifier_audit.md
```

## 5. Milestone 2: Grad-CAM and attribution baselines

Goal: establish a non-generative interpretability baseline and determine whether the
classifier attends to plausible glomerular tissue.

### 5.1 Grad-CAM implementation

- [ ] Add `src/interpretability/generate_gradcam.py`.
- [ ] Use the final convolutional block, `model.layer4[-1]`, as the default target
      layer.
- [ ] Generate maps for the predicted class and, optionally, the opposite class.
- [ ] Backpropagate the selected class logit, not a post-softmax probability.
- [ ] Upsample activation maps to original image resolution.
- [ ] Normalize each map with a documented, numerically stable procedure.
- [ ] Save raw floating-point heatmaps separately from color overlays.
- [ ] Save source images without normalization for review.
- [ ] Avoid hooks that persist across samples or retain computation graphs.
- [ ] Add CPU and CUDA support.

Per-image Grad-CAM outputs:

```text
output/gradcam/<split>/<patch_id>/
    source.png
    heatmap.npy
    heatmap.png
    overlay.png
    metadata.json
```

The metadata must include checkpoint hash, target layer, target class, predicted
probabilities, source group, preprocessing parameters, and code/version identifier.

### 5.2 Sanity checks

- [ ] Perform model-parameter randomization tests; explanations should degrade when
      learned weights are randomized.
- [ ] Perform label randomization or compare against an untrained model.
- [ ] Compare Grad-CAM with at least one gradient baseline such as Integrated
      Gradients or input gradients.
- [ ] Verify that heatmaps do not remain unchanged when the target class changes.
- [ ] Quantify heatmap concentration inside a glomerulus/tissue mask when a suitable
      mask is available.
- [ ] Check robustness under benign flips, rotations, and mild color perturbations.

### 5.3 Review set

- [ ] Review all misclassified test examples.
- [ ] Review high-confidence correct images from both classes.
- [ ] Review low-confidence correct images from both classes.
- [ ] Ensure reviewed images represent distinct groups, not many augmented versions
      of one specimen.
- [ ] Assign qualitative flags: plausible pathology focus, glomerular but nonspecific,
      background/artifact focus, diffuse/uninterpretable.

Acceptance criteria:

- Heatmaps are reproducible for fixed inputs and weights.
- Randomization sanity checks meaningfully alter explanations.
- Most high-confidence correct cases focus on glomerular tissue rather than borders or
  background.
- Failure cases are documented and retained for comparison with counterfactuals.

## 6. Milestone 3: counterfactual seed cohort

Goal: define a fixed, auditable set of source images for model development and final
comparison.

### 6.1 Selection rules

- [ ] Select only correctly classified images for the primary cohort.
- [ ] Select both directions: normal to sclerosed and sclerosed to normal.
- [ ] Use a confidence threshold selected on validation data.
- [ ] Cap the number of images per specimen group.
- [ ] Exclude unreadable, truncated, or artifact-dominated crops after documented QC.
- [ ] Include a secondary difficult cohort of low-margin correct examples.
- [ ] Keep test seeds unavailable during generative-model hyperparameter tuning.

Proposed development cohort:

- 25 high-confidence normal images from distinct or maximally diverse groups.
- 25 high-confidence sclerosed images from distinct or maximally diverse groups.
- 10 low-margin correct images per class.
- Validation groups only during development.

The final test cohort should be selected by the same locked rules without manual
cherry-picking.

Required `counterfactual_seed_manifest.csv` fields:

```text
patch_id, image_path, group_id, split, source_label, source_probability,
target_label, selection_stratum, qc_status, selection_reason
```

## 7. Milestone 4: generative representation baseline

Goal: learn a representation that reconstructs glomeruli faithfully before adding a
classifier-driven counterfactual objective.

### 7.1 Start with an autoencoder baseline

Implement a convolutional autoencoder or variational autoencoder as the fastest test
of reconstruction quality and latent optimization.

- [ ] Define train/validation data loaders using the existing group split.
- [ ] Do not train the generator on test images.
- [ ] Use evaluation-consistent image scaling and document conversions between
      classifier-normalized tensors and display-space RGB.
- [ ] Train at `224 x 224` initially to match the classifier.
- [ ] Save reconstruction examples from fixed validation images every epoch.
- [ ] Track pixel L1, SSIM, LPIPS, and reconstruction classifier consistency.
- [ ] Verify that reconstructed source images retain the classifier's original class.

Recommended initial architecture:

- Encoder with four or five downsampling stages.
- Latent feature map rather than a very small vector, to preserve spatial structure.
- Decoder with residual blocks and upsampling convolutions.
- L1 plus perceptual reconstruction loss; avoid relying only on MSE.
- Optional KL regularization only after deterministic reconstruction is adequate.

Acceptance criteria before latent counterfactual optimization:

- Reconstructions preserve glomerular morphology and staining at review scale.
- At least 90% of correctly classified validation seeds retain their class after
  reconstruction, or the failure is explicitly addressed.
- Reconstruction error is reported by class and specimen group.
- No test data were used for architecture or hyperparameter selection.

### 7.2 Latent counterfactual baseline

For encoder `E`, decoder `G`, source latent `z0 = E(x)`, optimize `z`:

```text
L(z) = lambda_cls * L_target(f(G(z)), y_target)
     + lambda_img * ||G(z) - x||_1
     + lambda_perc * LPIPS(G(z), x)
     + lambda_latent * ||z - z0||_2^2
     + lambda_tv * TV(G(z) - x)
     + lambda_mask * L_outside_glomerulus
```

- [ ] Optimize one term at a time before combining objectives.
- [ ] Select objective weights on validation seeds.
- [ ] Stop at the first iteration satisfying a locked target probability threshold.
- [ ] Save the full optimization trajectory, not only the final successful image.
- [ ] Compare unconstrained pixel optimization against latent optimization.
- [ ] Record failed flips and unstable trajectories.

This baseline determines whether diffusion is necessary and provides a lower-cost
comparison for the final paper.

## 8. Milestone 5: diffusion model

Goal: train or adapt a generative model that better represents realistic glomerular
appearance and supports constrained counterfactual generation.

### 8.1 Architecture decision gate

Evaluate these options in order:

1. **Latent diffusion trained on glomerulus patches.** Preferred if enough training
   data or appropriate augmentation/pretraining is available.
2. **Conditional diffusion with class conditioning.** Useful for bidirectional class
   edits but risks changing more tissue than necessary.
3. **Diffusion autoencoder or inversion-based editing.** Preferred when source
   identity preservation is central.
4. **External histopathology pretrained model.** Consider only after license,
   resolution, stain-domain compatibility, and offline CHTC deployment are verified.

Because 1,630 training images are small for training an unconstrained diffusion model
from scratch, begin with strong augmentation and compact latent-space models. Do not
assume photorealistic samples imply faithful counterfactuals.

### 8.2 Diffusion training plan

- [ ] Define image representation, latent scaling, noise schedule, and prediction
      target (`epsilon`, `v`, or clean sample).
- [ ] Implement an unconditional baseline before class conditioning.
- [ ] Add class conditioning with classifier-free guidance if needed.
- [ ] Use exponential moving average weights for sampling.
- [ ] Save fixed-seed validation samples at regular intervals.
- [ ] Track training loss, sample diversity, nearest-neighbor similarity, and class
      balance.
- [ ] Check memorization by comparing generated images to training images in pixel and
      perceptual feature spaces.
- [ ] Store all training configuration in machine-readable YAML or JSON.

### 8.3 Counterfactual generation strategies

Compare at least two strategies:

#### Strategy A: inversion plus classifier guidance

1. Encode/invert source image into diffusion latent/noise trajectory.
2. Denoise with gradients from the frozen classifier toward the target class.
3. Penalize changes outside a learned or explicit region of interest.
4. Stop at the lowest guidance strength and earliest step that produces a valid flip.

#### Strategy B: source-conditioned editing

1. Condition the denoiser on the source image or latent representation.
2. Supply target class as an explicit condition.
3. Train identity/reconstruction paths to preserve source structure.
4. Control edit magnitude with noise strength and guidance scale.

For both strategies:

- [ ] Freeze classifier weights.
- [ ] Prevent gradients from changing classifier normalization or preprocessing.
- [ ] Sweep edit strength and guidance on validation seeds only.
- [ ] Generate multiple seeds per source to characterize stochastic variation.
- [ ] Retain unsuccessful generations in evaluation denominators.

## 9. Milestone 6: counterfactual evaluation

Counterfactual quality is multi-objective. No single metric is sufficient.

### 9.1 Validity

- Target-class flip rate.
- Target probability after editing.
- Probability-margin change.
- Flip rate under a separately trained holdout classifier, if available.
- Robust flip rate under benign transformations.

### 9.2 Minimality and preservation

- Pixel L1 and L2 distance.
- SSIM and multi-scale SSIM.
- LPIPS or another perceptual distance.
- Fraction of pixels changed above fixed thresholds.
- Change inside versus outside a glomerulus/tissue mask.
- Structural similarity of nuclei, capillary loops, and glomerular boundary when
  segmentation or feature extractors are available.

### 9.3 Realism

- Blinded expert plausibility score.
- Distributional distance in a histopathology feature space.
- Precision/recall for generative models rather than FID alone.
- Nearest-neighbor analysis against training data.
- Artifact rate and failure taxonomy.

### 9.4 Directionality and pathology consistency

- Normal to sclerosed edits should add plausible sclerosis-associated features.
- Sclerosed to normal edits should remove or reduce those features without inventing
  unrelated anatomy.
- Round-trip test: source to target and back should approximately preserve identity.
- Compare change maps with Grad-CAM and pathology annotations; agreement is evidence
  of consistency, not proof of correctness.

### 9.5 Baselines

Required comparisons:

- Grad-CAM or Integrated Gradients attribution only.
- Direct pixel-space adversarial optimization with regularization.
- Autoencoder latent optimization.
- Conditional generative editing without explicit minimality constraints.
- Proposed diffusion counterfactual method.

### 9.6 Statistical analysis

- Use group-level bootstrap confidence intervals.
- Use paired tests because methods operate on the same source images.
- Report both successful-only quality and all-attempt quality; never discard failures.
- Stratify by source class, specimen group, confidence, and difficulty cohort.
- Correct for multiple comparisons when testing many methods or metrics.

## 10. Milestone 7: expert review protocol

Goal: assess whether generated edits are histologically plausible and clinically
meaningful.

- [ ] Define review questions before showing generated results.
- [ ] Randomize and blind method identity.
- [ ] Include unchanged originals, reconstructions, successful counterfactuals,
      unsuccessful outputs, and deliberately degraded controls.
- [ ] Ask reviewers to score realism, preservation, class consistency, localization,
      and artifact severity.
- [ ] Collect free-text reasons for implausible ratings.
- [ ] Measure inter-rater agreement.
- [ ] Obtain required ethics/data-governance approval before using protected clinical
      data or collecting expert judgments, as applicable.

The system must be described as a research explanation tool, not a diagnostic or
treatment recommendation system.

## 11. Lupus nephritis transition plan

The prototype class distinction is not equivalent to lupus nephritis classification.
When disease-specific data becomes available:

- [ ] Define prediction targets with nephropathology expertise: class, lesion,
      activity/chronicity component, or multi-label findings.
- [ ] Record patient, biopsy, slide, glomerulus, stain, center, scanner, and acquisition
      identifiers.
- [ ] Split at the patient level, with external-center testing where possible.
- [ ] Prevent multiple glomeruli from one biopsy crossing splits.
- [ ] Address stain and scanner domain shift.
- [ ] Decide whether PAS, H&E, trichrome, silver, or multimodal stains are modeled
      separately or jointly.
- [ ] Obtain glomerulus masks and lesion annotations for spatial evaluation where
      feasible.
- [ ] Replace binary output with clinically justified labels and explicitly handle
      uncertain or mixed pathology.
- [ ] Re-run all leakage, calibration, interpretability, and counterfactual validation
      protocols.

## 12. Reproducibility and repository structure

Target structure:

```text
configs/
    classifier/
    autoencoder/
    diffusion/
data/
    processed/
docs/
    TECHNICAL_PROJECT_PLAN.md
output/
    evaluation/
    gradcam/
    counterfactuals/
reports/
src/
    data/
    evaluation/
    interpretability/
    models/
    counterfactuals/
submit/
tests/
```

Engineering requirements:

- [ ] Centralize class labels and normalization constants.
- [ ] Use configuration files rather than duplicating hyperparameters in scripts.
- [ ] Record random seeds for Python, NumPy, PyTorch, data loaders, and sampling.
- [ ] Hash model checkpoints and input manifests.
- [ ] Log package versions, CUDA availability, GPU model, and command line.
- [ ] Use atomic writes for manifests and metrics where practical.
- [ ] Add unit tests for path resolution, class mapping, checkpoint loading, metric
      computation, and grouped aggregation.
- [ ] Add small synthetic smoke tests that do not require the full private/local
      dataset.
- [ ] Keep large datasets, environments, and generated samples out of source control.
- [ ] Pin tested package versions for reproducible CHTC execution.
- [ ] Investigate a container or prebuilt environment after the prototype pipeline is
      stable, to avoid reinstalling CUDA dependencies for every job.

## 13. CHTC execution plan

For every training or generation job:

1. Create output directories before failure-prone setup.
2. Use a clean job-local environment or versioned container.
3. Disable user-site imports and clear inherited Python environment variables.
4. Transfer only required code, manifests, images, and checkpoints.
5. Use portable paths inside scratch space.
6. Print package and CUDA diagnostics.
7. Fail immediately on setup errors.
8. Return the original process status.
9. List output files before exit.
10. Transfer a predictable top-level output directory.

Planned Condor workflows:

```text
submit/evaluate_classifier.sh + .sub
submit/generate_gradcam.sh + .sub
submit/train_autoencoder.sh + .sub
submit/generate_latent_counterfactuals.sh + .sub
submit/train_diffusion.sh + .sub
submit/generate_diffusion_counterfactuals.sh + .sub
```

## 14. Immediate implementation backlog

Execute in this order:

1. [ ] Implement deterministic classifier inference and `test_predictions.csv`.
2. [ ] Add group-level metrics and group-bootstrap confidence intervals.
3. [ ] Produce error, confidence, and augmentation-consistency audits.
4. [ ] Implement Grad-CAM with raw heatmaps, overlays, and metadata.
5. [ ] Run Grad-CAM sanity checks and review representative images.
6. [ ] Create the validation-only counterfactual seed manifest.
7. [ ] Train and evaluate the reconstruction autoencoder.
8. [ ] Implement latent-space counterfactual optimization.
9. [ ] Decide diffusion architecture based on reconstruction quality, data scale, and
       latent-baseline limitations.
10. [ ] Train diffusion model and compare counterfactual strategies.
11. [ ] Lock evaluation parameters and run final held-out test comparison.
12. [ ] Prepare blinded expert review and manuscript figures.

## 15. Decision log

Record consequential decisions here so experiments remain interpretable.

| Date | Decision | Rationale |
|---|---|---|
| 2026-06-20 | Use specimen/case-grouped split with seed 197 | Prevent augmented variants and related specimens from leaking across splits |
| 2026-06-20 | Train initial ResNet18 without pretrained weights | Avoid unavailable network/cached ImageNet weights while validating CHTC workflow |
| 2026-06-20 | Use a clean job-local Python environment | Eliminate mixed system and user-site package imports |
| 2026-06-20 | Select best classifier checkpoint by validation AUC | Keep test data out of model selection |
| 2026-06-21 | Audit classifier and establish Grad-CAM baseline before diffusion | Confirm that the target classifier uses plausible image evidence before optimizing against it |
| 2026-06-21 | Begin generative work with an autoencoder latent baseline | Establish reconstruction and minimal-edit baselines before incurring diffusion complexity |

## 16. Risks and mitigation

| Risk | Consequence | Mitigation |
|---|---|---|
| Correlated augmented images inflate precision | Overconfident scientific conclusions | Report group-level metrics and group-bootstrap intervals |
| Classifier uses stain or crop artifacts | Counterfactuals edit artifacts rather than pathology | Error audit, Grad-CAM sanity checks, artifact perturbation tests |
| Small dataset causes generator memorization | Unrealistic generalization and privacy concerns | Compact latent model, nearest-neighbor checks, held-out groups, pretrained model only if justified |
| Classifier-guided edits become adversarial | Prediction flips without plausible pathology | Independent classifier, robustness tests, expert review, realism and minimality constraints |
| Generator changes unrelated tissue | Poor identity preservation | Source conditioning, spatial masks, perceptual/structural losses, round-trip tests |
| Test set influences development | Biased final estimates | Validation-only tuning and locked test protocol |
| CHTC dependency installation changes over time | Non-reproducible jobs | Pin versions, save diagnostics, move to container/versioned environment |
| Prototype task is overgeneralized to lupus nephritis | Invalid clinical claims | Clearly separate prototype from disease-specific validation and repeat patient-level studies |

## 17. Definition of project success

The prototype phase is successful when:

- the grouped classifier evaluation is reproducible and audited;
- attribution baselines pass sanity checks and focus on plausible tissue;
- counterfactuals flip predictions in both directions at a high success rate;
- edits are quantitatively smaller and more realistic than optimization baselines;
- source morphology outside the pathological change is preserved;
- outputs generalize across held-out specimen groups;
- failures and uncertainty are reported explicitly;
- blinded expert review supports pathological plausibility.

The lupus nephritis phase additionally requires patient-level external validation,
clinically meaningful targets, domain-shift analysis, and expert-reviewed disease-
specific counterfactual changes.
