# EVA-AD supplementary Rev3 analyses

Copy experiments/rev3_analysis.py into the existing EVA-AD repository.
Run commands from the repository root with the existing eva-ad environment.

1. python -u experiments/rev3_analysis.py numeric
2. python -u experiments/rev3_analysis.py stats --bootstrap 2000
3. CUDA_VISIBLE_DEVICES=0 python -u experiments/rev3_analysis.py duplicates --device cuda --batch 32
4. python -u experiments/rev3_analysis.py lco --jobs 4
5. python -u experiments/rev3_analysis.py masks --bootstrap 2000

All outputs go to artifacts/main/feedback_rev3/{stage}/. Original artifacts
and locked holdout models are not modified. The code does not call
final_holdout_evaluation.py. Stages can be run independently.

Numeric and stats have been executed on the supplied archive; CSVs included
under precomputed/. Other stages were syntax-checked, not executed on the
actual dataset: original image/mask paths and XGBoost are not available here.

Duplicate screen: same-category cross-role pairs (bank, calibration, dev,
test) and development cross-fold pairs. DCT pHash distance <= 6 OR normalized
OpenCLIP ViT-B/32 cosine >= 0.995, plus exact byte hashes. These are fixed
heuristic screening thresholds. Candidate pairs are not confirmed duplicates.
Review candidate images before any grouping decision. No outcomes used for
threshold selection. --phash-only runs a limited screen without CLIP.
Use cached pretrained weights from original extractor; if not locally cached
and no network access, use --phash-only and disclose that limitation.
The audit does not guarantee absence of near-duplicates or detect cross-category
duplicates.

LCO: 12 held-category outer folds on the 1,133 development rows; grouped 5-fold
inner cross-validation on the remaining categories for each arm's recall-95
threshold. Fixed LR/RF/XGB settings copied from final_holdout_evaluation.py and
oof_models/manifest.json, MI inside each training fold. No hyperparameter search
or re-evaluation of original held-out models. The unseen target category still
has its original normal reference bank and calibration; this is transfer of
supervised evidence fusion with known category-specific normal references,
not zero-shot transfer. Report per-category and category-macro metrics.

Statistics: category-stratified paired bootstrap for macro box IoU on the
archived 207 anomaly predictions, conditional on the fitted model. Wilson
pointwise category recall/FPR intervals. Numeric audit uses existing recorded
permutation confidence intervals. VLM Holm correction still requires the
complete archive of the exact comparisons and paired outcomes (not included
in the uploaded input archive); do not guess them.

Masks: correlation between response area and original-resolution annotated
mask fraction. Development and archived holdout are reported separately as
exploratory / descriptive; no thresholds or model selection are changed.
