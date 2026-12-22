# EVA-AD: Evidence-Grounded Visual-Semantic Feature Mining for Explainable Industrial Anomaly Detection

Team G08, NYCU Data Mining final project.

## Overview
EVA-AD aims to make industrial anomaly detection more interpretable by answering three questions: Is the product defective? Where is the anomaly? Why did the model make that decision?

The project combines pretrained visual and semantic encoders (WideResNet50-2 and OpenCLIP) to extract 20 evidence features. An XGBoost classifier predicts whether an image is normal or defective, an adaptive region highlights suspicious areas, and TreeSHAP explains the classifier's decision through signed feature contributions. An optional Qwen3-VL model describes the visual evidence without changing the detector's decision.

## Demo

[![EVA-AD demo video](demo/video/poster.jpg)](https://github.com/user-attachments/assets/4fefc3a9-b8c5-44c2-945d-85e59fa3f386)


## How it works

1. **Patch evidence.** A frozen WideResNet50-2 (layers 2 and 3) is compared with a per-category memory
   bank of 12,000 normal patches (PatchCore-style, random subsampling, not the official PatchCore).
   OpenCLIP ViT-B/32 adds text-prompt scores.
2. **20 features** per image: raw distances, spatial (area, components, concentration), similarity to the
   closest normal image, text-based scores and the disagreement between them.
3. **XGBoost** (100 trees, depth 3) on the 20 features. The threshold, 0.584, is the largest one with
   recall of at least 95% on out-of-fold development predictions.
4. **TreeSHAP** gives each feature's signed contribution. The demo shows the three that matter most
   (one pushing toward "defect", one toward "normal" if there is one).
5. **Optional text.** A local Qwen3-VL (8B, through Ollama) describes the image. It never changes the
   verdict, and the app checks the numbers it quotes against the real SHAP values.

## Results

Held-out test set: 282 images, 12 MVTec AD categories (207 defective, 75 normal), evaluated after the
model and threshold were locked (`artifacts/main/final_holdout/LOCK.json`).

| AP | AUROC | Recall | False-alarm rate | Defects caught | False alarms |
|---:|---:|---:|---:|---:|---:|
| 0.993 | 0.983 | 96.6% | 10.7% | 200 / 207 | 8 / 75 |


## Repository

| Path | Content |
|---|---|
| `eva/` | `features.py` (encoder, memory bank, 20 features), `run.py` (extract and evaluate), `reason_v3.py` and `reason_v4.py` (language-model explanations and the number check), `faithfulness_v2.py`, `synthetic.py` |
| `experiments/` | One script per reported experiment. Each writes under `artifacts/main/`; its log is in `logs/` under the same name |
| `demo/` | Streamlit demo, its README, and `video/` (the demo video and the script that records it) |
| `semantic_dashboard/` | Streamlit tool for blind human rating of explanations |
| `precomputed/`, `README_REV3.md` | Rev3 supplementary analyses and how to run them |
| `tests/` | Unit tests |
| `artifacts/` | Outputs of the experiments. Only the small result tables are in git (`artifacts/main/final_holdout/` CSV, JSON and figures, plus `features.csv`, `detector_config.json`, `extraction.json`). Model files, feature maps and the other runs are not; rerun the scripts to regenerate them |
| `datasets/` | MVTec AD images. Not included (see Setup) |

## Setup

The experiments ran in a conda environment with Python 3.8 and a CUDA GPU.

```
pip install -r requirements-gpu.txt      # torch, torchvision, open_clip, plus requirements.txt
python -m pytest -q                      # needs pytest
```

MVTec AD is not included. Download it from https://www.mvtec.com/company/research/datasets/mvtec-ad
and follow its license. The scripts read it from `datasets/mvtec_full/<category>/`.

## Run the demo

```
conda create -n eva_demo --clone <your environment>
conda run -n eva_demo pip install streamlit==1.40.1
conda run -n eva_demo python demo/build_banks.py       # about 0.9 GB, once
demo/run_demo.sh                                       # http://127.0.0.1:8501
```

The page needs `artifacts/main/`, `datasets/mvtec_full/` and, only for the text description, Ollama
with `qwen3-vl:8b-instruct`. Details, SSH tunnel and a reproduction check are in
[`demo/README.md`](demo/README.md).

## Reproduce the experiments

```
python -m eva.run extract --data datasets/mvtec_full --out artifacts/main --mode deep --device cuda
python experiments/final_holdout_evaluation.py prepare --out artifacts/main    # fit and lock
python experiments/final_holdout_evaluation.py evaluate --out artifacts/main   # score the holdout
```

The settings of the reported run are in `artifacts/main/extraction.json`. The other scripts in
`experiments/` (ablations, localization, faithfulness, language-model benchmark, Rev3 analyses) are run
from the project root. A bug in the failure-figure code was fixed after the holdout run without
repeating inference; see `artifacts/main/final_holdout/RECOVERY.json`.

## Related work

- PatchCore: https://arxiv.org/abs/2106.08265
- WinCLIP: https://arxiv.org/abs/2303.14814
- AnomalyGPT: https://github.com/CASIA-LMC-Lab/AnomalyGPT
- AI-Visual-Inspector: https://github.com/AliAbdien/AI-Visual-Inspector
- MMAD: https://github.com/jam-cc/MMAD
