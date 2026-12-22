# EVA-AD demo

Inspect one image with the locked EVA-AD model and show why it was flagged.

## Setup (once)

```
conda create -n eva_demo --clone mvtec_g08
conda run -n eva_demo pip install streamlit==1.40.1
CUDA_VISIBLE_DEVICES=0 conda run -n eva_demo python demo/build_banks.py
CUDA_VISIBLE_DEVICES=0 conda run -n eva_demo python demo/check_parity.py
```

`build_banks.py` writes about 0.9 GB to `demo/banks/`. `check_parity.py` compares the demo
with the archived holdout scores, features, SHAP values, boxes and references.

Run from the project root. Needs `artifacts/main/`, `datasets/mvtec_full/`, cached
WideResNet50-2 and CLIP weights, and, for the text description only, Ollama with
`qwen3-vl:8b-instruct`.

## Run

```
demo/run_demo.sh
```

The server listens on 127.0.0.1 only. From a laptop:

```
ssh -N -L 8501:127.0.0.1:8501 USER@SERVER
```

then open http://localhost:8501.

After editing the code, stop the server and start it again; a running server may keep the old code.

## Files

| File | Role |
|---|---|
| `engine.py` | image + category -> score, anomaly map, boxes, SHAP, normal reference |
| `explain.py` | reason sentences (contrastive top-3) and the Qwen3-VL call |
| `app.py` | Streamlit page |
| `eval_vlm_prompt.py` | demo prompt variants on the 72 development images of the VLM benchmark |
| `build_banks.py` | memory bank, patch threshold and scale per category |
| `check_parity.py` | reproduction check against `artifacts/main/final_holdout/` |

## Text description: two prompts

The page offers the report's R3 prompt (default) and a shorter demo prompt that sees only the
image, a normal reference and a close-up, without the detector's verdict.
On the 72 development images (36 defective, 36 normal), `eval_vlm_prompt.py`:

| Prompt | Defects seen | Normal called defective | Defect type given | Told the verdict |
|---|---:|---:|---:|---|
| Report V4 (no numbers) | 14/36 | 0/36 | 0 | yes |
| Report R3 | 22/36 | 0/36 | 1 | yes |
| Demo, 3 images (used) | 12/36 | 0/36 | 12 | no |
| Demo, 4 images | 11/36 | 0/36 | 11 | no |
| Demo, 4 images + "flagged" | 12/36 | 1/36 | 12 | partly |

The 12 types named by the 3-image arm: 6 correct, 3 partly, 3 wrong, judged by an AI from the
images, not by a person (`vlm_prompt_eval/named_types_ai_judgement.csv`). One wrong answer
invents a sticker where the component is missing. The demo prompt is not an improvement in
detection by the language model; its gain is short answers and more named types.

## What the demo does not show

- A physical root cause. SHAP explains how the score was computed.
- Reliable defect names. The language model's guess is often wrong.
- Categories outside the 12 of the main experiment.
