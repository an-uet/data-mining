"""Development-only evidence-grounded explanation ablation."""

import argparse
import base64
import json
import io
import time

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

from PIL import Image
from .features import read, ALL


PILOT = ["bottle", "carpet", "hazelnut"]

ARMS = ["E0", "E1", "E2", "E3", "E3b", "E4"]


def encode(im):
    b = io.BytesIO()
    Image.fromarray(im.astype(np.uint8)).save(
        b, format="PNG"
    )
    return base64.b64encode(
        b.getvalue()
    ).decode()


def parse_box(box):

    if isinstance(box, str):
        box = json.loads(box)

    if not isinstance(box, list) or len(box) != 4:
        return []

    try:
        box = [
            int(round(float(v))) for v in box
        ]
    except (TypeError, ValueError, OverflowError):
        return []

    box = np.clip(box, 0, 224).tolist()

    if box[2] <= box[0] or box[3] <= box[1]:
        return []

    return box


def iou(a, b):

    if len(a) != 4 or len(b) != 4:
        return 0.0

    w = max(
        0, min(a[2], b[2]) - max(a[0], b[0])
    )

    h = max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )

    inter = w * h

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    return inter / max(
        1, area_a + area_b - inter
    )


def gt_box(mask):

    if not isinstance(mask, str):
        return []

    if not Path(mask).is_file():
        return []

    m = np.asarray(
        Image.open(mask).convert("L").resize(
            (224, 224),
            Image.Resampling.NEAREST
        )
    )

    yy, xx = np.where(m > 0)

    if len(xx) == 0:
        return []

    return [
        int(xx.min()),
        int(yy.min()),
        int(xx.max() + 1),
        int(yy.max() + 1)
    ]


def sample_data(out, per_class):

    df = pd.read_csv(out / "features.csv")

    df = df[
        (df["split"] == "dev") &
        (~df["category"].isin(PILOT))
    ].copy()

    attr = pd.read_csv(
        out / "oof_feature_attribution.csv"
    )

    cols = [
        "id", "probability", "fold", "base_value"
    ] + [
        "shap_" + k for k in ALL
    ]

    df = df.merge(
        attr[cols],
        on="id",
        how="inner",
        validate="one_to_one"
    )

    samples = []

    for _, group in df.groupby(
        ["category", "y"]
    ):

        samples.append(
            group.sample(
                n=min(per_class, len(group)),
                random_state=42
            )
        )

    return pd.concat(samples).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)


def visual_evidence(r, out):

    im = read(r["path"])
    ref = read(r["reference"])

    box = parse_box(r["box"])

    if not box:
        raise ValueError("Invalid detector ROI")

    x, y, x2, y2 = box

    roi = im[y:y2, x:x2]

    amap = np.load(
        out / "maps" / f'{r["id"]}.npy'
    )

    heat = cv2.resize(
        amap.astype(np.float32),
        (224, 224)
    )

    heat = np.clip(
        255 * heat / max(float(heat.max()), 1e-8),
        0, 255
    ).astype(np.uint8)

    overlay = cv2.addWeighted(
        im, 0.65,
        cv2.applyColorMap(
            heat, cv2.COLORMAP_JET
        )[..., ::-1],
        0.35,
        0
    )

    return im, ref, roi, overlay


def numeric_evidence(r):

    return {
        "classifier_score": round(
            float(r["probability"]), 6
        ),
        "feature_values": {
            k: round(float(r[k]), 6)
            for k in ALL
        }
    }


def shap_evidence(r):

    contributions = [
        {
            "feature": k,
            "value": round(float(r[k]), 6),
            "shap_log_odds": float(r["shap_" + k])
        }
        for k in ALL
    ]

    contributions.sort(
        key=lambda d: abs(d["shap_log_odds"]),
        reverse=True
    )

    for item in contributions:
        item["shap_log_odds"] = round(
            item["shap_log_odds"], 6
        )

    return contributions


def build_prompt(arm, r, im, ref, roi, overlay):

    images = [im]
    extra = []

    if arm in ["E1", "E3", "E3b", "E4"]:

        images.extend([overlay, roi])

        extra.append(
            "Image 2: detector heatmap overlay. "
            "Image 3: detector candidate ROI. "
            "These are model-generated hypotheses, "
            "not ground truth."
        )

    if arm in ["E2", "E3", "E3b", "E4"]:

        images.append(ref)

        extra.append(
            f"Image {len(images)}: a retrieved "
            "normal reference product."
        )

    if arm in ["E3b", "E4"]:

        extra.append(
            "Numerical detector evidence: " +
            json.dumps(numeric_evidence(r))
        )

    if arm == "E4":

        extra.append(
            "Per-image classifier attributions. "
            "Positive SHAP values increase anomaly "
            "log-odds relative to the model baseline; "
            "negative values decrease them. "
            "They are not physical causal evidence. "
            + json.dumps(shap_evidence(r))
        )

    prompt = f"""
You are an industrial visual inspection assistant.

Inspect the first image of a {r["category"]}.

{" ".join(extra)}

Return one JSON object with these fields:

anomaly: boolean
defect_type: string
bbox: four integer xyxy coordinates in the
      first image using a 224 by 224 coordinate
      system, or an empty list
visual_explanation: string
decision_rationale: string
cited_features: list of objects, each with
                feature and direction
uncertainty: string

Rules:
- Do not invent visually unsupported defects.
- Do not infer physical manufacturing root causes.
- Distinguish visual observations from detector evidence.
- Detector evidence may be incorrect.
- For cited_features, direction must be
  "positive" or "negative" if attribution is supplied.
- If no attribution is supplied, do not invent one.
- If classifier evidence is unavailable, state that
  its decision rationale cannot be determined.
- When no defect is visible, return an empty bbox.
- If uncertain, state uncertainty explicitly.
"""


    if arm == "E4":
        prompt += """
Additional attribution requirements:

Explain visual observations separately from
the classifier decision.

Identify exactly the three supplied features
with the largest absolute SHAP contributions.

Include them in cited_features.

Each citation must contain:
feature, direction, and shap_value.

Use direction "increase" for positive SHAP
and "decrease" for negative SHAP.

Positive SHAP increases anomaly log-odds.
Negative SHAP decreases anomaly log-odds.

Do not infer contribution direction from
feature names or raw feature values.

Explain the dominant signed contributions
in decision_rationale.

Do not invent feature names or SHAP values.

If visual and classifier evidence disagree,
explicitly acknowledge the disagreement.
"""

    return prompt, images



def generate(args, prompt, images):

    payload = {
        "model": args.model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [encode(i) for i in images]
        }],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 8192,
            "num_predict": 2048
        }
    }

    start = time.time()

    response = requests.post(
        args.url.rstrip("/") + "/api/chat",
        json=payload,
        timeout=600
    )

    response.raise_for_status()

    raw = response.json()

    debug_dir = Path(args.out) / args.run_name / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    debug_file = debug_dir / f"response_{time.time_ns()}.json"

    debug_file.write_text(
        json.dumps(raw, indent=2)
    )

    message = raw.get("message", {})
    content = message.get("content", "").strip()
    thinking = message.get("thinking", "") or ""

    print(
        "Response diagnostics:",
        "content_length=", len(content),
        "thinking_length=", len(thinking),
        "done_reason=", raw.get("done_reason"),
        "eval_count=", raw.get("eval_count"),
        flush=True
    )

    if not content:
        raise ValueError(
            f"Empty VLM response. See {debug_file}"
        )

    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("```", 1)[0].strip()

    result = json.loads(content)

    if not isinstance(result.get("anomaly"), bool):
        raise ValueError("Invalid anomaly field")

    return result, time.time() - start


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--out", default="artifacts/main")
    p.add_argument("--model", default="qwen3-vl:8b")
    p.add_argument("--url", default="http://localhost:11434")
    p.add_argument("--per-class", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--run-name", default="explanation_pilot")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)

    args = p.parse_args()

    out = Path(args.out)
    exp = out / args.run_name
    exp.mkdir(parents=True, exist_ok=True)

    df = sample_data(out, args.per_class)

    if args.limit > 0:
        df = df.head(args.limit)

    print("Samples:", len(df), flush=True)
    print("Arms:", args.arms, flush=True)
    print("Model:", args.model, flush=True)

    # Lock settings for safe resumption.
    config = {
        "model": args.model,
        "per_class": args.per_class,
        "limit": args.limit,
        "arms": args.arms,
        "sample_ids": df["id"].astype(int).tolist()
    }

    cfg_path = exp / "config.json"

    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != config:
            raise ValueError(
                "Run configuration changed. "
                "Use a new --run-name."
            )

    cfg_path.write_text(json.dumps(config, indent=2))

    df[["id", "path", "category", "y", "fold"]].to_csv(
        exp / "samples.csv",
        index=False
    )

    result_path = exp / "explanations.jsonl"

    results = {}

    if result_path.exists():

        for line in result_path.read_text().splitlines():

            rec = json.loads(line)

            results[(rec["id"], rec["arm"])] = rec

    for r in df.to_dict("records"):

        im, ref, roi, overlay = visual_evidence(r, out)

        target_box = gt_box(r.get("mask"))

        for arm in args.arms:

            key = (int(r["id"]), arm)

            if key in results and results[key]["status"] == "ok":
                continue

            rec = {
                "id": int(r["id"]),
                "category": r["category"],
                "path": r["path"],
                "y": int(r["y"]),
                "defect": r["defect"],
                "arm": arm,
                "model": args.model,
                "fold": int(r["fold"]),
                "classifier_score": float(r["probability"])
            }

            try:

                prompt, images = build_prompt(
                    arm, r, im, ref, roi, overlay
                )

                v, latency = generate(
                    args, prompt, images
                )

                bbox = parse_box(v.get("bbox", []))

                rec.update({
                    "status": "ok",
                    "anomaly": v["anomaly"],
                    "defect_type": v.get("defect_type", ""),
                    "bbox": bbox,
                    "visual_explanation": v.get(
                        "visual_explanation", ""
                    ),
                    "decision_rationale": v.get(
                        "decision_rationale", ""
                    ),
                    "cited_features": v.get(
                        "cited_features", []
                    ),
                    "uncertainty": v.get("uncertainty", ""),
                    "correct": int(
                        v["anomaly"] == bool(r["y"])
                    ),
                    "bbox_iou": (
                        iou(bbox, target_box)
                        if int(r["y"]) == 1
                        and target_box else None
                    ),
                    "latency_seconds": latency
                })

            except Exception as e:

                rec.update({
                    "status": "error",
                    "error": str(e),
                    "correct": 0
                })

            results[key] = rec

            with result_path.open("a") as f:
                f.write(
                    json.dumps(rec, ensure_ascii=False)
                    + "\n"
                )

            print(
                r["id"],
                r["category"],
                arm,
                rec["status"],
                "correct:", rec.get("correct"),
                "iou:", rec.get("bbox_iou"),
                "seconds:", rec.get("latency_seconds"),
                "error:", rec.get("error", ""),
                flush=True
            )

    table = pd.DataFrame(
        list(results.values())
    )

    table.to_csv(
        exp / "explanations.csv",
        index=False
    )

    for c in [
        "bbox_iou", "latency_seconds",
        "anomaly", "defect_type",
        "visual_explanation", "decision_rationale",
        "cited_features"
    ]:
        if c not in table:
            table[c] = np.nan

    summary = table.groupby("arm").agg(
        n=("id", "size"),
        accuracy=("correct", "mean"),
        mean_bbox_iou=("bbox_iou", "mean"),
        latency=("latency_seconds", "mean"),
        errors=("status", lambda x: (x != "ok").sum())
    )

    summary.to_csv(
        exp / "explanation_summary.csv"
    )

    # Blind arm identities for manual review.
    review = table[
        [
            "id", "path", "category", "arm",
            "y", "defect", "bbox",
            "defect_type", "visual_explanation",
            "decision_rationale", "cited_features"
        ]
    ].copy() if "bbox" in table else table.copy()

    review = review.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    review.insert(
        0, "review_id", np.arange(len(review))
    )

    review[["review_id", "id", "arm"]].to_csv(
        exp / "review_key.csv",
        index=False
    )

    review = review.drop(
        columns=["arm"], errors="ignore"
    )

    review["type_correct"] = ""
    review["grounded"] = ""
    review["unsupported_claim"] = ""

    review.to_csv(
        exp / "human_review.csv",
        index=False
    )

    print("\n=== EXPLANATION SUMMARY ===")
    print(summary)


if __name__ == "__main__":
    main()
