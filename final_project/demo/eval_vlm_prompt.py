"""Try demo VLM prompts on the 72 development images of the report's VLM benchmark.

    python demo/eval_vlm_prompt.py

Development images only, so the prompt is not adjusted on the held-out samples the demo
shows. Answers go to demo/vlm_prompt_eval/; answered images are not asked again.
Arms: three = no reference close-up; four = with it; told = four plus a sentence saying a
detector flagged the area (to see whether that makes the model invent defects).
"""
import argparse
import json

import pandas as pd
from PIL import Image

from engine import ART, DEMO, ROOT, read_json
import explain

OUT = DEMO / 'vlm_prompt_eval'
BENCHMARK = ART / 'explanation_v4_benchmark'
ARMS = {
    'three': dict(reference_close_up=False),
    'four': dict(reference_close_up=True),
    'told': dict(reference_close_up=True,
                 note='\nAn automatic detector flagged this area as a possible defect.'),
}


def samples():
    """The benchmark images, with the region the demo would zoom into."""
    ids = pd.read_csv(BENCHMARK / 'samples.csv').id
    features = pd.read_csv(ART / 'features.csv').set_index('id').loc[ids]
    assert (features.split == 'dev').all()
    probability = pd.read_csv(ART / 'oof_feature_attribution.csv').set_index('id').probability
    adaptive = pd.read_csv(ART / 'explanation_roi_oof.csv').set_index('id').explanation_box
    threshold = read_json(ART / 'detector_config.json')['threshold']
    for i, r in features.iterrows():
        flagged = probability[i] >= threshold
        yield dict(id=int(i), y=int(r.y), category=r.category, defect=r.defect, path=r.path,
                   reference=str(ROOT / r.reference), flagged=bool(flagged),
                   region=json.loads(adaptive[i] if flagged else r.box))


def run(arm):
    path = OUT / (arm + '.jsonl')
    done = {}
    if path.exists():
        done = {z['id']: z for z in map(json.loads, path.read_text().splitlines())}
    for i, s in enumerate(samples(), 1):
        if done.get(s['id'], {}).get('status') == 'ok':
            continue
        row = {k: s[k] for k in ('id', 'y', 'category', 'defect', 'flagged')}
        try:
            out = explain.look(s['category'], Image.open(s['path']).convert('RGB'),
                               Image.open(s['reference']).convert('RGB'), s['region'], **ARMS[arm])
            row.update(status='ok', anomaly=out['answer']['anomaly'],
                       observation=str(out['answer'].get('observation', '')),
                       defect_type=str(out['answer'].get('defect_type', '')),
                       seconds=out['seconds'])
        except Exception as error:  # keep going; errors are counted in the summary
            row.update(status='error', error=str(error))
        done[s['id']] = row
        with path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(arm, i, row['status'], flush=True)
    return pd.DataFrame(done.values())


def metrics(name, t, text, seconds):
    ok = t.status == 'ok'
    said = t.anomaly == True  # noqa: E712  (missing answers count as not anomalous)
    defect, normal = t.y == 1, t.y == 0
    named = ~t.defect_type.fillna('').str.strip().str.lower().isin(['', 'none', 'unclear'])
    return dict(arm=name, n=len(t), errors=int((~ok).sum()),
                accuracy=((ok & (said == defect)).mean()),
                recall=(ok & said)[defect].mean(), specificity=(ok & ~said)[normal].mean(),
                defects_named=int(named[defect].sum()), normals_named=int(named[normal].sum()),
                blur_mentions=int(t[text].fillna('').str.lower()
                                  .str.contains('blur|low-resolution|low resolution').sum()),
                median_seconds=t[seconds].median())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arms', nargs='+', default=list(ARMS), choices=list(ARMS))
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)

    old = pd.read_csv(BENCHMARK / 'explanations.csv')
    rows = [metrics('report ' + arm, old[old.arm == arm], 'visual_explanation', 'latency_seconds')
            for arm in ['V4', 'R3']]
    for arm in args.arms:
        rows.append(metrics('demo ' + arm, run(arm), 'observation', 'seconds'))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / 'summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
