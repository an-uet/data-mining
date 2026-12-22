"""Check that the demo reproduces the archived holdout results image by image.

    python demo/check_parity.py [--limit 20]

Reads artifacts only; writes demo/parity_report.csv. Exit code 1 on any mismatch.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from engine import ALL, ART, CATEGORIES, DEMO, HOLDOUT, ROOT, Detector, to_array


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=0, help='check only N images, spread over categories')
    p.add_argument('--device', default=None)
    args = p.parse_args()

    predictions = pd.read_csv(HOLDOUT / 'holdout_predictions.csv')
    predictions = predictions[predictions.category.isin(CATEGORIES)]
    if args.limit:
        predictions = predictions.sample(n=min(args.limit, len(predictions)), random_state=0)
        predictions = predictions.sort_values('id')
    features = pd.read_csv(ART / 'features.csv').set_index('id')
    shap = pd.read_csv(HOLDOUT / 'holdout_attribution.csv').set_index('id')
    boxes = pd.read_csv(HOLDOUT / 'localization_per_image.csv').set_index('id')

    detector = Detector(args.device)
    rows = []
    for i, r in enumerate(predictions.itertuples(), 1):
        out = detector.inspect(to_array(Image.open(r.path)), r.category)
        old = features.loc[r.id]
        value = np.array([out['features'][k] for k in ALL])
        expected = old[ALL].to_numpy(float)
        rows.append(dict(
            id=r.id, category=r.category,
            score_error=abs(out['score'] - r.EVA_AD),
            features_match=bool(np.allclose(value, expected, rtol=1e-4, atol=1e-6)),
            shap_error=max(abs(out['shap'][k] - shap.loc[r.id, 'shap_' + k]) for k in ALL),
            fixed_box_match=out['fixed_box'] == json.loads(old.box),
            # None if no adaptive box was archived for this image.
            box_match=(out['box'] == json.loads(boxes.loc[r.id, 'adaptive_box'])
                       if r.id in boxes.index and isinstance(boxes.loc[r.id, 'adaptive_box'], str)
                       else None),
            reference_match=Path(out['reference']).resolve() == (ROOT / old.reference).resolve(),
            seconds=out['seconds']))
        if i % 25 == 0 or i == len(predictions):
            print('%d/%d' % (i, len(predictions)), flush=True)

    report = pd.DataFrame(rows)
    report.to_csv(DEMO / 'parity_report.csv', index=False)
    with_box = report.box_match.dropna()
    print('images                  ', len(report))
    print('max score error          %.2e' % report.score_error.max())
    print('max SHAP error           %.2e' % report.shap_error.max())
    print('features match          ', int(report.features_match.sum()))
    print('fixed box match         ', int(report.fixed_box_match.sum()))
    print('adaptive box match       %d of %d archived' % (int(with_box.astype(bool).sum()), len(with_box)))
    print('reference match         ', int(report.reference_match.sum()))
    print('seconds per image        median %.2f, max %.2f' % (report.seconds.median(), report.seconds.max()))
    ok = (report.score_error.max() < 1e-5 and report.shap_error.max() < 1e-4
          and report.features_match.all() and report.fixed_box_match.all()
          and with_box.astype(bool).all() and report.reference_match.all())
    print('PARITY', 'PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
