"""Turn a detector result into readable reasons, and ask the local VLM for a description."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from engine import ALL  # also puts the project root on sys.path
from eva import reason_v3, reason_v4

VLM_MODEL = 'qwen3-vl:8b-instruct'
# Local only: the image never leaves this machine.
OLLAMA_URL = 'http://127.0.0.1:11434'

# name -> (label, what it measures, value format)
FEATURES = {
    'visual_max': ('Strongest local difference', 'Largest distance between an image patch and normal patches', 'num'),
    'semantic_score': ('Text-based defect score', 'CLIP: closer to "defective" prompts than to "normal" prompts', 'num'),
    'normal_similarity': ('Similarity to "normal" text', 'CLIP similarity to prompts describing a normal part', 'num'),
    'anomaly_similarity': ('Similarity to "defective" text', 'CLIP similarity to prompts describing a damaged part', 'num'),
    'mean': ('Average patch difference', 'Mean distance to normal patches over the whole image', 'num'),
    'std': ('Variation of patch differences', 'Standard deviation of the patch distances', 'num'),
    'p95': ('High-end patch difference', '95th percentile of the patch distances', 'num'),
    'top5': ('Top 5% patch difference', 'Mean of the 5% most different patches', 'num'),
    'area': ('Unusual area', 'Share of patches above the normal threshold', 'pct'),
    'entropy': ('Spread of the response', '1 means the difference is spread evenly over the image', 'num'),
    'components': ('Separate unusual regions', 'Number of connected regions above the threshold', 'int'),
    'largest': ('Concentration in one region', 'Share of the unusual area that lies in the largest region', 'pct'),
    'nearest': ('Distance to closest normal image', 'CLIP distance to the most similar normal reference', 'num'),
    'topk': ('Distance to 5 closest normal images', 'Mean CLIP distance to the five most similar references', 'num'),
    'local_distance': ('Suspect crop vs. reference crop', 'CLIP distance between the same crop of both images', 'num'),
    'local_global_ratio': ('Local vs. overall difference', 'Crop difference relative to whole-image difference', 'num'),
    'margin': ('Defect-minus-normal text gap', '"Defective" similarity minus "normal" similarity', 'num'),
    'prompt_variance': ('Disagreement between prompts', 'Variance between the two prompt pairs', 'num'),
    'roi_gap': ('Crop looks worse than whole image', 'Text-based score of the crop minus that of the image', 'num'),
    'disagreement': ('Visual vs. text disagreement', 'Gap between the visual and the text-based score', 'num'),
}
assert set(FEATURES) == set(ALL)


def fmt(name, value):
    kind = FEATURES[name][2]
    if kind == 'pct':
        return '%.1f%%' % (100 * value)
    if kind == 'int':
        return '%d' % round(value)
    return '%.3g' % value


def _as_row(result):
    row = dict(result['features'])
    row.update({'shap_' + k: v for k, v in result['shap'].items()})
    return row


def key_reasons(result, typical):
    """Three reasons chosen by the report's contrastive rule (eva.reason_v4, arm R3):
    strongest push toward defect, strongest toward normal, then largest remaining."""
    reasons = []
    chosen = reason_v4.evidence(_as_row(result), 'R3')
    for e in sorted(chosen, key=lambda e: -abs(e['shap_log_odds'])):  # main reason first
        name, shap = e['feature'], e['shap_log_odds']
        reasons.append(dict(
            name=name, label=FEATURES[name][0], meaning=FEATURES[name][1], shap=shap,
            value=fmt(name, result['features'][name]), typical=fmt(name, typical[name]),
            direction='defect' if shap > 0 else 'normal'))
    return reasons


# Prompt written for the demo, not one evaluated in the report. The model is not told the
# detector's verdict, so it has no verdict to agree with.
DEMO_PROMPT = """You are inspecting a {category} from a factory line.
Image 1: the item to check.
Image 2: a normal item of the same type.
Image 3: a close-up of one area of image 1.
{extra}The two items are not aligned, so content can be shifted or rotated between them.
Question: does the close-up of the item to check show a physical defect that a normal item would not have (for example something broken, bent, cracked, cut, scratched, stained, contaminated, missing, misplaced, deformed or misprinted)? Differences in position, rotation or lighting are not defects. The area may well be normal, so do not invent a defect.
Answer in JSON: {{"anomaly": true or false, "observation": "one or two short plain sentences saying what you see in the close-up, without mentioning image numbers", "defect_type": "2 to 4 words, or none, or unclear"}}"""
REFERENCE_CLOSE_UP = 'Image 4: the same position in image 2.\n'


def close_up_box(region, pad=1.4, smallest=64):
    """Square around a region with some context around it, in 224x224 coordinates."""
    x0, y0, x1, y1 = region
    side = min(224, max(smallest, pad * max(x1 - x0, y1 - y0)))
    left = min(max(0, (x0 + x1 - side) / 2), 224 - side)
    top = min(max(0, (y0 + y1 - side) / 2), 224 - side)
    return [left, top, left + side, top + side]


def _close_up(image, box):
    w, h = image.size
    x0, y0, x1, y1 = box
    part = image.crop((round(x0 * w / 224), round(y0 * h / 224),
                       round(x1 * w / 224), round(y1 * h / 224)))
    return np.asarray(part.resize((448, 448), Image.BICUBIC))


def _whole(image):
    image = image.copy()
    image.thumbnail((672, 672))
    return np.asarray(image)


def look(category, image, reference, region, reference_close_up=False, note=''):
    """Ask what is visible in one area. image, reference: PIL RGB; region: xyxy in 224x224."""
    box = close_up_box(region)
    images = [_whole(image), _whole(reference), _close_up(image, box)]
    if reference_close_up:
        images.append(_close_up(reference, box))
    prompt = DEMO_PROMPT.format(category=category.replace('_', ' '),
                                extra=REFERENCE_CLOSE_UP if reference_close_up else '') + note
    with tempfile.TemporaryDirectory() as tmp:
        args = SimpleNamespace(model=VLM_MODEL, url=OLLAMA_URL, out=tmp, run_name='vlm')
        answer, seconds = reason_v3.generate(args, prompt, images)
    return dict(answer=answer, seconds=seconds)


def describe(result, image):
    """Run the R3 prompt of the VLM benchmark on one image. image: PIL RGB."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'maps').mkdir()
        np.save(tmp / 'maps' / '0.npy', result['amap'])
        image.convert('RGB').save(tmp / 'query.png')
        row = dict(_as_row(result), id=0, category=result['category'], path=str(tmp / 'query.png'),
                   reference=result['reference'], box=result['fixed_box'],
                   explanation_box=result['box'], probability=result['score'],
                   threshold=result['threshold'])
        prompt, images, supplied, _ = reason_v4.build(row, 'R3', tmp, result['threshold'])
        args = SimpleNamespace(model=VLM_MODEL, url=OLLAMA_URL, out=str(tmp), run_name='vlm')
        answer, seconds = reason_v3.generate(args, prompt, images)
    check = reason_v4.verify(row, answer.get('cited_features', []), supplied)
    return dict(answer=answer, seconds=seconds, verified=check['verified'], check=check)


def number_check_message(check, quoted):
    """Why the quoted numbers failed the check. `check`: reason_v4.verify output, `quoted`: how many
    citations the model gave. Tells a wrong number apart from a missing one: the check passes only
    when exactly the 3 supplied features are quoted with the right sign and value."""
    got = round(check['expected_coverage'] * 3)
    all_right = all(check[k] == 1 for k in ('citation_precision', 'sign_accuracy', 'value_accuracy'))
    if quoted == 0:
        return 'The model quoted none of the 3 numbers it was given. Trust the chart, not the text.'
    if not all_right:
        return 'Some quoted numbers do NOT match the detector. Trust the chart, not the text.'
    if got < 3:
        return ('The numbers it quoted match the detector, but it quoted only %d of the 3 required ones, '
                'so the check is incomplete. Trust the chart, not the text.' % got)
    return ('The numbers it quoted match the detector, but it gave more than the 3 required ones, '
            'so the strict check failed. Trust the chart, not the text.')
