"""EVA-AD demo: detect a defect in one image and show why the detector flagged it.

Start with demo/run_demo.sh.
"""
import hashlib
import io
import textwrap
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

import explain
from engine import CATEGORIES, HOLDOUT, Detector, to_array

VIEW = 448
TOWARD_DEFECT, TOWARD_NORMAL = '#ec4647', '#257de0'
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
DEMO_MODE, REPORT_MODE = 'Demo description', 'Report method (R3, with number check)'
CASES = {'Defects caught': (1, 1), 'Normal parts passed': (0, 0),
         'False alarms': (0, 1), 'Missed defects': (1, 0), 'All': None}

st.set_page_config(page_title='EVA-AD demo', layout='wide')


@st.cache_resource(show_spinner='Loading models (first run only)...')
def load_detector():
    return Detector()


@st.cache_data
def load_samples():
    d = pd.read_csv(HOLDOUT / 'holdout_predictions.csv')
    return d[d.category.isin(CATEGORIES)][['id', 'path', 'category', 'defect', 'y', 'EVA_AD_pred']]


def heat_overlay(base, result):
    """Red where patches are farther from normal than the category threshold."""
    heat = cv2.resize(result['amap'].astype('float32'), (VIEW, VIEW), interpolation=cv2.INTER_LINEAR)
    alpha = .65 * np.clip((heat / result['tau'] - .9) / .5, 0, 1)[..., None]
    out = (base * (1 - alpha) + np.array([220, 30, 40]) * alpha).astype(np.uint8)
    # Outline at the threshold. "Unusual area" counts the same thing on the 28x28 patch grid.
    mask = (heat > result['tau']).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    out = np.ascontiguousarray(out)
    cv2.drawContours(out, contours, -1, (150, 10, 20), 1, cv2.LINE_AA)
    return Image.fromarray(out)


def with_box(image, box):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = [v * VIEW / 224 for v in box]
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 0, 0), width=5)
    draw.rectangle([x0 + 1, y0 + 1, x1 - 2, y1 - 2], outline=(255, 221, 0), width=3)
    return image


def crop(image, box):
    w, h = image.size
    x0, y0, x1, y1 = box
    part = image.crop((int(x0 * w / 224), int(y0 * h / 224),
                       int(np.ceil(x1 * w / 224)), int(np.ceil(y1 * h / 224))))
    scale = 320 / max(part.size)
    return part.resize((max(1, int(part.width * scale)), max(1, int(part.height * scale))))


def shap_chart(result):
    top = sorted(result['shap'], key=lambda k: -abs(result['shap'][k]))[:8]
    data = pd.DataFrame([dict(
        feature=explain.FEATURES[k][0], shap=result['shap'][k],
        value=explain.fmt(k, result['features'][k]), meaning=explain.FEATURES[k][1],
        direction='Toward defect' if result['shap'][k] > 0 else 'Toward normal') for k in top])
    low, high = min(0, data.shap.min()), max(0, data.shap.max())
    pad = .18 * max(high - low, .1)
    y = alt.Y('feature:N', sort=data.feature.tolist(), title=None,
              axis=alt.Axis(labelLimit=260, labelColor=INK, domain=False, ticks=False))
    x = alt.X('shap:Q', title='Effect on the detector score (log-odds)',
              scale=alt.Scale(domain=[low - pad, high + pad], nice=False),
              axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED, domain=False,
                            ticks=False, tickCount=6))
    tooltip = [alt.Tooltip('feature:N', title='Feature'),
               alt.Tooltip('meaning:N', title='Measures'),
               alt.Tooltip('value:N', title='This image'),
               alt.Tooltip('shap:Q', title='Effect', format='+.3f')]
    base = alt.Chart(data)
    bars = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        x=x, y=y, tooltip=tooltip,
        color=alt.Color('direction:N', legend=alt.Legend(title=None, orient='top', labelColor=INK),
                        scale=alt.Scale(domain=['Toward defect', 'Toward normal'],
                                        range=[TOWARD_DEFECT, TOWARD_NORMAL])))
    label = dict(x=x, y=y, text=alt.Text('shap:Q', format='+.2f'), tooltip=tooltip)
    right = base.transform_filter('datum.shap >= 0').mark_text(
        align='left', dx=5, color=MUTED).encode(**label)
    left = base.transform_filter('datum.shap < 0').mark_text(
        align='right', dx=-5, color=MUTED).encode(**label)
    zero = alt.Chart(pd.DataFrame({'shap': [0]})).mark_rule(color='#c2c2c2').encode(x=x)
    return (zero + bars + right + left).properties(height=34 * len(data))


def show_why(detector, result):
    st.subheader('Why did the detector decide this?')
    typical = detector.typical_normal.loc[result['category']]
    for r in explain.key_reasons(result, typical):
        arrow = '▲ pushes toward **defect**' if r['direction'] == 'defect' else '▼ pushes toward **normal**'
        st.markdown('- **%s**: %s (typical normal %s image: %s), %s (%+.2f). _%s._' % (
            r['label'], r['value'], result['category'].replace('_', ' '), r['typical'],
            arrow, r['shap'], r['meaning']))
    st.caption('The classifier weighs features together, so comparing one value with the typical '
               'normal one does not always tell which way it pushes.')
    st.altair_chart(shap_chart(result), use_container_width=True, theme=None)
    st.caption('TreeSHAP values of the XGBoost classifier. They explain how the score was '
               'computed, not what physically caused a defect.')
    with st.expander('All 20 features'):
        st.dataframe(pd.DataFrame([dict(
            Feature=explain.FEATURES[k][0], Measures=explain.FEATURES[k][1],
            This_image=explain.fmt(k, result['features'][k]),
            Typical_normal=explain.fmt(k, typical[k]),
            Effect=round(result['shap'][k], 3))
            for k in sorted(result['shap'], key=lambda k: -abs(result['shap'][k]))]),
            hide_index=True, use_container_width=True)


def show_demo_answer(result, out):
    answer = out['answer']
    said = bool(answer['anomaly'])
    st.markdown('**The language model %s** (not verified)' %
                ('sees a possible defect' if said else 'sees no clear defect'))
    # Model output is shown as plain text, not interpreted as markdown.
    st.text(textwrap.fill(str(answer.get('observation') or '-'), 100))
    kind = str(answer.get('defect_type') or '').strip()
    if said and kind.lower() not in ('', 'none', 'unclear'):
        st.text('Guessed defect type (can be wrong): %s' % kind)
    if said != result['flagged']:
        st.warning('This disagrees with the detector. The verdict above comes from the detector.')
    st.caption('Answered in %.1f s.' % out['seconds'])


def show_report_answer(result, out):
    answer = out['answer']
    if bool(answer['anomaly']) != result['flagged']:
        st.warning("The language model's own visual judgement disagrees with the detector.")
    for title, field in [('Visible observation', 'visual_explanation'),
                         ('Reasoning about the detector', 'decision_rationale'),
                         ('Stated uncertainty', 'uncertainty')]:
        st.markdown('**%s** (not verified)' % title)
        st.text(textwrap.fill(str(answer.get(field) or '-'), 110))
    if answer.get('defect_type'):
        st.text('Guessed defect type (often wrong): %s' % answer['defect_type'])
    quoted = [c for c in answer.get('cited_features') or [] if isinstance(c, dict)]
    st.text('Numbers quoted by the model: ' + (', '.join(
        '%s %s' % (explain.FEATURES.get(str(c.get('feature')), (str(c.get('feature')),))[0],
                   c.get('shap_value')) for c in quoted) or 'none'))
    if out['verified']:
        st.info('The quoted numbers match the detector. This does not verify the text above.')
    elif 'check' in out:
        st.warning(explain.number_check_message(out['check'], len(quoted)))
    else:
        st.warning('The quoted numbers could not be verified. Trust the chart, not the text.')
    st.caption('Answered in %.1f s.' % out['seconds'])


def show_vlm(result, image, key):
    st.subheader('What does it look like? (optional)')
    st.caption('A local vision-language model (%s). It can be wrong and never changes the '
               'verdict.' % explain.VLM_MODEL)
    # The report prompt is the default: it hedges, while the demo prompt can say "no defect"
    # outright on an obvious one (see vlm_prompt_eval/).
    mode = st.radio('Prompt', [REPORT_MODE, DEMO_MODE], horizontal=True)
    if mode == DEMO_MODE:
        st.caption('Written for this demo, not part of the report. The model sees the image, a '
                   'normal reference and a close-up, and is not told the verdict. On 72 development '
                   'images it saw a defect in 12 of 36 defective ones and in none of the normal ones.')
    else:
        st.caption('The prompt evaluated in the report. The model is given the verdict, the SHAP '
                   'values and the heatmap, and must quote the numbers.')
    answers = st.session_state.setdefault('vlm', {})
    if st.button('Ask Qwen3-VL'):
        with st.spinner('Asking the model...'):
            try:
                if mode == DEMO_MODE:
                    reference = Image.open(result['reference']).convert('RGB')
                    region = result['box'] if result['flagged'] else result['fixed_box']
                    answers[key, mode] = explain.look(result['category'], image, reference, region)
                else:
                    answers[key, mode] = explain.describe(result, image)
            except (requests.RequestException, ValueError) as error:
                st.error('No description. Check that Ollama is running. Details: %s' % error)
    out = answers.get((key, mode))
    if out:
        (show_demo_answer if mode == DEMO_MODE else show_report_answer)(result, out)


def pick_image():
    """Sidebar. Returns (category, image, sample row or None, key)."""
    st.sidebar.header('Input')
    category = st.sidebar.selectbox('Part category', CATEGORIES)
    source = st.sidebar.radio('Image', ['Test sample', 'Upload'])
    if source == 'Upload':
        up = st.sidebar.file_uploader('Upload an image', type=['png', 'jpg', 'jpeg', 'bmp'])
        st.sidebar.caption('Only the selected category is supported. Photos with a different '
                           'background, lighting or pose than MVTec AD are likely to be flagged.')
        if not up:
            return category, None, None, None
        data = up.getvalue()
        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
        except (OSError, ValueError) as error:
            st.sidebar.error('Cannot read this image: %s' % error)
            return category, None, None, None
        return category, image, None, (category, hashlib.sha1(data).hexdigest())

    samples = load_samples()
    samples = samples[samples.category == category]
    case = st.sidebar.selectbox('Show cases', list(CASES))
    if CASES[case]:
        y, pred = CASES[case]
        samples = samples[(samples.y == y) & (samples.EVA_AD_pred == pred)]
    if samples.empty:
        st.sidebar.info('No such case in this category.')
        return category, None, None, None
    rows = {'%s / %s' % (r.defect, Path(r.path).name): r for r in samples.itertuples()}
    name = st.sidebar.selectbox('Sample (held-out test images)', list(rows))
    row = rows[name]
    show = Image.open(row.path).convert('RGB')
    return category, show, row, (category, row.path)


def main():
    st.title('EVA-AD: is this part defective, and why?')
    category, image, sample, key = pick_image()
    show_mask = st.sidebar.checkbox('Show ground-truth mask', disabled=sample is None)
    if image is None:
        st.info('Choose a test sample or upload an image in the sidebar.')
        return

    results = st.session_state.setdefault('results', {})
    view = image.resize((VIEW, VIEW))
    if key not in results:
        st.image(view, caption='Input image', width=VIEW)
        if not st.button('Inspect', type='primary'):
            return
        with st.spinner('Inspecting...'):
            try:
                results[key] = load_detector().inspect(to_array(image), category)
            except FileNotFoundError as error:
                st.error(str(error))
                return
        st.rerun()
    result, detector = results[key], load_detector()

    text = 'score %.3f, decision threshold %.3f' % (result['score'], result['threshold'])
    if result['flagged']:
        st.error('**DEFECT FLAGGED**: ' + text, icon='❌')
    else:
        st.success('**NO DEFECT FLAGGED**: ' + text, icon='✅')
    if sample is not None:
        truth = 'defective (%s)' % sample.defect if sample.y else 'normal'
        verdict = ('the detector is correct' if bool(sample.y) == result['flagged'] else
                   'false alarm' if result['flagged'] else 'the detector missed it')
        st.caption('Ground truth: %s, so %s.' % (truth, verdict))
    if result['unfamiliar']:
        st.warning('This image is farther from every normal reference than any development image '
                   'of this category. Treat the result as unreliable.')

    reference = Image.open(result['reference']).convert('RGB')
    overlay = heat_overlay(np.asarray(view), result)
    left, middle, right = st.columns(3)
    left.image(view, caption='Input', use_container_width=True)
    middle.image(with_box(overlay, result['box']) if result['flagged'] else overlay,
                 caption='Red, outlined: unlike normal parts.' +
                         (' Yellow box: suspect region.' if result['flagged'] else ''),
                 use_container_width=True)
    right.image(reference.resize((VIEW, VIEW)), caption='Closest normal reference (not aligned)',
                use_container_width=True)

    # Not flagged: the adaptive box of a flat map covers most of the image, so zoom into the
    # fixed 56x56 crop at the response peak, the one the classifier features use.
    region = result['box'] if result['flagged'] else result['fixed_box']
    title = 'Suspect region' if result['flagged'] else 'Highest-response spot (not flagged)'
    st.markdown('**%s, zoomed**' % title)
    a, b, c = st.columns([1, 1, 1])
    a.image(crop(image, region), caption='This image')
    b.image(crop(reference, region), caption='Same position in the normal reference')
    if show_mask and sample is not None:
        if sample.y:
            path = Path(sample.path)
            mask = path.parents[2] / 'ground_truth' / sample.defect / (path.stem + '_mask.png')
            c.image(Image.open(mask).resize((320, 320), Image.NEAREST),
                    caption='Ground-truth defect mask (full image)')
        else:
            c.caption('Normal part: the ground-truth mask is empty.')

    show_why(detector, result)
    show_vlm(result, image, key)
    st.divider()
    st.caption('Scope: 12 MVTec AD categories. The classifier was trained on 1,133 labelled '
               'development images; samples listed here were held out from training.')


main()
