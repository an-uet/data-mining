"""Record a captioned walkthrough of the EVA-AD Streamlit demo (headless Chromium, 1440x810, ~1 min).

Needs: pip install playwright && playwright install chromium, the demo running (demo/run_demo.sh),
Ollama with the VLM, and an ffmpeg with libx264. One case only: the transistor sample bent_lead / 007.

  python demo/video/record_demo_video.py --url http://127.0.0.1:8501 --name final --encode out.mp4

The VLM scene is recorded live. If the model takes longer than CUT_OVER seconds, encode() cuts the wait
out of the video and the caption says so, with the real number of seconds. Warm the detector cache with
one Inspect before recording, otherwise the first scene is slower.
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = 'http://127.0.0.1:8501'
VW, VH = 1440, 810
ROOT = Path(__file__).resolve().parent

INIT_JS = r"""
(() => {
  if (window.fxCap) return;
  const css = `
  [data-testid="stStatusWidget"] {visibility:hidden !important}
  #fx-cursor{position:fixed;left:-100px;top:-100px;width:26px;height:26px;margin:-13px 0 0 -13px;border-radius:50%;
    background:rgba(255,214,0,.6);border:3px solid #111;box-shadow:0 0 0 2px #fff;z-index:2147483647;pointer-events:none;transition:transform .08s}
  #fx-cursor.down{transform:scale(.65);background:rgba(255,70,70,.85)}
  #fx-cap{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);max-width:84%;z-index:2147483646;pointer-events:none;
    background:rgba(14,18,26,.93);color:#fff;font:600 24px/1.3 "Source Sans Pro",system-ui,sans-serif;padding:11px 24px;border-radius:11px;
    opacity:0;transition:opacity .35s;text-align:center}
  #fx-card{position:fixed;left:0;top:0;right:0;bottom:0;z-index:2147483645;pointer-events:none;
    background:linear-gradient(135deg,#0f1722,#22395a);color:#fff;display:flex;flex-direction:column;align-items:center;
    justify-content:center;text-align:center;font-family:"Source Sans Pro",system-ui,sans-serif;opacity:0;transition:opacity .6s;padding:0 80px}
  #fx-card .t{font-size:64px;font-weight:700;margin-bottom:16px;letter-spacing:.5px}
  #fx-card .s{font-size:30px;font-weight:400;opacity:.92;margin:6px 0}
  #fx-card .n{font-size:22px;font-weight:400;opacity:.7;margin-top:26px}
  #fx-card .k{font-size:34px;font-weight:600;margin:10px 0}
  `;
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const mk = (id) => { const d = document.createElement('div'); d.id = id; document.body.appendChild(d); return d; };
  const cur = mk('fx-cursor'), cap = mk('fx-cap'), card = mk('fx-card');
  document.addEventListener('mousemove', e => { cur.style.left = e.clientX + 'px'; cur.style.top = e.clientY + 'px'; }, true);
  document.addEventListener('mousedown', () => cur.classList.add('down'), true);
  document.addEventListener('mouseup', () => cur.classList.remove('down'), true);
  window.fxCap = (t) => { if (t) { cap.textContent = t; cap.style.opacity = 1; } else { cap.style.opacity = 0; } };
  window.fxCard = (h) => { if (h) { card.innerHTML = h; card.style.opacity = 1; cur.style.display = 'none'; }
                           else { card.style.opacity = 0; cur.style.display = ''; } };
  window.fxScroller = () => {
    let e = document.querySelector('h1');
    while (e) { const s = getComputedStyle(e);
      if ((s.overflowY === 'auto' || s.overflowY === 'scroll') && e.scrollHeight > e.clientHeight + 5) return e;
      e = e.parentElement; }
    return document.scrollingElement;
  };
  window.fxScrollTo = (y, ms) => new Promise(res => {
    const c = window.fxScroller(), y0 = c.scrollTop, t0 = performance.now();
    const ease = t => t < .5 ? 2*t*t : 1 - Math.pow(-2*t + 2, 2)/2;
    const step = now => { const t = Math.min(1, (now - t0)/ms); c.scrollTop = y0 + (y - y0)*ease(t);
      if (t < 1) requestAnimationFrame(step); else res(c.scrollTop); };
    requestAnimationFrame(step);
  });
})();
"""
SCROLL_TO_EL = """(el, a) => { const c = window.fxScroller(); const cr = c.getBoundingClientRect();
  const r = el.getBoundingClientRect(); return window.fxScrollTo(c.scrollTop + r.top - cr.top - a[0], a[1]); }"""


class Rec:
    def __init__(self, pg):
        self.pg, self.x, self.y, self.t0, self.marks = pg, 720, 380, None, {}

    def mark(self, name):
        self.marks[name] = round(time.time() - self.t0, 2)

    def cap(self, text=''):
        self.pg.evaluate('t => window.fxCap(t)', text)

    def card(self, html=''):
        self.pg.evaluate('h => window.fxCard(h)', html)

    def glide(self, x, y, ms=600):
        n = max(10, int(ms / 16)); x0, y0 = self.x, self.y
        for i in range(1, n + 1):
            t = i / n; e = t * t * (3 - 2 * t)
            self.pg.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            time.sleep(ms / 1000 / n)
        self.x, self.y = x, y

    def click(self, loc, ms=520, after=.5, dx=0, dy=0):
        b = loc.bounding_box()
        self.glide(b['x'] + b['width'] / 2 + dx, b['y'] + b['height'] / 2 + dy, ms)
        time.sleep(.2); self.pg.mouse.down(); time.sleep(.09); self.pg.mouse.up(); time.sleep(after)

    def point(self, loc, ms=700, dx=0, dy=0):
        b = loc.bounding_box()
        self.glide(b['x'] + b['width'] / 2 + dx, b['y'] + b['height'] / 2 + dy, ms)

    def select(self, index, option):
        """Visible click on sidebar selectbox `index`, then on `option`."""
        box = self.pg.locator('[data-testid="stSelectbox"]').nth(index)
        self.click(box.locator('div[data-baseweb="select"]'), after=.5)
        opt = self.pg.get_by_role('option', name=option, exact=True)
        opt.wait_for(timeout=10000)
        self.click(opt, ms=400, after=1.1)

    def quick_select(self, index, option):
        """Same choice without cursor movement (used while the title card hides the page)."""
        box = self.pg.locator('[data-testid="stSelectbox"]').nth(index)
        box.locator('div[data-baseweb="select"]').click()
        self.pg.get_by_role('option', name=option, exact=True).click()
        time.sleep(1.2)

    def scroll_to(self, loc, off=110, ms=1100, after=.4):
        loc.evaluate(SCROLL_TO_EL, [off, ms]); time.sleep(after)

    def scroll_y(self, y, ms=900, after=.3):
        self.pg.evaluate('a => window.fxScrollTo(a[0], a[1])', [y, ms]); time.sleep(after)

    def inspect(self):
        self.click(self.pg.get_by_role('button', name='Inspect'), after=.2)
        self.pg.get_by_text('Why did the detector decide this?').wait_for(timeout=240000)
        time.sleep(.6)


CUT_OVER = 8.0   # cut the model's wait out of the video when it took longer than this many seconds


def encode(marks, out, ffmpeg='ffmpeg'):
    """raw webm -> 1080p mp4: drop the set-up before the title card and, if the model was slow,
    the wait for its answer (the captions say so)."""
    t0, cut_a, cut_b = marks['trim_from'], marks.get('cut_from'), marks.get('cut_to')
    if cut_a is not None and cut_b - cut_a > CUT_OVER:
        segs = [(t0, cut_a), (cut_b + .15, None)]
    else:
        segs = [(t0, None)]
    parts = ['[0:v]trim=start=%.2f%s,setpts=PTS-STARTPTS[v%d]' % (s, ':end=%.2f' % e if e else '', i)
             for i, (s, e) in enumerate(segs)]
    chain = ';'.join(parts) + ';' + ''.join('[v%d]' % i for i in range(len(segs))) + \
        'concat=n=%d:v=1:a=0,scale=1920:1080:flags=lanczos,fps=30[v]' % len(segs)
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', marks['video'],
                    '-filter_complex', chain, '-map', '[v]', '-c:v', 'libx264', '-crf', '18',
                    '-preset', 'medium', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], check=True)


def main():
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default=URL)
    ap.add_argument('--name', default='run')
    ap.add_argument('--encode', default='', help='write the final mp4 here')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    a = ap.parse_args()
    URL = a.url
    raw = ROOT / 'raw' / a.name
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={'width': VW, 'height': VH}, record_video_dir=str(raw),
                            record_video_size={'width': VW, 'height': VH})
        t_start = time.time()
        pg = ctx.new_page()
        pg.goto(URL, timeout=60000)
        pg.get_by_text('Part category').wait_for(timeout=90000)
        pg.evaluate(INIT_JS)
        r = Rec(pg)
        r.t0 = t_start                          # marks are relative to the raw video start
        pg.mouse.move(r.x, r.y)
        # Set-up happens before the title card appears, so it is cut from the video
        r.quick_select(0, 'transistor'); r.quick_select(1, 'Defects caught'); r.quick_select(2, 'bent_lead / 007.png')
        r.card('<div class="t">EVA-AD</div><div class="s">Explainable industrial anomaly detection</div>'
               '<div class="s">Is this part defective, and why?</div>'
               '<div class="n">Walkthrough of the demo · held-out MVTec AD test images</div>')
        time.sleep(1.0)
        r.marks['trim_from'] = round(time.time() - t_start, 2)   # title card fully visible from here
        time.sleep(2.2)
        r.card('')
        time.sleep(.8)

        # ---- Scene 1: a defect that is caught
        r.cap('Pick a held-out test image, then press Inspect')
        time.sleep(1.4)
        r.inspect()
        r.cap('Verdict: DEFECT FLAGGED. Score 0.999, decision threshold 0.584')
        time.sleep(2.6)
        imgs = pg.locator('[data-testid="stImage"]')
        r.cap('Middle: where the part looks unlike normal parts. Right: the closest normal part')
        r.point(imgs.nth(1), ms=600); time.sleep(1.8)
        r.point(imgs.nth(2), ms=600); time.sleep(1.6)
        r.cap('Zoom on the suspect region. The ground-truth mask confirms it is the bent lead')
        r.scroll_to(pg.get_by_text('Suspect region, zoomed'), off=60, ms=900, after=.9)
        r.click(pg.get_by_text('Show ground-truth mask'), ms=500, after=.9)
        time.sleep(2.6)
        r.cap('Why? Signed contributions of 20 evidence features (TreeSHAP)')
        r.scroll_to(pg.get_by_role('heading', name='Why did the detector decide this?'), off=70, ms=1000)
        time.sleep(2.0)
        r.cap('Unusual area: 8.0% of patches vs 0.8% typical. The strongest push toward "defect"')
        r.point(pg.locator('[data-testid="stMarkdownContainer"] li').first, ms=600, dx=-200)
        time.sleep(3.4)
        r.cap('Red bars push toward defect, blue bars toward normal')
        r.point(pg.locator('[data-testid="stVegaLiteChart"]').first, ms=700, dx=-150)
        time.sleep(2.8)

        # ---- Optional VLM description. The wait for the model is cut out of the video by encode().
        r.cap('Optional: a local vision-language model describes the image. It never changes the verdict')
        r.scroll_to(pg.get_by_role('heading', name='What does it look like? (optional)'), off=70, ms=1000)
        time.sleep(2.6)
        r.click(pg.get_by_role('button', name='Ask Qwen3-VL'), after=.2)
        r.mark('vlm_click')
        r.cap('Asking the model...')
        time.sleep(1.4)
        r.marks['cut_from'] = round(time.time() - t_start, 2)
        pg.wait_for_function("document.body.innerText.includes('Answered in') || "
                             "document.body.innerText.includes('No description')", timeout=1200000)
        r.marks['cut_to'] = round(time.time() - t_start, 2)
        body = pg.inner_text('body')
        if 'No description' in body:
            raise RuntimeError('The VLM call failed; check that Ollama is running')
        took = float(re.search(r'Answered in ([\d.]+) s', body).group(1))
        r.marks['vlm_seconds'] = took
        waited = r.marks['cut_to'] - r.marks['cut_from'] > CUT_OVER
        r.cap(('Waiting cut from the video. The model took %.0f s here' if waited else 'The model took %.0f s') % took)
        r.scroll_to(pg.get_by_text('Visible observation'), off=80, ms=900)
        time.sleep(4.2)
        r.cap('Its text can be wrong and is not verified. The detector decides, never the model')
        time.sleep(5.5)

        # ---- Closing card (one case only, kept short; the failure counts are on the card)
        r.cap('')
        r.card('<div class="t">Held-out test set</div>'
               '<div class="s">282 images · 12 MVTec AD categories</div>'
               '<div class="k">AP 0.993 · AUROC 0.983</div>'
               '<div class="k">Recall 96.6% · False-alarm rate 10.7%</div>'
               '<div class="s">200 of 207 defects caught · 8 false alarms in 75 normal parts</div>'
               '<div class="n">Explanations show how the score was computed, not what physically caused the defect.</div>')
        time.sleep(5.0)
        r.marks['end'] = round(time.time() - t_start, 2)
        ctx.close()
        r.marks['video'] = str(next(raw.glob('*.webm')))
        (ROOT / ('marks_%s.json' % a.name)).write_text(json.dumps(r.marks, indent=1))
        print(json.dumps(r.marks, indent=1))
        b.close()
    if a.encode:
        encode(r.marks, a.encode, a.ffmpeg)


if __name__ == '__main__':
    main()
