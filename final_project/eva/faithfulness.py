"""Controlled region replacement. Evaluates detector sensitivity, not physical causality."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import wilcoxon
from .features import Encoder,Bank,read,ALL

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts'); p.add_argument('--limit',type=int,default=50); a=p.parse_args(); out=Path(a.out); cfg=json.loads((out/'extraction.json').read_text()); enc=Encoder(cfg['mode'],cfg['device']); model=joblib.load(out/'model.joblib'); df=pd.read_csv(out/'test_predictions.csv'); df=df[df.y==1].sample(frac=1,random_state=42).head(a.limit); rng=np.random.default_rng(42); rows=[]
    explanations=out/'explanations.csv'; boxes={}
    if explanations.exists():
        e=pd.read_csv(explanations); import ast
        for r in e[e.arm=='E4'].to_dict('records'):
            try:
                b=ast.literal_eval(r['bbox']); assert len(b)==4; boxes[r['id']]=[int(v) for v in b]
            except (ValueError,TypeError,SyntaxError,AssertionError): pass
    for c,g in df.groupby('category'):
        paths=sorted(p for p in (Path(cfg['data'])/c/'train'/'good').iterdir() if p.suffix.lower() in ['.png','.jpg','.jpeg','.bmp']); np.random.default_rng(42).shuffle(paths); n=max(1,len(paths)//5); bank=Bank(enc,paths[n:],max_patches=cfg['max_patches']); bank.calibrate(paths[:n])
        for r in g.to_dict('records'):
            im=read(r['path']); ref=read(r['reference']); b=boxes.get(r['id'],json.loads(r['box'])); x,y,x2,y2=np.clip(b,0,224); w=x2-x; h=y2-y
            if w<=0 or h<=0: continue
            def score(image):
                f,*_=bank.extract(image,c); return model.predict_proba(pd.DataFrame([f],columns=ALL))[0,1]
            base=score(im); amap=np.load(out/'maps'/f"{r['id']}.npy"); ly,lx=np.unravel_index(amap.argmin(),amap.shape); nx=int(np.clip((lx+.5)*224/amap.shape[1]-w/2,0,224-w)); ny=int(np.clip((ly+.5)*224/amap.shape[0]-h/2,0,224-h)); rx=int(rng.integers(0,225-w)); ry=int(rng.integers(0,225-h)); rec={'id':r['id'],'source':'vlm' if r['id'] in boxes else 'detector','base':base}
            for name,xx,yy in [('explained',x,y),('random',rx,ry),('low_score',nx,ny)]:
                edited=im.copy(); edited[yy:yy+h,xx:xx+w]=ref[yy:yy+h,xx:xx+w]; rec[name]=base-score(edited)
            rows.append(rec)
    table=pd.DataFrame(rows); table.to_csv(out/'faithfulness.csv',index=False); summary={}
    for source,g in table.groupby('source'):
        d=g.explained-g.random; summary[source]={'n':len(g),'mean_difference':float(d.mean()),'wilcoxon_p':float(wilcoxon(d).pvalue) if np.any(d!=0) else 1.0}
    (out/'faithfulness_summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__': main()
