"""Development-only region replacement; detector sensitivity, not physical causality."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import cv2
import joblib
from PIL import Image
from .features import Encoder, Bank, read, ALL


def box(value):
    b = json.loads(value) if isinstance(value, str) else value
    assert len(b) == 4 and all(float(v).is_integer() for v in b), b
    x,y,X,Y = map(int,b)
    assert 0 <= x < X <= 224 and 0 <= y < Y <= 224, b
    return x,y,X,Y


def controls(b, amap, rng, n):
    x,y,X,Y = b; w,h = X-x,Y-y
    # All possible integer translations, excluding overlap with target when possible.
    yy,xx = np.mgrid[:225-h,:225-w]
    overlap = np.maximum(0,np.minimum(xx+w,X)-np.maximum(xx,x))*np.maximum(0,np.minimum(yy+h,Y)-np.maximum(yy,y))
    eligible = overlap == 0
    eligible[y,x] = False
    # Do not silently relax non-overlap: very large ROIs may have no valid control.
    indices = np.flatnonzero(eligible)
    if not len(indices): return [], None
    m = cv2.resize(amap.astype(np.float64),(224,224),interpolation=cv2.INTER_LINEAR)
    s = cv2.integral(m)
    sums = s[yy+h,xx+w]-s[yy,xx+w]-s[yy+h,xx]+s[yy,xx]
    low = indices[np.argmin(sums.ravel()[indices])]
    def convert(i):
        a,b = int(xx.ravel()[i]),int(yy.ravel()[i]); return (a,b,a+w,b+h)
    return [convert(i) for i in rng.choice(indices,min(n,len(indices)),replace=False)],convert(low)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='artifacts/main'); p.add_argument('--run-name',required=True)
    p.add_argument('--per-category',type=int,default=10); p.add_argument('--categories',nargs='+')
    p.add_argument('--random-controls',type=int,default=5); p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--device',default='cuda'); p.add_argument('--n-bootstrap',type=int,default=2000)
    a=p.parse_args(); assert min(a.per_category,a.random_controls,a.n_bootstrap)>0
    root=Path(a.out); out=root/a.run_name
    if out.exists(): raise SystemExit('Run directory already exists; use a new --run-name (no silent overwrite).')
    cfg=json.loads((root/'extraction.json').read_text()); det=json.loads((root/'detector_config.json').read_text())
    fm=json.loads((root/'oof_models/manifest.json').read_text()); assert fm['features']==ALL
    assert det['roi_method']=='relative_0.7_all'
    f=pd.read_csv(root/'features.csv'); att=pd.read_csv(root/'oof_feature_attribution.csv'); roi=pd.read_csv(root/'explanation_roi_oof.csv')
    f=f[(f.split=='dev') & (~f.category.isin(det['excluded_categories'])) & (f.y==1)].copy()
    f=f.merge(att[['id','fold','probability']],on='id',validate='one_to_one')
    f=f.merge(roi[['id','fold','method','explanation_box']].rename(columns={'fold':'roi_fold'}),on='id',validate='one_to_one',how='left')
    assert f.explanation_box.notna().all() and (f.fold==f.roi_fold).all() and (f.method==det['roi_method']).all()
    if a.categories:
        assert set(a.categories)<=set(f.category); f=f[f.category.isin(a.categories)]
    samples=[]
    for c,g in f.groupby('category'):
        assert len(g)>=a.per_category,(c,len(g))
        samples.append(g.sort_values('id').sample(n=a.per_category,random_state=a.seed))
    df=pd.concat(samples).sort_values(['category','id']); out.mkdir(parents=True)
    df[['id','category','defect','fold','probability','box','explanation_box']].to_csv(out/'samples.csv',index=False)
    (out/'config.json').write_text(json.dumps({'args':vars(a),'detector':det,'extraction':cfg,'input_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['features.csv','oof_feature_attribution.csv','explanation_roi_oof.csv','oof_models/manifest.json']}},indent=2))
    models={i:joblib.load(root/'oof_models'/f'fold_{i}.joblib') for i in range(5)}
    enc=Encoder(cfg['mode'],a.device); rows=[]; audits=[]; skips=[]
    for c,g in df.groupby('category'):
        paths=sorted(p for p in (Path(cfg['data'])/c/'train'/'good').iterdir() if p.suffix.lower() in ['.png','.jpg','.jpeg','.bmp'])
        np.random.default_rng(42).shuffle(paths); n=max(1,len(paths)//5); assert len(paths)>n
        bank=Bank(enc,paths[n:],max_patches=cfg['max_patches']); bank.calibrate(paths[:n]); print('Bank ready:',c,flush=True)
        # Audit all selected originals in this category before its interventions.
        originals=[]
        for r in g.to_dict('records'):
            im=read(r['path']); ref=read(r['reference']); model=models[int(r['fold'])]
            def predict(features):
                z=np.array([[features[k] for k in ALL]],dtype=float)
                return float(model.predict_proba(z)[0,1]),float(model.predict(z,output_margin=True)[0])
            feat,amap,b,refpath=bank.extract(im,c); prob,margin=predict(feat)
            cached=np.load(root/'maps'/f"{r['id']}.npy")
            assert amap.shape==cached.shape
            v=np.array([feat[k] for k in ALL]); old=np.array([r[k] for k in ALL],dtype=float)
            record={'id':r['id'],'category':c,'prob_error':abs(prob-r['probability']),'map_max_error':float(np.max(np.abs(amap-cached))),'feature_max_error':float(np.max(np.abs(v-old))),'features_match':bool(np.allclose(v,old,rtol=1e-4,atol=1e-6)),'reference_match':Path(refpath).resolve()==Path(r['reference']).resolve(),'box_match':box(b)==box(r['box'])}
            audits.append(record); pd.DataFrame(audits).to_csv(out/'reconstruction.csv',index=False)
            if not (record['prob_error']<1e-5 and np.allclose(amap,cached,rtol=1e-4,atol=1e-6) and record['features_match'] and record['reference_match'] and record['box_match']):
                raise RuntimeError('Original reconstruction failed: '+str(record))
            originals.append((r,im,ref,cached,prob,margin))
        for r,im,ref,amap,prob,margin in originals:
            model=models[int(r['fold'])]; rng=np.random.default_rng(np.random.SeedSequence([a.seed,int(r['id'])]))
            for kind,b in [('fixed',box(r['box'])),('adaptive',box(r['explanation_box']))]:
                random,low=controls(b,amap,rng,a.random_controls)
                if not random: skips.append({'id':r['id'],'category':c,'roi':kind,'reason':'no nonoverlapping matched-size control'})
                arms=[('target',b)]+[('random',v) for v in random]+([('low',low)] if low is not None else [])
                for j,(arm,bb) in enumerate(arms):
                    x,y,X,Y=bb; edited=im.copy(); edited[y:Y,x:X]=ref[y:Y,x:X]
                    feat,*_=bank.extract(edited,c); z=np.array([[feat[k] for k in ALL]],dtype=float)
                    pp=float(model.predict_proba(z)[0,1]); mm=float(model.predict(z,output_margin=True)[0]); t=det['threshold']
                    rows.append({'id':r['id'],'category':c,'defect':r['defect'],'fold':r['fold'],'roi':kind,'arm':arm,'rep':j,'box':json.dumps(bb),'area_fraction':(X-x)*(Y-y)/224**2,'pixel_change_mae':float(np.abs(im[y:Y,x:X].astype(float)-edited[y:Y,x:X]).mean()),'base_probability':prob,'edited_probability':pp,'base_margin':margin,'edited_margin':mm,'delta_probability':prob-pp,'delta_margin':margin-mm,'base_positive':prob>=t,'flip':prob>=t and pp<t})
                    if a.per_category==1 and arm in ('target','low') or a.per_category==1 and j==1:
                        d=out/'debug'; d.mkdir(exist_ok=True); Image.fromarray(im).save(d/f"{r['id']}_original.png"); Image.fromarray(ref).save(d/f"{r['id']}_reference.png"); Image.fromarray(edited).save(d/f"{r['id']}_{kind}_{arm}_{j}.png")
            pd.DataFrame(rows).to_csv(out/'interventions.csv',index=False)
            print('Completed:',r['id'],c,flush=True)
    pd.DataFrame(skips,columns=['id','category','roi','reason']).to_csv(out/'missing_controls.csv',index=False)
    tab=pd.DataFrame(rows); summary=[]; pairs=[]
    for kind,g in tab.groupby('roi'):
        for control in ['random','low']:
            target=g[g.arm=='target'].set_index('id'); ctrl=g[g.arm==control].groupby('id')[['delta_margin','delta_probability','flip']].mean()
            q=target.join(ctrl,how='inner',rsuffix='_control').reset_index()
            if not len(q): continue
            q['contrast_margin']=q.delta_margin-q.delta_margin_control; q['contrast_probability']=q.delta_probability-q.delta_probability_control
            q['control']=control; pairs.append(q)
            rng=np.random.default_rng(a.seed); groups=[v.index.to_numpy() for _,v in q.groupby('category')]; d=q.contrast_margin.to_numpy(); dp=q.contrast_probability.to_numpy()
            boot=np.array([[d[i].mean(),dp[i].mean()] for i in (np.concatenate([rng.choice(v,len(v),replace=True) for v in groups]) for _ in range(a.n_bootstrap))]); lo,hi=np.quantile(boot,[.025,.975],axis=0)
            eligible=q[q.base_positive]; summary.append({'roi':kind,'control':control,'n_total':len(target),'n_paired':len(q),'target_margin_drop':q.delta_margin.mean(),'control_margin_drop':q.delta_margin_control.mean(),'margin_contrast':d.mean(),'margin_ci_low':lo[0],'margin_ci_high':hi[0],'probability_contrast':dp.mean(),'probability_ci_low':lo[1],'probability_ci_high':hi[1],'win_rate':(d>0).mean(),'n_base_positive':len(eligible),'target_flip_rate':eligible.flip.mean(),'control_flip_rate':eligible.flip_control.mean()})
    if pairs: pd.concat(pairs,ignore_index=True).to_csv(out/'paired_images.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False); print(pd.DataFrame(summary).to_string(index=False)); (out/'COMPLETE').write_text('All selected originals reconstructed successfully.\n')

if __name__=='__main__': main()
