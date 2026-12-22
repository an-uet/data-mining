"""Development-only closed-set defect recognition. Run from EVA-AD root.
No detector scores, SHAP, masks or target labels are sent to Ollama.
"""
import argparse, base64, hashlib, io, json, time, ast
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image
from sklearn.metrics import f1_score, confusion_matrix
from scipy.stats import binomtest

ARMS = ['D0','D1','D2','D3']
PILOT = {'bottle','carpet','hazelnut'}
DEBUG = {864,1393,192,1455,1008,800}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):
    with Image.open(p) as im: return im.convert('RGB').resize((224,224), Image.BILINEAR)
def native_crop(p,b):
    with Image.open(p) as im:
        im=im.convert('RGB'); w,h=im.size
        x,y,X,Y=b
        im=im.crop((int(x*w/224),int(y*h/224),int(np.ceil(X*w/224)),int(np.ceil(Y*h/224))))
        im.thumbnail((448,448)); return im.copy()
def encode(im):
    buf=io.BytesIO(); im.save(buf,format='PNG'); return base64.b64encode(buf.getvalue()).decode('ascii')
def box(s):
    b=[int(v) for v in ast.literal_eval(str(s))]
    if len(b)!=4 or not (0<=b[0]<b[2]<=224 and 0<=b[1]<b[3]<=224): raise ValueError('Invalid ROI '+str(s))
    return b

def inputs(r,arm,root):
    im=rgb(r.path); images=[im]; desc='Image 1: original query.'
    if arm=='D1':
        a=np.load(root/'maps'/f'{r.id}.npy'); assert a.shape==(28,28) and np.isfinite(a).all()
        a=(a-a.min())/max(float(a.max()-a.min()),1e-8)
        a=np.array(Image.fromarray((255*a).astype('uint8')).resize((224,224),Image.BILINEAR))/255.
        # Red/yellow overlay; explicitly artificial color, not physical discoloration.
        heat=np.stack([np.ones_like(a),1-a,np.zeros_like(a)],axis=-1)*255
        alpha=(.55*a)[...,None]
        images.append(Image.fromarray(np.clip(np.asarray(im)*(1-alpha)+heat*alpha,0,255).astype('uint8')))
        desc+=' Image 2: artificial anomaly heatmap overlay; colors are not actual surface colors.'
    if arm in ['D2','D3']:
        b=box(r.explanation_box); images.append(native_crop(r.path,b))
        desc+=' Image 2: candidate query crop, not a confirmed defect.'
    if arm=='D3':
        images.append(rgb(r.reference)); desc+=' Image 3: retrieved normal reference; pose and alignment may differ.'
    return images,desc

def infer(args,r,arm,root,labels):
    images,desc=inputs(r,arm,root)
    # Category and allowed labels only; no sample-specific annotation.
    prompt=(f'Inspect a {r.category} product. {desc}\n'
        f'Choose exactly one defect_type from {json.dumps(labels+["unknown"])}. '
        'good means visually normal. unknown means insufficient evidence or none of the listed types. '
        'Use original query appearance, not artificial heatmap colors, to identify defects. '
        'Describe only visible evidence, not manufacturing causes. Do not assume the candidate crop is defective. '
        'Return JSON with defect_type (exact allowed string), visual_reason (one short sentence), '
        'and uncertainty (low, medium, or high).')
    payload={'model':args.model,'stream':False,'format':'json','messages':[{'role':'user','content':prompt,'images':[encode(i) for i in images]}], 'options':{'temperature':0,'seed':42,'num_ctx':8192,'num_predict':256}}
    start=time.monotonic(); res=requests.post(args.url.rstrip('/')+'/api/chat',json=payload,timeout=600); res.raise_for_status()
    raw=res.json(); content=raw.get('message',{}).get('content',''); pred=json.loads(content)
    label=pred.get('defect_type'); reason=pred.get('visual_reason'); unc=pred.get('uncertainty')
    if label not in labels+['unknown'] or not isinstance(reason,str) or not reason.strip() or unc not in ['low','medium','high']:
        raise ValueError('Invalid schema: '+str(pred)[:1000])
    return dict(status='ok',prediction=label,visual_reason=reason,uncertainty=unc,latency_seconds=time.monotonic()-start)

def summarize(d,out):
    rows=[]; slices=[]; conf=[]
    for arm,g in d.groupby('arm'):
        pred=g.prediction; y=g.defect; an=g.y.eq(1); normal=~an; ok=g.status.eq('ok')
        yt=g.category+'::'+y; yp=g.category+'::'+pred
        # Macro-F1 over observed ground-truth category/defect pairs; unknown/errors are misses.
        row=dict(arm=arm,n=len(g),errors=int((~ok).sum()),accuracy=float((pred==y).mean()),anomaly_type_accuracy=float((pred[an]==y[an]).mean()),macro_f1=f1_score(yt,yp,labels=sorted(yt.unique()),average='macro',zero_division=0),unknown_rate=float(pred.eq('unknown').mean()),normal_correct=float(pred[normal].eq('good').mean()),normal_to_defect=float((ok[normal]&~pred[normal].isin(['good','unknown'])).mean()),anomaly_as_good=float(pred[an].eq('good').mean()))
        rows.append(row)
        for cat,h in g.groupby('category'):
            slices.append(dict(arm=arm,category=cat,n=len(h),accuracy=(h.prediction==h.defect).mean(),anomaly_type_accuracy=(h.loc[h.y==1,'prediction']==h.loc[h.y==1,'defect']).mean()))
            for (true,guess),n in h.groupby(['defect','prediction']).size().items(): conf.append(dict(arm=arm,category=cat,actual=true,predicted=guess,n=n))
    summary=pd.DataFrame(rows); summary.to_csv(out/'summary.csv',index=False); pd.DataFrame(slices).to_csv(out/'category_results.csv',index=False); pd.DataFrame(conf).to_csv(out/'confusion_long.csv',index=False)
    paired=[]; rng=np.random.default_rng(2027)
    for a,b in [('D1','D0'),('D2','D0'),('D3','D2'),('D3','D0')]:
        for subset in ['all','anomaly']:
            h=d if subset=='all' else d[d.y==1]
            h=h.assign(correct=h.prediction.eq(h.defect)); w=h.pivot(index='id',columns='arm',values='correct')
            if a not in w or b not in w: continue
            w=w[[a,b]].dropna(); diff=w[a].astype(int)-w[b].astype(int); meta=h.drop_duplicates('id').set_index('id').loc[w.index]
            groups=[diff.loc[z.index].to_numpy() for _,z in meta.groupby(['category','y'])]
            boot=np.array([sum(rng.choice(x,len(x),replace=True).sum() for x in groups)/len(diff) for _ in range(2000)])
            win=int((diff>0).sum()); lose=int((diff<0).sum()); lo,hi=np.quantile(boot,[.025,.975]); paired.append(dict(arm=a,baseline=b,subset=subset,n=len(diff),gain=diff.mean(),ci_low=lo,ci_high=hi,improved=win,worsened=lose,mcnemar_p=binomtest(win,win+lose,.5).pvalue if win+lose else 1.))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False); print(summary.to_string(index=False))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/main'); p.add_argument('--model',default='qwen3-vl:8b-instruct'); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--run-name',default='defect_recognition'); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    root=Path(args.out); out=root/args.run_name; out.mkdir(parents=True,exist_ok=True)
    fp=root/'features.csv'; sp=root/'explanation_v4_benchmark'/'samples.csv'; bp=root/'explanation_roi_oof.csv'
    f=pd.read_csv(fp); f=f[(f.split=='dev')&~f.category.isin(PILOT)].copy(); assert len(f)==1133 and f.id.is_unique
    s=pd.read_csv(sp); assert len(s)==72 and s.id.is_unique and not set(s.id)&DEBUG
    d=f.merge(s[['id','category','y']],on=['id','category','y'],validate='one_to_one'); assert len(d)==72 and (d.groupby(['category','y']).size()==3).all() and d.category.nunique()==12
    d=d.merge(pd.read_csv(bp)[['id','explanation_box']],on='id',validate='one_to_one'); assert len(d)==72
    # Taxonomy determined from development pool excluding benchmark images, to avoid using evaluated labels to construct options.
    taxonomy={cat:sorted(set(g.defect)|{'good'}) for cat,g in f[~f.id.isin(s.id)].groupby('category')}
    missing=d[~d.apply(lambda r:r.defect in taxonomy[r.category],axis=1)]; print('Out-of-taxonomy benchmark cases:',len(missing),flush=True)
    missing[['id','category','defect']].to_csv(out/'out_of_taxonomy.csv',index=False)
    if args.smoke: d=pd.concat([g.head(1) for _,g in d.sort_values('id').groupby('y')]); assert len(d)==2
    d=d.sort_values('id'); cfg=dict(vars(args),ids=d.id.tolist(),arms=ARMS,taxonomy=taxonomy,hashes={str(x):sha(x) for x in [fp,sp,bp,Path(__file__)]})
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: raise RuntimeError('Configuration changed: use a new --run-name')
    cp.write_text(json.dumps(cfg,indent=2)); d[['id','category','y','defect','path']].to_csv(out/'samples.csv',index=False)
    log=out/'results.jsonl'; results={}
    if log.exists():
        for line in log.read_text().splitlines():
            z=json.loads(line); results[(z['id'],z['arm'])]=z
    for r in d.itertuples(index=False):
        order=np.random.default_rng(2027+int(r.id)).permutation(ARMS)
        for arm in order:
            arm=str(arm); key=(int(r.id),arm)
            if results.get(key,{}).get('status')=='ok': continue
            z=dict(id=key[0],arm=arm,category=r.category,y=int(r.y),defect=r.defect)
            try: z.update(infer(args,r,arm,root,taxonomy[r.category]))
            except Exception as e: z.update(status='error',prediction='__error__',error=str(e))
            with log.open('a') as h: h.write(json.dumps(z,ensure_ascii=False)+'\n')
            results[key]=z; print(key,z['status'],z['prediction'],z.get('error',''),flush=True)
    t=pd.DataFrame(results.values()); assert len(t)==len(d)*4 and not t.duplicated(['id','arm']).any()
    t.to_csv(out/'results.csv',index=False); summarize(t,out)
    if t.status.eq('ok').all(): (out/'COMPLETE').write_text('All calls valid\n')
    else: print('Some calls failed schema/API checks; rerun same command to retry failed pairs.')
if __name__=='__main__': main()
