"""Exploratory development-only follow-up. Place beside defect_recognition.py.
Uses actual locked detector predictions; never sends target labels or masks.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from defect_recognition import inputs, encode, sha, PILOT

ARMS=['C1','C2','C3']

def infer(args,r,arm,root,labels):
    images,desc=inputs(r,'D0' if arm=='C1' else 'D3',root)
    evidence=''
    if arm=='C3':
        evidence=' Signed TreeSHAP contributions to anomaly log-odds (not physical defect types): '+json.dumps({k[5:]:float(getattr(r,k)) for k in r._fields if k.startswith('shap_')})
    # Same candidate labels for C1/C2/C3; unknown is a valid abstention.
    prompt=(f'Inspect a {r.category} product. {desc}\n'
        'An industrial anomaly detector has flagged this product for inspection. Its prediction may be incorrect. '
        f'Choose exactly one defect_type from {json.dumps(labels)}. '
        'If no specific visible defect can be identified, return unknown. Do not guess merely because the detector flagged the image. '
        'Use original visual appearance; candidate crops and reference images are not guaranteed aligned. '
        'Describe only visible evidence, not a manufacturing cause.'+evidence+
        ' Return JSON with defect_type (exact allowed string), visual_reason (one short sentence), and uncertainty (low, medium, or high).')
    payload={'model':args.model,'stream':False,'format':'json','messages':[{'role':'user','content':prompt,'images':[encode(i) for i in images]}], 'options':{'temperature':0,'seed':42,'num_ctx':8192,'num_predict':256}}
    start=time.monotonic(); response=requests.post(args.url.rstrip('/')+'/api/chat',json=payload,timeout=600); response.raise_for_status()
    z=json.loads(response.json()['message']['content']); label=z.get('defect_type'); reason=z.get('visual_reason'); unc=z.get('uncertainty')
    if label not in labels or not isinstance(reason,str) or not reason.strip() or unc not in ['low','medium','high']:
        raise ValueError('Invalid schema: '+str(z)[:1000])
    return dict(status='ok',prediction=label,visual_reason=reason,uncertainty=unc,latency_seconds=time.monotonic()-start)

def summarize(t,out):
    rows=[]; pairs=[]; rng=np.random.default_rng(2027)
    for arm,g in t.groupby('arm'):
        a=g.y.eq(1); n=~a; flagged=g.flagged; p=g.prediction; correct=p.eq(g.defect); tp=a&flagged; fp=n&flagged
        yt=g.category+'::'+g.defect; yp=g.category+'::'+p
        rows.append(dict(arm=arm,n=len(g),flagged=int(flagged.sum()),tp=int(tp.sum()),fp=int(fp.sum()),errors=int(g.status.eq('error').sum()),accuracy=correct.mean(),conditional_type_accuracy=correct[tp].mean(),end_to_end_type_accuracy=correct[a].mean(),macro_f1=f1_score(yt,yp,labels=sorted(yt.unique()),average='macro',zero_division=0),false_defect_label_rate_on_FP=(~p[fp].isin(['unknown','good','__error__'])).mean(),abstain_rate_flagged=p[flagged].eq('unknown').mean(),good_rate_flagged=p[flagged].eq('good').mean(),normal_correct=p[n].eq('good').mean()))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    for a,b in [('C1','D0_gated'),('C2','D3_gated'),('C2','C1'),('C3','C2')]:
        for subset in ['all','anomaly','flagged_anomaly','flagged_all']:
            h=t if subset=='all' else t[t.y.eq(1)] if subset=='anomaly' else t[t.flagged & t.y.eq(1)] if subset=='flagged_anomaly' else t[t.flagged]
            w=h.assign(correct=h.prediction.eq(h.defect)).pivot(index='id',columns='arm',values='correct')
            if a not in w or b not in w: continue
            delta=w[a].astype(int)-w[b].astype(int); meta=h.drop_duplicates('id').set_index('id').loc[w.index]
            groups=[delta.loc[g.index].to_numpy() for _,g in meta.groupby(['category','y'])]
            boot=[sum(rng.choice(x,len(x),replace=True).sum() for x in groups)/len(delta) for _ in range(2000)]
            win=int((delta>0).sum()); loss=int((delta<0).sum()); lo,hi=np.quantile(boot,[.025,.975])
            pairs.append(dict(arm=a,baseline=b,subset=subset,n=len(delta),gain=delta.mean(),ci_low=lo,ci_high=hi,improved=win,worsened=loss,mcnemar_p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/main'); p.add_argument('--model',default='qwen3-vl:8b-instruct'); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--run-name',default='conditioned_defect_main'); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    root=Path(args.out); out=root/args.run_name; out.mkdir(parents=True,exist_ok=True)
    fp=root/'features.csv'; sp=root/'explanation_v4_benchmark'/'samples.csv'; bp=root/'explanation_roi_oof.csv'; ap=root/'oof_feature_attribution.csv'; dp=root/'detector_config.json'; old=root/'defect_recognition_main'/'results.csv'; oldcfg=root/'defect_recognition_main'/'config.json'
    f=pd.read_csv(fp); f=f[(f.split=='dev')&~f.category.isin(PILOT)].copy(); assert len(f)==1133 and f.id.is_unique
    s=pd.read_csv(sp); assert len(s)==72 and s.id.is_unique
    d=f.merge(s[['id','category','y']],on=['id','category','y'],validate='one_to_one'); assert len(d)==72 and (d.groupby(['category','y']).size()==3).all()
    d=d.merge(pd.read_csv(bp)[['id','explanation_box']],on='id',validate='one_to_one')
    a=pd.read_csv(ap); cols=[k for k in a if k.startswith('shap_')]; assert len(cols)==20
    d=d.merge(a[['id','probability']+cols],on='id',validate='one_to_one'); assert len(d)==72 and np.isfinite(d[['probability']+cols]).all().all()
    threshold=float(json.loads(dp.read_text())['threshold']); assert abs(threshold-.5840139389038086)<1e-12
    d['flagged']=d.probability.ge(threshold); print(pd.crosstab(d.y,d.flagged),flush=True)
    taxonomy=json.loads(oldcfg.read_text())['taxonomy']; assert all(r.defect in taxonomy[r.category] for r in d.itertuples())
    # Remove good only for conditioned arms; unknown is the abstention. This is a task change, not a pure verdict ablation vs D arms.
    labels={cat:[x for x in names if x not in ['good','unknown']]+['unknown'] for cat,names in taxonomy.items()}
    if args.smoke: d=d[d.flagged].sort_values('id').groupby('y').head(1); assert len(d)==2
    d=d.sort_values('id'); cfg=dict(vars(args),threshold=threshold,ids=d.id.tolist(),arms=ARMS,labels=labels,hashes={str(x):sha(x) for x in [fp,sp,bp,ap,dp,old,oldcfg,Path(__file__),Path(__file__).with_name('defect_recognition.py')]})
    cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: raise RuntimeError('Configuration changed: use new run-name')
    cp.write_text(json.dumps(cfg,indent=2)); d[['id','category','y','defect','probability','flagged']].to_csv(out/'samples.csv',index=False)
    log=out/'results.jsonl'; results={}
    if log.exists():
        for line in log.read_text().splitlines():
            z=json.loads(line); results[(z['id'],z['arm'])]=z
    for r in d.itertuples(index=False):
        for arm in np.random.default_rng(2027+int(r.id)).permutation(ARMS):
            arm=str(arm); key=(int(r.id),arm)
            if results.get(key,{}).get('status') in ['ok','not_called']: continue
            z=dict(id=key[0],arm=arm,category=r.category,y=int(r.y),defect=r.defect,flagged=bool(r.flagged),probability=float(r.probability))
            if not r.flagged: z.update(status='not_called',prediction='good')
            else:
                try: z.update(infer(args,r,arm,root,labels[r.category]))
                except Exception as e: z.update(status='error',prediction='__error__',error=str(e))
            with log.open('a') as h: h.write(json.dumps(z,ensure_ascii=False)+'\n')
            results[key]=z; print(key,z['status'],z['prediction'],z.get('error',''),flush=True)
    t=pd.DataFrame(results.values()); assert len(t)==len(d)*3 and not t.duplicated(['id','arm']).any()
    t.to_csv(out/'results.csv',index=False)
    if args.smoke:
        print(t[['id','arm','status','prediction']].to_string(index=False))
    else:
        prev=pd.read_csv(old); prev=prev[prev.arm.isin(['D0','D3'])].merge(d[['id','flagged','probability']],on='id',validate='many_to_one'); assert len(prev)==144 and not prev.duplicated(['id','arm']).any()
        gated=prev.copy(); gated['arm']=gated.arm+'_gated'; gated.loc[~gated.flagged,'prediction']='good'; gated.loc[~gated.flagged,'status']='not_called'
        all_t=pd.concat([t,prev,gated],ignore_index=True); all_t.to_csv(out/'comparison_predictions.csv',index=False); summarize(all_t,out)
    if not t.status.eq('error').any(): (out/'COMPLETE').write_text('All required calls valid\n')
    else: print('Retry failed pairs by repeating identical command.')
if __name__=='__main__': main()
