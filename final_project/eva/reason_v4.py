"""Development-only paired visual/attribution study. Run as eva.reason_v4."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from . import reason_v3 as v3
from .features import ALL, read

ARMS = ['V0','V1','V2','V3','V4','R0','R1','R2','R3']
DEBUG = {864,1393,192,1455,1008,800}

def sample(args, root):
    d = pd.read_csv(root/'features.csv')
    d = d[(d.split=='dev') & ~d.category.isin(v3.PILOT)].copy()
    a = pd.read_csv(root/'oof_feature_attribution.csv')
    d = d.merge(a[['id','fold','probability','base_value']+['shap_'+k for k in ALL]], on='id',validate='one_to_one')
    b = pd.read_csv(root/'explanation_roi_oof.csv')
    d = d.merge(b[['id','explanation_box']],on='id',validate='one_to_one')
    assert len(d)==1133 and d.id.is_unique
    if args.ids:
        d = d[d.id.isin(args.ids)]
        assert set(d.id)==set(args.ids)
    else:
        d=d[~d.id.isin(DEBUG)]
        groups=list(d.groupby(['category','y']))
        assert len(groups)==24 and min(len(g) for _,g in groups)>=args.per_class
        d=pd.concat([g.sample(n=args.per_class,random_state=args.seed) for _,g in groups])
    return d.sort_values('id')

def direction(x):
    return 'increase' if x>0 else 'decrease' if x<0 else 'zero'

def evidence(r, arm):
    all_e=v3.shap_evidence(r)
    top=all_e[:3]
    if arm=='R3':
        pos=next((e for e in all_e if e['shap_log_odds']>0),None)
        neg=next((e for e in all_e if e['shap_log_odds']<0),None)
        chosen=[e for e in [pos,neg] if e is not None]
        chosen += [e for e in all_e if e not in chosen][:3-len(chosen)]
        return chosen
    return top if arm=='R2' else all_e if arm=='R1' else []

def native_crop(path, box):
    with Image.open(path) as src:
        src=src.convert('RGB'); w,h=src.size
        x,y,x2,y2=box
        b=(int(x*w/224),int(y*h/224),int(np.ceil(x2*w/224)),int(np.ceil(y2*h/224)))
        crop=src.crop(b); crop.thumbnail((448,448))
        return np.asarray(crop)

def build(r,arm,root,threshold):
    im=read(r['path']); images=[im]; desc=[]
    fixed=v3.parse_box(r['box']); adaptive=v3.parse_box(r['explanation_box'])
    assert fixed and adaptive
    box=fixed if arm=='V1' else adaptive
    if arm!='V0':
        rr=dict(r,explanation_box=box)
        im,ref,roi,overlay=v3.visual_evidence(rr,root)
        images.extend([overlay,roi]); desc.append('Image 2: query anomaly heatmap (relative colors, not probability). Image 3: query candidate crop. Candidate xyxy in image 1: '+json.dumps(box))
    if arm in ['V3','V4','R0','R1','R2','R3']:
        images.append(ref); desc.append('Image 4: retrieved normal reference, not guaranteed aligned.')
    if arm in ['V4','R0','R1','R2','R3']:
        images.extend([native_crop(r['path'],box),native_crop(r['reference'],box)])
        desc.append('Images 5 and 6: native-detail query and reference crops at the same relative coordinates. Compare only if visually comparable; pose and alignment may differ. They are not verified corresponding regions.')
    if arm.startswith('R'):
        desc.append('Raw feature values: '+json.dumps(v3.numeric_evidence(r)))
    supplied=evidence(r,arm)
    if supplied:
        desc.append('Signed TreeSHAP in anomaly log-odds (not physical causes): '+json.dumps(supplied))
        desc.append('Cite exactly three features, using feature, direction (increase/decrease/zero), shap_value. Rationale must discuss their effects including any opposing contributions; do not infer direction from the feature name.')
        if arm=='R1': desc.append('Choose the three largest absolute SHAP values.')
        else: desc.append('Use all three preselected entries, not a different ranking.')
    else: desc.append('No SHAP supplied: leave cited_features empty and do not assert exact feature contributions.')
    p=float(r['probability']); pred=p>=threshold
    prompt=f'''Industrial inspection of a {r['category']}. Image 1 is the query (224x224). Fixed detector decision: {'anomaly' if pred else 'normal'}, score {p:.6f}, threshold {threshold:.6f}. This is a prediction, not truth.
{' '.join(desc)}
Describe visible differences in shape, surface, texture or markings. Focus on candidate crops when provided, but do not invent defects or assume reference alignment. If unable to identify a defect, say evidence is insufficient; this does not establish that the detector is wrong. Do not speculate about noise, overfitting or manufacturing causes without evidence. Separate visual observation from classifier rationale.
Return JSON: anomaly (boolean, your visual assessment only), defect_type (string, empty if unclear), bbox (xyxy integer coordinates in image 1 or []), visual_explanation (string), visual_support (supported/uncertain/contradicted relative to detector), decision_rationale (string), cited_features (list), uncertainty (nonempty string). If uncertain, use visual_support uncertain and explicitly describe limits. Do not override the fixed detector decision.'''
    return prompt,images,supplied,box

def verify(r,citations,supplied):
    truth={k:float(r['shap_'+k]) for k in ALL}
    top=set(sorted(ALL,key=lambda k:abs(truth[k]),reverse=True)[:3])
    expected=set(e['feature'] for e in supplied) if len(supplied)==3 else top
    cited=citations if isinstance(citations,list) else []
    valid=[c for c in cited if isinstance(c,dict) and c.get('feature') in truth]
    names={c['feature'] for c in valid}; good=0; sign=0; errors=[]
    for c in valid:
        t=truth[c['feature']]; sign+=int(c.get('direction')==direction(t))
        try: err=abs(float(c['shap_value'])-t)
        except (ValueError,TypeError,KeyError): continue
        if np.isfinite(err): errors.append(err); good+=int(err<=1e-5)
    neg=next((k for k in sorted(ALL,key=lambda k:truth[k]) if truth[k]<0),None)
    pos=next((k for k in sorted(ALL,key=lambda k:-truth[k]) if truth[k]>0),None)
    counter=neg if r['probability']>=r['threshold'] else pos
    return dict(top3_coverage=len(top&names)/3, expected_coverage=len(expected&names)/3,
        citation_precision=len(valid)/max(1,len(cited)),sign_accuracy=sign/max(1,len(cited)),
        value_accuracy=good/max(1,len(cited)),shap_mae=float(np.mean(errors)) if errors else None,
        counter_coverage=int(counter in names) if counter else None,
        verified=bool(len(cited)==3 and names==expected and sign==3 and good==3))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/main'); p.add_argument('--model',default='qwen3-vl:8b-instruct'); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--threshold',type=float,default=.5); p.add_argument('--per-class',type=int,default=1); p.add_argument('--seed',type=int,default=123); p.add_argument('--ids',type=int,nargs='+'); p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS); p.add_argument('--run-name',required=True); args=p.parse_args()
    root=Path(args.out); exp=root/args.run_name; exp.mkdir(parents=True,exist_ok=True); d=sample(args,root)
    cfg=dict(vars(args),sample_ids=d.id.astype(int).tolist(),code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cp=exp/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg: raise ValueError('Use new run-name: configuration changed')
    cp.write_text(json.dumps(cfg,indent=2)); d[['id','category','y','fold','path']].to_csv(exp/'samples.csv',index=False)
    fp=exp/'explanations.jsonl'; results={}
    if fp.exists():
        for line in fp.read_text().splitlines():
            z=json.loads(line); results[z['id'],z['arm']]=z
    for r in d.to_dict('records'):
        r['threshold']=args.threshold
        gt=v3.gt_box(r.get('mask'))
        if r['y']==1 and not gt: raise ValueError('Missing GT mask for '+str(r['id']))
        for arm in args.arms:
            key=(int(r['id']),arm)
            if results.get(key,{}).get('status')=='ok': continue
            z=dict(id=key[0],arm=arm,y=int(r['y']),category=r['category'],defect=r['defect'],path=r['path'],fold=int(r['fold']),classifier_score=float(r['probability']),detector_prediction=bool(r['probability']>=args.threshold),status='error',correct=0,bbox_iou=0. if gt else None)
            try:
                prompt,images,supplied,box=build(r,arm,root,args.threshold)
                v,latency=v3.generate(args,prompt,images)
                bbox=v3.parse_box(v.get('bbox',[]))
                support=v.get('visual_support','uncertain')
                if support not in ['supported','uncertain','contradicted']: support='uncertain'
                z.update(status='ok',anomaly=v['anomaly'],correct=int(v['anomaly']==bool(r['y'])),visual_support=support,bbox=bbox,bbox_iou=v3.iou(bbox,gt) if gt else None,explanation_bbox=box,defect_type=v.get('defect_type',''),visual_explanation=v.get('visual_explanation',''),decision_rationale=v.get('decision_rationale',''),uncertainty=v.get('uncertainty',''),cited_features=v.get('cited_features',[]),latency_seconds=latency)
                if arm in ['R1','R2','R3']:
                    z.update(verify(r,z['cited_features'],supplied))
                    z['deterministic_attributions']=[dict(feature=e['feature'],shap_value=e['shap_log_odds'],direction=direction(e['shap_log_odds'])) for e in (supplied if len(supplied)==3 else v3.shap_evidence(r)[:3])]
            except Exception as e: z.update(status='error',error=str(e),correct=0,bbox_iou=0. if gt else None)
            results[key]=z
            with fp.open('a') as f: f.write(json.dumps(z,ensure_ascii=False)+'\n')
            print(key,z['status'],z.get('error',''),flush=True)
    t=pd.DataFrame(results.values()); t.to_csv(exp/'explanations.csv',index=False)
    rows=[]
    for arm,g in t.groupby('arm'):
        ok=g.status.eq('ok'); pred=g.get('anomaly',pd.Series(False,index=g.index)).eq(True)
        row=dict(arm=arm,n=len(g),errors=int((~ok).sum()),visual_accuracy=g.correct.mean(),visual_recall=(ok&pred)[g.y==1].mean(),visual_specificity=(ok&~pred)[g.y==0].mean(),bbox_iou=g.bbox_iou.mean(),uncertain_rate=(g.get('visual_support',pd.Series('',index=g.index))=='uncertain').mean())
        if arm in ['R1','R2','R3']:
            for k in ['top3_coverage','expected_coverage','citation_precision','sign_accuracy','value_accuracy','counter_coverage','verified']:
                if k in g: row[k]=pd.to_numeric(g[k],errors='coerce').fillna(0).mean() if k!='counter_coverage' else pd.to_numeric(g[k],errors='coerce').mean()
            if 'shap_mae' in g: row['shap_mae_valid']=g.shap_mae.mean()
        rows.append(row)
    summary=pd.DataFrame(rows); summary.to_csv(exp/'summary.csv',index=False); print(summary.to_string(index=False))
    review=t.sample(frac=1,random_state=42).reset_index(drop=True); review.insert(0,'review_id',range(len(review)))
    if not (exp/'human_review.csv').exists():
        review[['review_id','id','arm']].to_csv(exp/'review_key.csv',index=False)
        cols=['review_id','id','path','category','defect','y','detector_prediction','status','visual_explanation','decision_rationale','uncertainty','cited_features']
        review=review.reindex(columns=cols)
        for c in ['type_correct','visual_grounding','rationale_consistency','unsupported_claim','uncertainty_appropriate']: review[c]=''
        review.to_csv(exp/'human_review.csv',index=False)

if __name__=='__main__': main()
