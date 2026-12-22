"""Development-only, cross-fitted explanation ROI selection. Detector untouched."""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image

PILOT = ['bottle','carpet','hazelnut']
SIZE=224

def box(mask):
    y,x=np.where(mask)
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else []

def iou(a,b):
    if len(a)!=4 or len(b)!=4: return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def candidates(a, original):
    h=cv2.resize(a.astype('float32'),(SIZE,SIZE),interpolation=cv2.INTER_LINEAR)
    y,x=np.unravel_index(np.argmax(h),h.shape)
    result={'L0_fixed56':original}
    for width in (24,40,80,112):
        x0=int(np.clip(x-width//2,0,SIZE-width)); y0=int(np.clip(y-width//2,0,SIZE-width))
        result[f'peak_{width}']=[x0,y0,x0+width,y0+width]
    norm=(h-h.min())/max(float(h.max()-h.min()),1e-8)
    for kind,values in [('relative',(.4,.5,.6,.7,.8)),('percentile',(90,95,97,99))]:
        for v in values:
            m=(norm>=v) if kind=='relative' else (h>=np.percentile(h,v))
            if not m.any(): m[y,x]=True
            n,lab,stats,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
            peak=lab[y,x]
            largest=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
            for name,region in [('all',m),('peak',lab==peak),('largest',lab==largest)]:
                result[f'{kind}_{v}_{name}']=box(region)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/main'); args=p.parse_args(); root=Path(args.out)
    df=pd.read_csv(root/'features.csv'); df=df[(df.split=='dev')&(~df.category.isin(PILOT))].copy()
    assert df.id.is_unique
    attr=pd.read_csv(root/'oof_feature_attribution.csv')[['id','fold']]
    df=df.merge(attr,on='id',validate='one_to_one'); assert len(df)==1133, len(df)
    rows=[]
    for r in df.to_dict('records'):
        a=np.load(root/'maps'/f"{r['id']}.npy"); assert a.ndim==2 and np.isfinite(a).all()
        gt=[]
        if r['y']==1:
            m=np.asarray(Image.open(r['mask']).convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0
            gt=box(m); assert gt, r['id']
        for name,b in candidates(a,json.loads(r['box'])).items():
            rows.append(dict(id=r['id'],category=r['category'],y=r['y'],fold=r['fold'],method=name,box=json.dumps(b),iou=iou(b,gt) if gt else np.nan))
    tab=pd.DataFrame(rows); pos=tab[tab.y==1]
    def rank(t):
        return t.groupby(['method','category']).iou.mean().groupby('method').mean().sort_values(ascending=False,kind='stable')
    scores=rank(pos); scores.rename('macro_iou').to_csv(root/'roi_ablation_exploratory.csv')
    selected=[]; choices=[]
    for fold in sorted(tab.fold.unique()):
        ranking=rank(pos[pos.fold!=fold]); best=ranking.index[0]
        choices.append(dict(fold=int(fold),method=best,selection_macro_iou=float(ranking.iloc[0])))
        selected.append(tab[(tab.fold==fold)&(tab.method==best)])
    chosen=pd.concat(selected).sort_values('id'); assert len(chosen)==len(df) and chosen.id.is_unique
    chosen.rename(columns={'box':'explanation_box'}).to_csv(root/'explanation_roi_oof.csv',index=False)
    comp=pd.concat([pos[pos.method=='L0_fixed56'].assign(method='L0'),chosen[chosen.y==1].assign(method='cross_fitted')]); comp['success']=(comp.iou>=.5).astype(float)
    per=comp.groupby(['method','category'])[['iou','success']].mean(); per.to_csv(root/'roi_ablation_per_category.csv'); summary=per.groupby('method').mean(); summary.to_csv(root/'roi_ablation_summary.csv')
    (root/'roi_selection.json').write_text(json.dumps(dict(folds=choices,final_method=str(scores.index[0]),selection_metric='macro category bbox IoU',scope='development only; final method not yet tested on holdout'),indent=2))
    print('Exploratory ranking:\n',scores.to_string()); print('\nCross-fitted comparison:\n',summary); print('\nChoices:',choices)
if __name__=='__main__': main()
