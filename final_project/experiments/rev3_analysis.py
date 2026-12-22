"""Read-only supplementary EVA-AD Rev3 analyses; Python >= 3.8."""
import argparse, json, hashlib
from pathlib import Path
from functools import partial
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.fft import dctn
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

PILOT = {'bottle','carpet','hazelnut'}
RAW = ['visual_max','semantic_score','normal_similarity','anomaly_similarity']
ARMS = ['B6_raw_XGB','B7_MI_top8','EVA_AD','B9_full_LR','B10_full_RF']
SEED=2027

def readj(p): return json.loads(p.read_text())
def savej(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csv(p,x): x.to_csv(p,index=False)
def load(root):
    f=pd.read_csv(root/'features.csv')
    assert f.id.is_unique
    d=f[(f.split=='dev')&~f.category.isin(PILOT)].sort_values('id').reset_index(drop=True)
    h=f[(f.split=='test')&~f.category.isin(PILOT)].sort_values('id').reset_index(drop=True)
    assert (len(d),int(d.y.sum()),d.category.nunique())==(1133,829,12)
    assert (len(h),int(h.y.sum()),h.category.nunique())==(282,207,12)
    cfg=readj(root/'oof_models/manifest.json')
    assert len(cfg['features'])==20
    assert np.isfinite(d[cfg['features']].to_numpy(float)).all()
    return d,h,cfg

def numeric(root,out,nboot):
    a=pd.read_csv(root/'reviewer_revision/group_ablation.csv').set_index('arm')
    p=pd.read_csv(root/'reviewer_revision/group_paired.csv').set_index('baseline').loc['without_area']
    perm=pd.read_csv(root/'permutation_importance_oof.csv').set_index('feature').loc['area']
    rows = [
      dict(effect='remove_area_pooled_AUROC',drop_pp=100*(a.loc['full20','AUROC']-a.loc['without_area','AUROC']),ci_low_pp=100*p.AUROC_ci_low,ci_high_pp=100*p.AUROC_ci_high),
      dict(effect='remove_area_mean_fold_AUROC',drop_pp=100*(a.loc['full20','cv_AUROC_mean']-a.loc['without_area','cv_AUROC_mean'])),
      dict(effect='remove_area_pooled_AP',drop_pp=100*p.AP_gain,ci_low_pp=100*p.AP_ci_low,ci_high_pp=100*p.AP_ci_high),
      dict(effect='permute_area_AP',drop_pp=100*perm.ap_drop,ci_low_pp=100*perm.ap_ci_low,ci_high_pp=100*perm.ap_ci_high),
      dict(effect='permute_area_AUROC',drop_pp=100*perm.auc_drop,ci_low_pp=100*perm.auc_ci_low,ci_high_pp=100*perm.auc_ci_high)]
    assert np.isclose(rows[0]['drop_pp'],100*p.AUROC_gain)
    x=pd.DataFrame(rows); csv(out/'numeric_audit.csv',x); print(x.to_string(index=False))

def wilson(k,n):
    if n==0:return (np.nan,np.nan)
    z=1.95996398454; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,c-h),min(1,c+h)

def stats(root,out,nboot):
    d,h,cfg=load(root)
    loc=pd.read_csv(root/'final_holdout/localization_per_image.csv')
    assert set(loc.id)==set(h.id)
    loc=loc[loc.y==1].copy()
    assert len(loc)==207
    rng=np.random.default_rng(SEED)
    groups=[g[['fixed_iou','adaptive_iou']].to_numpy(float) for _,g in loc.groupby('category')]
    assert all(np.isfinite(g).all() for g in groups)
    mats=[g.mean(axis=0) for g in groups]
    est=np.mean(mats,axis=0)
    draws=np.empty((nboot,3))
    for i in range(nboot):
        m=np.mean([g[rng.integers(0,len(g),len(g))].mean(axis=0) for g in groups],axis=0)
        draws[i]=m[0],m[1],m[1]-m[0]
    val=[est[0],est[1],est[1]-est[0]]
    x=pd.DataFrame([dict(metric=k,estimate=v,ci_low=np.quantile(draws[:,j],.025),ci_high=np.quantile(draws[:,j],.975),n=207,categories=12) for j,(k,v) in enumerate(zip(['fixed_macro_iou','adaptive_macro_iou','paired_macro_iou_gain'],val))])
    csv(out/'localization_ci.csv',x);print(x.to_string(index=False))
    p=pd.read_csv(root/'final_holdout/category_results.csv')
    rows=[]
    for r in p[p.arm=='EVA_AD'].itertuples():
        rlo,rhi=wilson(r.TP,r.TP+r.FN); flo,fhi=wilson(r.FP,r.FP+r.TN)
        rows.append(dict(category=r.category,n=r.n,normal_n=r.TN+r.FP,anomaly_n=r.TP+r.FN,FP=r.FP,FN=r.FN,recall=r.recall,recall_ci_low=rlo,recall_ci_high=rhi,FPR=r.FPR,FPR_ci_low=flo,FPR_ci_high=fhi))
    csv(out/'category_error_ci.csv',pd.DataFrame(rows))
    # Holm correction for the complete family of archived VLM paired tests, only if
    # source can be supplied explicitly. No fabricated p-values; see README.
    savej(out/'stats_config.json',dict(seed=SEED,bootstrap=nboot,localization='category-stratified paired resampling, macro category weighting, fixed fitted models; descriptive post-holdout',category_ci='Wilson pointwise',vlm_holm='requires exact archived comparison family; not computed automatically'))

def model(arm,cfg,jobs):
    if arm=='B9_full_LR':return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
    if arm=='B10_full_RF':return RandomForestClassifier(n_estimators=200,max_depth=4,random_state=42,n_jobs=jobs)
    from xgboost import XGBClassifier
    x=XGBClassifier(**dict(cfg['parameters'],n_jobs=jobs))
    if arm=='B7_MI_top8': return make_pipeline(SelectKBest(partial(mutual_info_classif,random_state=42),k=8),x)
    return x

def threshold(y,s):
    pos=np.sort(s[y==1]); return float(pos[len(pos)-int(np.ceil(.95*len(pos)))])

def lco(root,out,jobs):
    d,_,cfg=load(root); y=d.y.to_numpy(); groups=d.category.to_numpy()
    pred=[]; rows=[]
    for oi,(tr,te) in enumerate(LeaveOneGroupOut().split(d,y,groups)):
        train=d.iloc[tr]; test=d.iloc[te]; cat=str(groups[te][0])
        assert cat not in set(groups[tr])
        for arm in ARMS:
            cols=RAW if arm=='B6_raw_XGB' else cfg['features']
            X=train[cols].to_numpy(float); yy=y[tr]; g=groups[tr]
            oo=np.full(len(tr),np.nan)
            for it,iv in GroupKFold(n_splits=5).split(X,yy,g):
                assert not set(g[it])&set(g[iv])
                m=model(arm,cfg,jobs); m.fit(X[it],yy[it]); oo[iv]=m.predict_proba(X[iv])[:,1]
            assert np.isfinite(oo).all()
            t=threshold(yy,oo)
            m=model(arm,cfg,jobs); m.fit(X,yy)
            s=m.predict_proba(test[cols].to_numpy(float))[:,1]; yp=s>=t
            tn,fp,fn,tp=confusion_matrix(y[te],yp,labels=[0,1]).ravel()
            rows.append(dict(arm=arm,category=cat,n=len(te),normal_n=int(tn+fp),anomaly_n=int(tp+fn),threshold=t,inner_recall=float(np.mean(oo[yy==1]>=t)),AP=average_precision_score(y[te],s),AUROC=roc_auc_score(y[te],s),recall=tp/(tp+fn),FPR=fp/(fp+tn),TN=tn,FP=fp,FN=fn,TP=tp))
            for id_,yy_,s_,p_ in zip(test.id,y[te],s,yp): pred.append(dict(id=id_,category=cat,arm=arm,y=yy_,score=s_,prediction=int(p_),threshold=t))
            print(rows[-1],flush=True)
        csv(out/'lco_per_category.csv',pd.DataFrame(rows));csv(out/'lco_predictions.csv',pd.DataFrame(pred))
    q=pd.DataFrame(rows); assert len(q)==60
    m=q.groupby('arm')[['AP','AUROC','recall','FPR']].agg(['mean','std']); m.columns=['macro_'+a+'_'+b for a,b in m.columns]; m=m.reset_index()
    micro=q.groupby('arm')[['TN','FP','FN','TP']].sum(); micro['micro_recall']=micro.TP/(micro.TP+micro.FN);micro['micro_FPR']=micro.FP/(micro.FP+micro.TN)
    m=m.merge(micro.reset_index(),on='arm');csv(out/'lco_summary.csv',m);print(m.to_string(index=False))
    savej(out/'lco_config.json',dict(scope='1133 development images, 12 outer leave-one-category-out folds; inner 5-group CV for threshold; fixed published baseline configurations; no holdout tuning; known category-specific normal references available, not zero-shot',seed=42,arms=ARMS))

def path_for(s):
    p=Path(s)
    if p.is_file():return p
    parts=p.parts
    if 'datasets' in parts:
        k=parts.index('datasets')
        for cand in [Path(*parts[k:]),Path('datasets/mvtec_full')/Path(*parts[k+1:])]:
            if cand.is_file():return cand
    raise FileNotFoundError(str(p))

def masks(root,out,nboot):
    d,h,_=load(root)
    rows=[]
    for part,x in [('development',d),('holdout_descriptive',h)]:
        for r in x[x.y==1].itertuples():
            if pd.isna(r.mask):raise ValueError('Missing mask for '+str(r.id))
            im=np.asarray(Image.open(path_for(r.mask)).convert('L'))>0
            if not im.any():raise ValueError('Empty mask '+str(r.id))
            rows.append(dict(id=r.id,category=r.category,partition=part,response_area=r.area,mask_area=im.mean()))
    t=pd.DataFrame(rows);csv(out/'mask_area_per_image.csv',t)
    rng=np.random.default_rng(SEED); res=[]
    for part,x in t.groupby('partition'):
        for cat,g in [('ALL',x)]+list(x.groupby('category')):
            a=g[['response_area','mask_area']].to_numpy(float)
            rho=spearmanr(a[:,0],a[:,1])[0]
            if cat=='ALL': gs=[j[['response_area','mask_area']].to_numpy(float) for _,j in g.groupby('category')]
            else:gs=[a]
            bs=[]
            for k in range(nboot):
                b=np.concatenate([j[rng.integers(0,len(j),len(j))] for j in gs])
                if np.std(b[:,0]) and np.std(b[:,1]):bs.append(spearmanr(b[:,0],b[:,1])[0])
            res.append(dict(partition=part,category=cat,n=len(a),spearman=rho,ci_low=np.quantile(bs,.025) if bs else np.nan,ci_high=np.quantile(bs,.975) if bs else np.nan,valid_bootstrap=len(bs)))
    x=pd.DataFrame(res);csv(out/'mask_area_correlation.csv',x);print(x.to_string(index=False))

def phash(path):
    im=Image.open(path).convert('L').resize((32,32),Image.Resampling.LANCZOS if hasattr(Image,'Resampling') else Image.LANCZOS)
    v=dctn(np.asarray(im,dtype=float),norm='ortho')[:8,:8].flatten()[1:]
    return v>np.median(v)

def duplicates(root,out,device,phash_only,batch):
    inv=pd.read_csv(root/'final_cpu_analysis/image_inventory.csv')
    assert inv.groupby('role').size().to_dict()=={'bank':2203,'calibration':546,'dev':1133,'test':282}
    folds=readj(root/'oof_models/manifest.json')['folds']
    fmap={int(i):int(f['fold']) for f in folds for i in f['val_ids']} if 'val_ids' in folds[0] else {int(i):int(f['fold']) for f in folds for i in f['validation_ids']} if 'validation_ids' in folds[0] else {}
    if not fmap:
        p=root/'paired_comparison/oof_predictions.csv'
        if p.exists():fmap=pd.read_csv(p).set_index('id').fold.to_dict()
    assert len(fmap)==1133,'Could not recover validation-fold assignments'
    inv['fold']=inv.id.map(fmap)
    paths=[path_for(p) for p in inv.path]
    hashes=np.stack([phash(p) for p in paths])
    emb=None
    if not phash_only:
        import torch, open_clip
        net,_,prep=open_clip.create_model_and_transforms('ViT-B-32',pretrained='laion2b_s34b_b79k',device=device);net.eval()
        batches=[]
        with torch.no_grad():
            for start in range(0,len(paths),batch):
                imgs=torch.stack([prep(Image.open(p).convert('RGB')) for p in paths[start:start+batch]]).to(device)
                z=net.encode_image(imgs).float();z=z/z.norm(dim=-1,keepdim=True).clamp_min(1e-12);batches.append(z.cpu().numpy())
                if start%(batch*10)==0: print('CLIP audit',start,'/',len(paths),flush=True)
        emb=np.concatenate(batches)
    rows=[]; counts=[]
    for cat,g in inv.groupby('category'):
        compared=0; idx=g.index.to_numpy(); H=hashes[idx]; dist=np.count_nonzero(H[:,None,:]!=H[None,:,:],axis=2)
        cos=emb[idx]@emb[idx].T if emb is not None else None
        for a,b in zip(*np.triu_indices(len(idx),1)):
            x,y=inv.iloc[idx[a]],inv.iloc[idx[b]]
            if x.role==y.role:
                if x.role!='dev' or x['fold']==y['fold']:continue
                scope='dev_cross_fold'
            else:scope='_vs_'.join(sorted([x.role,y.role]))
            compared+=1
            # Fixed heuristic screening thresholds, not verified duplicates.
            sim=float(cos[a,b]) if cos is not None else np.nan
            if dist[a,b]<=6 or (cos is not None and sim>=.995) or x.sha256==y.sha256:
                rows.append(dict(category=cat,scope=scope,id_a=x.id,id_b=y.id,path_a=x.path,path_b=y.path,role_a=x.role,role_b=y.role,fold_a=x['fold'],fold_b=y['fold'],phash_distance=int(dist[a,b]),clip_cosine=sim,exact_hash=bool(x.sha256==y.sha256),review='unreviewed'))
        counts.append(dict(category=cat,compared_pairs=compared))
    cols=['category','scope','id_a','id_b','path_a','path_b','role_a','role_b','fold_a','fold_b','phash_distance','clip_cosine','exact_hash','review']
    x=pd.DataFrame(rows,columns=cols); csv(out/'duplicate_candidates.csv',x);csv(out/'duplicate_comparisons.csv',pd.DataFrame(counts))
    if len(x): csv(out/'duplicate_summary.csv',x.groupby(['scope','category']).agg(candidate_pairs=('path_a','size'),exact_pairs=('exact_hash','sum')).reset_index())
    else:csv(out/'duplicate_summary.csv',pd.DataFrame(columns=['scope','category','candidate_pairs','exact_pairs']))
    savej(out/'duplicate_config.json',dict(scope='same-category cross-role and development cross-fold pairs; no outcome labels or predictions used; not cross-category',phash='63-bit DCT',phash_max_distance=6,clip_cosine_threshold=.995 if emb is not None else None,candidate_pairs=len(x),compared_pairs=sum(c['compared_pairs'] for c in counts),verified_near_duplicates=None,warning='Candidates require visual review; absence of candidates does not prove absence of leakage. Do not use candidates to tune holdout.'))
    print('Candidate pairs:',len(x),'(NOT verified duplicates)',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['numeric','stats','lco','masks','duplicates']);p.add_argument('--root',default='artifacts/main');p.add_argument('--jobs',type=int,default=4);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=32);p.add_argument('--phash-only',action='store_true');a=p.parse_args()
    root=Path(a.root);out=root/'feedback_rev3'/a.stage;out.mkdir(parents=True,exist_ok=True)
    if a.stage=='numeric':numeric(root,out,a.bootstrap)
    elif a.stage=='stats':stats(root,out,a.bootstrap)
    elif a.stage=='lco':lco(root,out,a.jobs)
    elif a.stage=='masks':masks(root,out,a.bootstrap)
    elif a.stage=='duplicates':duplicates(root,out,a.device,a.phash_only,a.batch)
if __name__=='__main__':main()
