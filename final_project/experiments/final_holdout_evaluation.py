"""EVA-AD: prepare locked models, then evaluate holdout once. Python >=3.8."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from functools import partial
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier, DMatrix
from scipy import ndimage
from PIL import Image
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ARMS=['B0_majority','B1_visual','B2_semantic','B3_area_LR','B4_raw_LR','B5_raw_RF','B6_raw_XGB','B7_MI_top8','B8_raw_spatial','B9_full_LR','B10_full_RF','EVA_AD']
RAW=['visual_max','semantic_score','normal_similarity','anomaly_similarity']
SPATIAL=['mean','std','p95','top5','area','entropy','components','largest']
PILOT={'bottle','carpet','hazelnut'}

def readj(p): return json.loads(p.read_text())
def writej(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def require(cond,msg):
    if not cond: raise RuntimeError(msg)
def threshold(y,s):
    return float(np.sort(s[y==1])[len(s[y==1])-int(np.ceil(.95*sum(y==1)))])
def score(model,arm,d,cols):
    if arm=='B0_majority': return np.ones(len(d))
    if arm=='B1_visual': return d.visual_max.to_numpy(float)
    if arm=='B2_semantic': return d.semantic_score.to_numpy(float)
    return model.predict_proba(d[columns(arm,cols)].to_numpy(float))[:,1]
def columns(arm,cols):
    if arm=='B3_area_LR': return ['area']
    if arm in ['B4_raw_LR','B5_raw_RF','B6_raw_XGB']: return RAW
    if arm=='B8_raw_spatial': return RAW+SPATIAL
    return cols

def model_for(arm,params,jobs):
    if arm in ARMS[:3]: return None
    if arm in ['B3_area_LR','B4_raw_LR','B9_full_LR']: return make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
    if arm in ['B5_raw_RF','B10_full_RF']: return RandomForestClassifier(n_estimators=200,max_depth=4,random_state=42,n_jobs=jobs)
    x=XGBClassifier(**dict(params,n_jobs=jobs))
    if arm=='B7_MI_top8': return make_pipeline(SelectKBest(partial(mutual_info_classif,random_state=42),k=8),x)
    return x

def load_dev(root):
    audit=readj(root/'final_cpu_analysis/audit.json'); require(audit['status']=='PASS' and not audit['issues'],'Audit not PASS')
    det=readj(root/'detector_config.json'); fm=readj(root/'oof_models/manifest.json'); roi=readj(root/'roi_selection.json')
    require(set(det['excluded_categories'])==PILOT and det['holdout_evaluated']==False,'Unexpected scope or detector status')
    require(det['roi_method']==roi['final_method']=='relative_0.7_all','ROI mismatch')
    cols=fm['features']; params=fm['parameters']; require(len(cols)==20 and len(set(cols))==20,'Feature mismatch')
    for k,v in dict(n_estimators=100,max_depth=3,learning_rate=.1,reg_lambda=1,random_state=42).items(): require(params[k]==det[k]==v,'Parameter mismatch '+k)
    require(abs(det['threshold']-.5840139389038086)<1e-14,'Threshold mismatch')
    f=pd.read_csv(root/'features.csv'); require(f.id.is_unique,'Duplicate IDs')
    dev=f[(f.split=='dev')&~f.category.isin(PILOT)].copy().sort_values('id').reset_index(drop=True)
    require(len(dev)==1133 and sum(dev.y==1)==829 and sum(dev.y==0)==304,'Development count mismatch')
    p=pd.read_csv(root/'paired_comparison/oof_predictions.csv'); require(p.id.is_unique and set(p.id)==set(dev.id),'OOF mismatch')
    p=p.set_index('id').loc[dev.id].reset_index(); require((p.y.to_numpy()==dev.y.to_numpy()).all() and (p.category.to_numpy()==dev.category.to_numpy()).all(),'OOF labels mismatch')
    require(set(ARMS)<=set(p.columns),'Missing baseline columns: '+str(set(ARMS)-set(p.columns)))
    require(np.isfinite(dev[cols].to_numpy(float)).all() and np.isfinite(p[ARMS].to_numpy(float)).all(),'Nonfinite development values')
    return f,dev,p,det,cols,params

INPUTS=['features.csv','manifest.csv','detector_config.json','roi_selection.json','oof_models/manifest.json','paired_comparison/oof_predictions.csv','final_cpu_analysis/audit.json']
def prepare(root,out,jobs):
    require(not (out/'LOCK.json').exists() and not (out/'STARTED').exists(),'Already locked; do not overwrite')
    f,d,p,det,cols,params=load_dev(root); y=d.y.to_numpy(); rows=[]
    # Reproduce every cached OOF arm before fitting final models. Fail closed on mismatch.
    folds=p.fold.to_numpy(); require(set(folds)==set(range(5)),'Invalid folds')
    for arm in ARMS:
        s=p[arm].to_numpy(float); reconstructed=np.zeros(len(d))
        for k in range(5):
            tr=folds!=k; va=~tr; m=model_for(arm,params,jobs)
            if m is not None: m.fit(d.loc[tr,columns(arm,cols)].to_numpy(float),y[tr])
            reconstructed[va]=score(m,arm,d.loc[va],cols)
        err=float(np.max(np.abs(s-reconstructed)))
        require(err<1e-5,'OOF reproduction failed for '+arm+' max error='+str(err)+'; inspect original paired_comparison.py, do not open holdout')
        t=threshold(y,s)
        if arm=='EVA_AD':
            require(abs(t-det['threshold'])<1e-10,'Locked threshold does not reproduce'); t=det['threshold']
        m=model_for(arm,params,jobs)
        if m is not None: m.fit(d[columns(arm,cols)].to_numpy(float),y); joblib.dump(m,out/(arm+'.joblib'))
        ap=[average_precision_score(y[folds==k],s[folds==k]) for k in range(5)]
        auc=[roc_auc_score(y[folds==k],s[folds==k]) for k in range(5)]
        rows.append(dict(arm=arm,threshold=t,dev_recall=float(np.mean(s[y==1]>=t)),cv_AP_mean=np.mean(ap),cv_AP_sd=np.std(ap,ddof=1),cv_AUROC_mean=np.mean(auc),cv_AUROC_sd=np.std(auc,ddof=1),oof_max_error=err))
        print('LOCK',rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(out/'thresholds.csv',index=False)
    files={p.name:sha(p) for p in out.glob('*.joblib')}; files['thresholds.csv']=sha(out/'thresholds.csv')
    writej(out/'LOCK.json',dict(inputs={p:sha(root/p) for p in INPUTS},models=files,code_sha256=sha(Path(__file__)),features=cols,parameters=params,excluded=sorted(PILOT),roi_method=det['roi_method'],threshold_rule='maximum OOF score threshold achieving recall >= 0.95',bootstrap=2000,seed=2027,scope='12 categories; no test metrics computed during prepare'))
    print('PREPARE PASS. Review thresholds.csv before evaluate.',flush=True)

def metrics(y,s,t):
    pred=s>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    div=lambda a,b: float(a/b) if b else 0.
    return dict(AP=average_precision_score(y,s),AUROC=roc_auc_score(y,s),accuracy=div(tp+tn,len(y)),precision=div(tp,tp+fp),recall=div(tp,tp+fn),specificity=div(tn,tn+fp),F1=div(2*tp,2*tp+fp+fn),FPR=div(fp,fp+tn),TN=tn,FP=fp,FN=fn,TP=tp)

def bbox(mask):
    y,x=np.where(mask); return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else []
def iou(a,b):
    if not a or not b: return 0.
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def mask_for(r):
    if r.y==0: return np.zeros((224,224),bool)
    m=np.asarray(Image.open(r.mask).convert('L').resize((224,224),Image.NEAREST))>0; require(m.any(),'Empty anomaly mask'); return m
def heat_for(root,r):
    a=np.load(root/'maps'/f'{r.id}.npy'); require(a.shape==(28,28) and np.isfinite(a).all(),'Invalid map'); return cv2.resize(a.astype('float32'),(224,224),interpolation=cv2.INTER_LINEAR)
def adaptive(h):
    norm=(h-h.min())/max(float(h.max()-h.min()),1e-8); m=norm>=.7
    if not m.any(): m.flat[np.argmax(h)]=True
    return bbox(m)

def localization(root,out,d):
    rows=[]; per=[]
    for c,g in d.groupby('category'):
        hs=[]; ms=[]; region_count=0
        for r in g.itertuples():
            h=heat_for(root,r); m=mask_for(r); a=adaptive(h); b=json.loads(r.box); gt=bbox(m)
            rows.append(dict(id=r.id,category=c,y=r.y,fixed_box=json.dumps(b),adaptive_box=json.dumps(a),fixed_iou=iou(b,gt) if r.y else np.nan,adaptive_iou=iou(a,gt) if r.y else np.nan))
            hs.append(h); ms.append(m)
        h=np.stack(hs); m=np.stack(ms); flat=h.ravel(); target=m.ravel(); lo=float(h.min()); hi=float(h.max()); bins=np.clip(((h-lo)/max(hi-lo,1e-12)*4095).astype(int),0,4095)
        neg=np.bincount(bins[~m],minlength=4096); weights=np.zeros(4096,float)
        for bi,mi in zip(bins,m):
            labels,n=ndimage.label(mi,structure=np.ones((3,3)))
            for k in range(1,n+1):
                z=bi[labels==k]; weights+=np.bincount(z,minlength=4096)/len(z); region_count+=1
        fpr=np.r_[0,np.cumsum(neg[::-1])/neg.sum()]; pro=np.r_[0,np.cumsum(weights[::-1])/max(1,region_count)]
        # Integrate up to FPR=.30, retaining vertical segments at tied FPR.
        j=np.searchsorted(fpr,.30,side='right'); xx=fpr[:j]; yy=pro[:j]
        if xx[-1]<.30 and j<len(fpr): xx=np.r_[xx,.30]; yy=np.r_[yy,pro[j-1]+(.30-fpr[j-1])*(pro[j]-pro[j-1])/(fpr[j]-fpr[j-1])]
        per.append(dict(category=c,pixel_AP=average_precision_score(target,flat),pixel_AUROC=roc_auc_score(target,flat),AUPRO_30_hist=np.trapz(yy,xx)/.30))
    tab=pd.DataFrame(rows); tab.to_csv(out/'localization_per_image.csv',index=False)
    pos=tab[tab.y==1].copy(); pos['fixed_success']=pos.fixed_iou>=.5; pos['adaptive_success']=pos.adaptive_iou>=.5
    agg=pos.groupby('category')[['fixed_iou','adaptive_iou','fixed_success','adaptive_success']].mean().reset_index(); res=pd.DataFrame(per).merge(agg,on='category'); res.to_csv(out/'localization_per_category.csv',index=False); res.drop(columns='category').agg(['mean','std']).to_csv(out/'localization_summary.csv')

def failure_fig(root,out,d,cols,s,t,model):
    margin=model.get_booster().predict(DMatrix(d[cols].to_numpy(float)),pred_contribs=True); require(np.max(np.abs(margin.sum(axis=1)-model.predict(d[cols].to_numpy(float),output_margin=True)))<1e-4,'SHAP additivity failed')
    attr=d[['id','category','defect','y']].copy(); attr['probability']=s; attr['base_value']=margin[:,-1]
    for i,c in enumerate(cols): attr['shap_'+c]=margin[:,i]
    attr.to_csv(out/'holdout_attribution.csv',index=False)
    y=d.y.to_numpy(); pred=s>=t; err=d.assign(probability=s,prediction=pred.astype(int),error=y-s); err=err[pred!=y]; err.to_csv(out/'error_cases.csv',index=False)
    cases=pd.concat([err[err.y==0].sort_values('probability',ascending=False).head(3),err[err.y==1].sort_values('probability').head(3)])
    if not len(cases): return
    fig,axs=plt.subplots(len(cases),5,figsize=(14,2.5*len(cases)),squeeze=False,gridspec_kw={'width_ratios':[1,1,1,1,1.65]}); rec=[]
    for i,(idx,r) in enumerate(cases.iterrows()):
        ax=axs[i]; im=np.asarray(Image.open(r.path).convert('RGB').resize((224,224))); ref=np.asarray(Image.open(r.reference).convert('RGB').resize((224,224))); h=heat_for(root,r); m=mask_for(r); norm=(h-h.min())/max(float(h.max()-h.min()),1e-8)
        ax[0].imshow(im); ax[1].imshow(ref); ax[2].imshow(im); ax[2].imshow(norm,cmap='turbo',alpha=.48,vmin=0,vmax=1); ax[3].imshow(m,cmap='gray',vmin=0,vmax=1)
        for j in range(4): ax[j].axis('off')
        for b,color in [(json.loads(r.box),'cyan'),(adaptive(h),'yellow')]: ax[2].add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=color,linewidth=1.3))
        top=np.argsort(-np.abs(margin[idx,:-1]))[:5]; vals=margin[idx,top]; ax[4].barh(range(len(top)),vals,color=['#b44c42' if v>0 else '#4677a5' for v in vals]); ax[4].set_yticks(range(len(top))); ax[4].set_yticklabels([cols[k] for k in top],fontsize=8); ax[4].invert_yaxis(); ax[4].axvline(0,color='black',lw=.6)
        ax[0].set_title(f"{'FN' if r.y else 'FP'} #{r.id} {r.category}\n{r.defect} | p={s[idx]:.3f}",fontsize=9)
        for k in top: rec.append(dict(id=r.id,category=r.category,defect=r.defect,y=r.y,probability=s[idx],feature=cols[k],value=r[cols[k]],shap=margin[idx,k]))
    for j,name in enumerate(['','Reference','Map + ROI','GT mask','Top-5 SHAP (log-odds)']):
        if j: axs[0,j].set_title(name,fontsize=10)
    fig.suptitle('Holdout failures | relative heatmap colors | cyan: fixed; yellow: adaptive'); fig.tight_layout(); fig.savefig(out/'failure_cases.png',dpi=180); fig.savefig(out/'failure_cases.pdf'); plt.close(fig); pd.DataFrame(rec).to_csv(out/'failure_case_attributions.csv',index=False)

def evaluate(root,out):
    lock=readj(out/'LOCK.json'); require(not (out/'STARTED').exists(),'Holdout already started; do not rerun or tune. Inspect existing outputs.')
    require(lock['code_sha256']==sha(Path(__file__)),'Code changed after lock')
    for p,h in lock['inputs'].items(): require(sha(root/p)==h,'Input changed: '+p)
    for p,h in lock['models'].items(): require(sha(out/p)==h,'Model/threshold changed: '+p)
    f,dev,p,det,cols,params=load_dev(root); d=f[(f.split=='test')&~f.category.isin(PILOT)].copy().sort_values('id').reset_index(drop=True); y=d.y.to_numpy(); require(len(d)==282 and sum(y==1)==207 and sum(y==0)==75,'Unexpected holdout counts'); require(np.isfinite(d[cols].to_numpy(float)).all(),'Nonfinite holdout features')
    # Check required assets before opening the one-time evaluation marker.
    for r in d.itertuples():
        for path in [r.path,r.reference,root/'maps'/f'{r.id}.npy']+([r.mask] if r.y else []): require(Path(path).is_file(),'Missing asset '+str(path))
    (out/'STARTED').open('x').close(); ts=pd.read_csv(out/'thresholds.csv').set_index('arm'); pred=d[['id','path','category','defect','y']].copy(); rows=[]; cat=[]
    for arm in ARMS:
        m=joblib.load(out/(arm+'.joblib')) if arm not in ARMS[:3] else None
        s=score(m,arm,d,cols); t=float(ts.loc[arm,'threshold']); pred[arm]=s; pred[arm+'_pred']=(s>=t).astype(int); rows.append(dict(arm=arm,**ts.loc[arm].to_dict(),**metrics(y,s,t)))
        for c,g in d.groupby('category'):
            ix=g.index.to_numpy(); cat.append(dict(arm=arm,category=c,n=len(ix),**metrics(y[ix],s[ix],t)))
    pred.to_csv(out/'holdout_predictions.csv',index=False); pd.DataFrame(rows).to_csv(out/'main_results.csv',index=False); pd.DataFrame(cat).to_csv(out/'category_results.csv',index=False)
    rng=np.random.default_rng(2027); groups=[g.index.to_numpy() for _,g in d.groupby(['category','y'])]; scores=pred[ARMS].to_numpy(); diffs=np.empty((2000,len(ARMS)-1,2)); own=np.empty((2000,2))
    for i in range(2000):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]); yy=y[ix]; a=scores[ix]; ref=np.array([average_precision_score(yy,a[:,-1]),roc_auc_score(yy,a[:,-1])]); own[i]=ref
        for j in range(len(ARMS)-1): diffs[i,j]=ref-[average_precision_score(yy,a[:,j]),roc_auc_score(yy,a[:,j])]
    base=pd.DataFrame(rows).set_index('arm'); paired=[]
    for j,arm in enumerate(ARMS[:-1]):
        row=dict(baseline=arm)
        for k,metric in enumerate(['AP','AUROC']): row.update({metric+'_gain':base.loc['EVA_AD',metric]-base.loc[arm,metric],metric+'_ci_low':np.percentile(diffs[:,j,k],2.5),metric+'_ci_high':np.percentile(diffs[:,j,k],97.5)})
        paired.append(row)
    pd.DataFrame(paired).to_csv(out/'paired_bootstrap.csv',index=False); pd.DataFrame({'metric':['AP','AUROC'],'ci_low':np.percentile(own,2.5,axis=0),'ci_high':np.percentile(own,97.5,axis=0)}).to_csv(out/'eva_ci.csv',index=False)
    localization(root,out,d); failure_fig(root,out,d,cols,pred.EVA_AD.to_numpy(),float(ts.loc['EVA_AD','threshold']),joblib.load(out/'EVA_AD.joblib'))
    (out/'COMPLETE').write_text('Locked holdout evaluation completed. No model selection on holdout.\n'); print(base.to_string(),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['prepare','evaluate']); p.add_argument('--out',default='artifacts/main'); p.add_argument('--jobs',type=int,default=4); a=p.parse_args(); root=Path(a.out); out=root/'final_holdout'; out.mkdir(parents=True,exist_ok=True)
    if a.stage=='prepare': prepare(root,out,a.jobs)
    else: evaluate(root,out)
if __name__=='__main__': main()
