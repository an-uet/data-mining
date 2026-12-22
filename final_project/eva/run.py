import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, recall_score, confusion_matrix
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from .features import Encoder, Bank, read, RAW, GROUPS, ALL

def dump(p,obj): Path(p).write_text(json.dumps(obj,indent=2,default=lambda x: x.item() if hasattr(x,'item') else str(x)))
def manifest(root,out):
    rows=[]
    for c in sorted(Path(root).iterdir()):
        if not (c/'train'/'good').exists(): continue
        for d in sorted((c/'test').iterdir()):
            if not d.is_dir(): continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() not in ['.png','.jpg','.jpeg','.bmp']: continue
                mask=c/'ground_truth'/d.name/(p.stem+'_mask.png')
                rows.append(dict(path=str(p.resolve()),category=c.name,defect=d.name,y=int(d.name!='good'),mask=str(mask.resolve()) if mask.exists() else ''))
    df=pd.DataFrame(rows); assert len(df)>0,'No MVTec-style data found'
    strata=df.category+'_'+df.y.astype(str); a,b=train_test_split(df,test_size=.2,random_state=42,stratify=strata); df['split']='dev'; df.loc[b.index,'split']='test'; df['id']=np.arange(len(df)); df.to_csv(out/'manifest.csv',index=False); return df

def extract(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); (out/'maps').mkdir(exist_ok=True)
    df=manifest(args.data,out); enc=Encoder(args.mode,args.device); records=[]
    for category,group in df.groupby('category'):
        paths=sorted(p for p in (Path(args.data)/category/'train'/'good').iterdir() if p.suffix.lower() in ['.png','.jpg','.jpeg','.bmp']); rng=np.random.default_rng(42); rng.shuffle(paths); n=max(1,len(paths)//5); assert len(paths)>n
        bank=Bank(enc,paths[n:],max_patches=args.max_patches); bank.calibrate(paths[:n]); print(category,flush=True)
        for row in group.to_dict('records'):
            f,a,box,ref=bank.extract(read(row['path']),category); np.save(out/'maps'/f"{row['id']}.npy",a); records.append({**row,**f,'box':json.dumps(box),'reference':ref})
    pd.DataFrame(records).to_csv(out/'features.csv',index=False); dump(out/'extraction.json',vars(args))

def metrics(y,p,t):
    pred=p>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); return dict(ap=average_precision_score(y,p),auc=roc_auc_score(y,p),f1=f1_score(y,pred,zero_division=0),recall=recall_score(y,pred),fpr=fp/max(tn+fp,1),threshold=float(t))
def threshold(y,p):
    candidates=np.unique(np.r_[0,p,1]); valid=[t for t in candidates if recall_score(y,p>=t)>=.95]; return max(valid) if valid else 0.
def boot(y,p,q,n=2000):
    rng=np.random.default_rng(42); y=np.asarray(y); pos=np.where(y==1)[0]; neg=np.where(y==0)[0]; d=[]
    for _ in range(n):
        i=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]; d.append(average_precision_score(y[i],p[i])-average_precision_score(y[i],q[i]))
    return np.quantile(d,[.025,.975]).tolist()
def xgb(): return XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,n_jobs=2,random_state=42,eval_metric='logloss')
def evaluate(args):
    import joblib
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    out=Path(args.out); df=pd.read_csv(out/'features.csv'); dev=df[df.split=='dev'].reset_index(drop=True); test=df[df.split=='test'].reset_index(drop=True); y=dev.y.to_numpy(); yt=test.y.to_numpy(); folds=list(StratifiedKFold(5,shuffle=True,random_state=42).split(dev,dev.category+'_'+dev.y.astype(str)))
    # Training-side EDA only.
    dev[ALL+['y']].corr(method='spearman').to_csv(out/'spearman.csv'); mi=mutual_info_classif(dev[ALL],y,random_state=42); pd.DataFrame({'feature':ALL,'mi':mi}).to_csv(out/'mutual_information.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4)); ax.boxplot([dev.loc[dev.y==0,'visual_max'],dev.loc[dev.y==1,'visual_max']],labels=['normal','anomaly']); ax.set_ylabel('Visual score'); fig.savefig(out/'eda.png',dpi=150); plt.close(fig)
    # Nested tuning: outer folds estimate CV, inner folds choose hyperparameters. Same search budget across XGB arms.
    params={'n_estimators':[50,100,200],'max_depth':[2,3,4],'learning_rate':[.03,.1],'reg_lambda':[1,5]}
    arms={'majority':(None,[]),'visual_score':(None,['visual_max']),'semantic_score':(None,['semantic_score']),'lr_raw':(make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),RAW),'rf_raw':(RandomForestClassifier(n_estimators=150,random_state=42,n_jobs=2),RAW),'A_raw':(xgb(),RAW),'B_topk':(xgb(),ALL),'C_full':(xgb(),ALL)}
    for g,cols in GROUPS.items(): arms['C_without_'+g]=(xgb(),[f for f in ALL if f not in cols])
    results=[]; preds={}; cv_scores={}; models={}
    from sklearn.feature_selection import SelectKBest
    from functools import partial
    for name,(model,cols) in arms.items():
        def fit(train, target):
            if model is None: return None
            m=clone(model)
            if name=='B_topk': m=make_pipeline(SelectKBest(partial(mutual_info_classif,random_state=42),k=8),m)
            if name.startswith(('A_','B_','C_')):
                prefix='xgbclassifier__' if name=='B_topk' else ''; search=RandomizedSearchCV(m,{prefix+k:v for k,v in params.items()},n_iter=args.search,scoring='average_precision',cv=3,random_state=42,n_jobs=1); search.fit(train[cols],target); return search.best_estimator_
            return m.fit(train[cols],target)
        def predict(m,train,target,frame):
            if m is not None: return m.predict_proba(frame[cols])[:,1]
            if not cols: return np.full(len(frame),target.mean())
            # Fixed monotone score mapping using training distribution.
            s=np.sort(train[cols[0]].to_numpy()); return np.searchsorted(s,frame[cols[0]].to_numpy(),side='right')/len(s)
        oof=np.zeros(len(dev)); aps=[]
        for tr,va in folds:
            m=fit(dev.iloc[tr],y[tr]); p=predict(m,dev.iloc[tr],y[tr],dev.iloc[va]); oof[va]=p; aps.append(average_precision_score(y[va],p))
        t=threshold(y,oof); m=fit(dev,y); p=predict(m,dev,y,test); preds[name]=p; cv_scores[name]=np.mean(aps); models[name]=m; results.append({'method':name,'cv_ap_mean':np.mean(aps),'cv_ap_std':np.std(aps,ddof=1),**metrics(yt,p,t)}); print(name,results[-1],flush=True)
    pd.DataFrame(results).to_csv(out/'results.csv',index=False); strongest=max([k for k in arms if not k.startswith('C_')],key=cv_scores.get); dump(out/'significance.json',{'baseline_selected_on_cv':strongest,'paired_ap_ci':boot(yt,preds['C_full'],preds[strongest])}); joblib.dump(models['C_full'],out/'model.joblib')
    test['probability']=preds['C_full']; test['error']=abs(test.y-test.probability); test.to_csv(out/'test_predictions.csv',index=False); test.nlargest(3,'error').to_csv(out/'error_cases.csv',index=False)
    # Held-out importance, bootstrap over paired predictions from repeated permutations.
    rng=np.random.default_rng(42); base=preds['C_full']; imp=[]
    for f in ALL:
        q=test[ALL].copy(); q[f]=rng.permutation(q[f]); p=models['C_full'].predict_proba(q)[:,1]; lo,hi=boot(yt,base,p,n=300); imp.append({'feature':f,'ap_drop':average_precision_score(yt,base)-average_precision_score(yt,p),'ci_low':lo,'ci_high':hi})
    pd.DataFrame(imp).to_csv(out/'importance.csv',index=False)
    slices=[]
    for c,g in test.groupby('category'):
        if g.y.nunique()==2: slices.append({'category':c,'n':len(g),'ap':average_precision_score(g.y,g.probability),'auc':roc_auc_score(g.y,g.probability)})
    pd.DataFrame(slices).to_csv(out/'slices.csv',index=False)
    dump(out/'folds.json',[{'train':dev.iloc[t].id.tolist(),'validation':dev.iloc[v].id.tolist()} for t,v in folds])

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['extract','evaluate']); p.add_argument('--data'); p.add_argument('--out',default='artifacts'); p.add_argument('--mode',choices=['deep','lite'],default='deep'); p.add_argument('--device',default='cpu'); p.add_argument('--max-patches',type=int,default=12000); p.add_argument('--search',type=int,default=8); a=p.parse_args(); (extract if a.stage=='extract' else evaluate)(a)
if __name__=='__main__': main()
