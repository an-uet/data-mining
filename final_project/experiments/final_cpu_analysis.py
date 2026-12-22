"""Development-only audit, sensitivity, category ablation and failure figures."""
import argparse, hashlib, itertools, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='artifacts/main')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--skip-sensitivity', action='store_true')
    args = parser.parse_args()
    root = Path(args.out)
    out = root/'final_cpu_analysis'
    out.mkdir(parents=True, exist_ok=True)
    (out/'COMPLETE').unlink(missing_ok=True) if hasattr(Path, 'unlink') else None
    cfg = json.loads((root/'extraction.json').read_text())
    det = json.loads((root/'detector_config.json').read_text())
    fm = json.loads((root/'oof_models/manifest.json').read_text())
    cols = fm['features']; params = fm['parameters']; excluded = det['excluded_categories']
    assert len(cols)==20 and len(set(cols))==20
    assert all(params[k]==det[k] for k in ['n_estimators','max_depth','learning_rate','reg_lambda','random_state'])
    f = pd.read_csv(root/'features.csv'); m = pd.read_csv(root/'manifest.csv')
    a = pd.read_csv(root/'oof_feature_attribution.csv')
    p = pd.read_csv(root/'paired_comparison/oof_predictions.csv')
    for frame in [f,m,a,p]: assert frame.id.is_unique
    keys = ['id','path','category','defect','y','split']
    pd.testing.assert_frame_equal(f[keys].sort_values('id').reset_index(drop=True),m[keys].sort_values('id').reset_index(drop=True),check_dtype=False)
    scope = f[~f.category.isin(excluded)].copy()
    dev = scope[scope.split=='dev'].copy(); test = scope[scope.split=='test'].copy()
    assert len(dev)==1133 and len(a)==len(dev) and len(p)==len(dev)
    assert set(a.id)==set(p.id)==set(dev.id)
    assert np.isfinite(dev[cols].to_numpy(float)).all()
    assert set(dev.y)=={0,1} and set(dev.category)==set(test.category)
    assert not set(dev.id)&set(test.id)
    assert f.path.is_unique
    data = dev.merge(a[['id','fold','probability']+[f'shap_{c}' for c in cols]],on='id',validate='one_to_one').sort_values('id').reset_index(drop=True)
    check = data[['id','y','category','fold','probability']].merge(p,on='id',suffixes=('_a','_p'),validate='one_to_one')
    for k in ['y','category','fold']: assert (check[k+'_a']==check[k+'_p']).all()
    assert np.allclose(check.probability,check.EVA_AD,atol=1e-10,rtol=0)
    X=data[cols].to_numpy(float); y=data.y.to_numpy(); fold=data.fold.to_numpy()
    assert set(fold)==set(range(5))
    for k in range(5):
        model=joblib.load(root/'oof_models'/f'fold_{k}.joblib')
        va=fold==k
        assert np.max(np.abs(model.predict_proba(X[va])[:,1]-data.probability.to_numpy()[va]))<1e-5
        spec=next(z for z in fm['folds'] if z['fold']==k)
        assert set(spec['train_ids'])==set(data.id[~va]) and set(spec['validation_ids'])==set(data.id[va])
    # Holdout is inspected only for identity/path/content overlap, not scores or metrics.
    suffixes={'.png','.jpg','.jpeg','.bmp'}
    inventory=[]; issues=[]; hash_cache={}
    def register(path,role,category,image_id=None):
        path=Path(path).resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        if path not in hash_cache: hash_cache[path]=digest(path)
        inventory.append(dict(path=str(path),role=role,category=category,id=image_id,sha256=hash_cache[path]))
        return path
    for c,g in scope.groupby('category'):
        paths=sorted(x for x in (Path(cfg['data'])/c/'train'/'good').iterdir() if x.suffix.lower() in suffixes)
        np.random.default_rng(42).shuffle(paths); n=max(1,len(paths)//5)
        assert len(paths)>n
        bank={register(x,'bank',c) for x in paths[n:]}
        cal={register(x,'calibration',c) for x in paths[:n]}
        assert not bank&cal
        for r in g.itertuples():
            path=register(r.path,r.split,c,r.id)
            assert path not in bank|cal
            if Path(r.reference).resolve() not in bank: issues.append(f'Invalid reference: {r.id}')
            if not (root/'maps'/f'{r.id}.npy').is_file(): issues.append(f'Missing map: {r.id}')
            if r.y==1 and (pd.isna(r.mask) or not Path(r.mask).is_file()): issues.append(f'Missing anomaly mask: {r.id}')
    inv=pd.DataFrame(inventory); inv.to_csv(out/'image_inventory.csv',index=False)
    duplicates=[]
    for h,g in inv.groupby('sha256'):
        if len(g)>1:
            roles=set(g.role)
            cross=len(roles)>1
            duplicates.append(g.assign(cross_role=cross))
            if cross: issues.append(f'Exact-byte duplicate across roles: {h}: {sorted(roles)}')
    dup=pd.concat(duplicates,ignore_index=True) if duplicates else pd.DataFrame(columns=list(inv.columns)+['cross_role'])
    dup.to_csv(out/'exact_duplicates.csv',index=False)
    audit=dict(status='PASS' if not issues else 'FAIL',development_n=len(dev),holdout_n=len(test),development_counts=dev.y.value_counts().to_dict(),holdout_counts=test.y.value_counts().to_dict(),duplicate_rows=len(dup),issues=issues,scope='12 categories; exact-byte hashes only; no holdout predictions evaluated')
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    print('AUDIT',json.dumps(audit,indent=2),flush=True)
    if issues: raise RuntimeError('Audit failed; inspect audit.json before continuing')
    # Category slices on cached OOF scores; no fitting.
    rows=[]
    methods=['B6_raw_XGB','B7_MI_top8','B8_raw_spatial','EVA_AD']
    for c,g in p.groupby('category'):
        row=dict(category=c,n=len(g),normal=int((g.y==0).sum()),anomaly=int((g.y==1).sum()))
        for method in methods:
            row[method+'_AP']=average_precision_score(g.y,g[method]); row[method+'_AUROC']=roc_auc_score(g.y,g[method])
        for method in methods[:-1]:
            for metric in ['AP','AUROC']: row['gain_vs_'+method+'_'+metric]=row['EVA_AD_'+metric]-row[method+'_'+metric]
        rows.append(row)
    slices=pd.DataFrame(rows); slices.to_csv(out/'slice_ablation.csv',index=False)
    print('\nSLICE ABLATION\n',slices[['category','B6_raw_XGB_AUROC','B7_MI_top8_AUROC','EVA_AD_AUROC','gain_vs_B6_raw_XGB_AUROC']].to_string(index=False),flush=True)
    # Failure cases: three diverse FP and three diverse FN, selected previously.
    ids=[1036,1668,1531,225,489,1205]
    cases=data.set_index('id').loc[ids].reset_index(); roi=pd.read_csv(root/'explanation_roi_oof.csv')
    roi=roi.set_index('id'); t=det['threshold']; records=[]
    fig,axs=plt.subplots(len(cases),5,figsize=(14,15),gridspec_kw={'width_ratios':[1,1,1,1,1.65]})
    def image(path): return np.asarray(Image.open(path).convert('RGB').resize((224,224)))
    for i,r in enumerate(cases.to_dict('records')):
        ident=r['id']; im=image(r['path']); ref=image(r['reference']); amap=np.load(root/'maps'/f'{ident}.npy')
        heat=np.asarray(Image.fromarray(amap.astype('float32')).resize((224,224),Image.BILINEAR)); heat=(heat-heat.min())/max(float(heat.max()-heat.min()),1e-12)
        mask=np.zeros((224,224),dtype=np.uint8) if r['y']==0 else np.asarray(Image.open(r['mask']).convert('L').resize((224,224),Image.NEAREST))
        ax=axs[i]; ax[0].imshow(im); ax[1].imshow(ref); ax[2].imshow(im); ax[2].imshow(heat,cmap='turbo',alpha=.48,vmin=0,vmax=1); ax[3].imshow(mask,cmap='gray',vmin=0,vmax=255)
        for j in range(4): ax[j].axis('off')
        b=json.loads(r['box']); ax[2].add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='cyan',linewidth=1.3))
        if ident in roi.index:
            q=roi.loc[ident]; assert int(q['fold'])==r['fold']; b=json.loads(q['explanation_box']); ax[2].add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='yellow',linewidth=1.3))
        top=sorted(cols,key=lambda c:abs(r['shap_'+c]),reverse=True)[:5]; vals=[r['shap_'+c] for c in top]
        ax[4].barh(range(len(top)),vals,color=['#b44c42' if v>0 else '#4677a5' for v in vals]); ax[4].set_yticks(range(len(top))); ax[4].set_yticklabels(top,fontsize=8); ax[4].invert_yaxis(); ax[4].axvline(0,color='black',lw=.6); ax[4].tick_params(axis='x',labelsize=8)
        pred=int(r['probability']>=t); assert pred!=r['y']; kind='FP' if pred else 'FN'
        ax[0].set_title(f"{kind} #{ident} {r['category']}\n{r['defect']} | p={r['probability']:.3f}",fontsize=9)
        for c in top: records.append(dict(id=ident,category=r['category'],defect=r['defect'],y=r['y'],probability=r['probability'],prediction=pred,error=r['y']-r['probability'],feature=c,value=r[c],shap=r['shap_'+c]))
    for j,s in enumerate(['','Normal reference','Map + ROI','Ground truth','Top-5 SHAP (log-odds)']):
        if j: axs[0,j].set_title(s,fontsize=10)
    fig.suptitle('Development failure cases | cyan: fixed ROI; yellow: adaptive ROI when available',fontsize=13); fig.tight_layout(rect=[0,0,1,.97]); fig.savefig(out/'failure_cases.png',dpi=200,bbox_inches='tight'); fig.savefig(out/'failure_cases.pdf',bbox_inches='tight'); plt.close(fig)
    pd.DataFrame(records).to_csv(out/'failure_case_attributions.csv',index=False)
    # Sensitivity only: do not select/rewrite detector or threshold.
    if not args.skip_sensitivity:
        rows=[]
        for trees,depth,lr,reg in itertools.product([50,100,200],[2,3,4],[.03,.05,.1],[1,5]):
            setting=dict(n_estimators=trees,max_depth=depth,learning_rate=lr,reg_lambda=reg)
            ap=[]; auc=[]
            for k in range(5):
                tr=fold!=k; va=~tr
                model=XGBClassifier(**{**params,**setting,'n_jobs':args.jobs}); model.fit(X[tr],y[tr]); pred=model.predict_proba(X[va])[:,1]
                ap.append(average_precision_score(y[va],pred)); auc.append(roc_auc_score(y[va],pred))
            row=dict(**setting,locked=all(setting[k]==params[k] for k in setting),mean_AP=np.mean(ap),std_AP=np.std(ap,ddof=1),mean_AUROC=np.mean(auc),std_AUROC=np.std(auc,ddof=1))
            rows.append(row); pd.DataFrame(rows).to_csv(out/'sensitivity_partial.csv',index=False)
            print('SENSITIVITY',len(rows),'/54',row,flush=True)
        result=pd.DataFrame(rows).sort_values('mean_AP',ascending=False); result.to_csv(out/'sensitivity.csv',index=False)
        locked=result[result.locked]; assert len(locked)==1
        print('\nTOP 5\n',result.head().to_string(index=False)); print('\nLOCKED\n',locked.to_string(index=False))
    (out/'COMPLETE').write_text('Development analysis completed; sensitivity skipped='+str(args.skip_sensitivity)+'\n')
    print('Completed:',out)

if __name__=='__main__': main()
