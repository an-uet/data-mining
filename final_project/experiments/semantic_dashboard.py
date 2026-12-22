"""Local, arm-masked review of cached EVA-AD explanations. No inference."""
import argparse, ast, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import binomtest
import streamlit as st

p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts/main'); p.add_argument('--run-name',default='explanation_v4_benchmark'); p.add_argument('--reviewer',default='reviewer1'); args=p.parse_args()
root=Path(args.out); exp=root/args.run_name
st.set_page_config(page_title='EVA-AD semantic review',layout='wide')
RUBRIC={
 'type_correct':('Defect characterization', ['0 — Wrong / absent','1 — Compatible but generic','2 — Correct and specific']),
 'visual_grounding':('Visual grounding',['0 — Unsupported / wrong','1 — Partly supported','2 — Supported by actual image']),
 'rationale_consistency':('Decision rationale',['0 — Wrong / missing','1 — Partially explains decision','2 — Correctly explains evidence and decision']),
 'counter_evidence_interpretation':('Opposing evidence',['0 — Ignored / wrong','1 — Mentioned only','2 — Correctly interpreted','N/A — No opposing SHAP supplied']),
 'unsupported_claim':('Unsupported claim',['0 — None identified','1 — At least one unsupported claim']),
 'uncertainty_appropriate':('Uncertainty',['0 — Inappropriate or missing when needed','1 — Appropriate'])}

def load():
 r=pd.read_csv(exp/'semantic_review_120.csv',keep_default_na=False); k=pd.read_csv(exp/'semantic_review_key.csv'); f=pd.read_csv(root/'features.csv'); e=pd.read_csv(exp/'explanations.csv',keep_default_na=False)
 assert len(r)==len(k)==120 and r.review_id.is_unique and k.review_id.is_unique
 assert r[['review_id','id']].merge(k,on=['review_id','id'],validate='one_to_one').shape[0]==120
 assert r.id.nunique()==24 and (r.groupby('id').size()==5).all()
 assert set(k.arm)=={'V4','R0','R1','R2','R3'} and not k.duplicated(['id','arm']).any()
 assert (r.drop_duplicates('id').groupby(['category','y']).size()==1).all()
 assert not e.duplicated(['id','arm']).any()
 assert len(k.merge(e,on=['id','arm']))==120
 f=f[(f.split=='dev') & ~f.category.isin(['bottle','carpet','hazelnut'])].set_index('id',verify_integrity=True)
 assert set(r.id)<=set(f.index)
 for x in r.itertuples():
  a=f.loc[x.id]; assert int(a.y)==int(x.y) and a.category==x.category and a.defect==x.defect
 return r,k,f,e

def box(s):
 b=ast.literal_eval(str(s)); assert len(b)==4; b=list(map(int,b)); assert 0<=b[0]<b[2]<=224 and 0<=b[1]<b[3]<=224; return b

def rgb(path):
 with Image.open(path) as im: return im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)

@st.cache_data(show_spinner=False)
def visuals(path,ref,mask,y,map_path,b):
 q=rgb(path); n=rgb(ref); a=np.load(map_path); assert a.shape==(28,28) and np.isfinite(a).all()
 a=np.array(Image.fromarray(a.astype('float32')).resize((224,224),Image.Resampling.BILINEAR)); a=(a-a.min())/max(float(a.max()-a.min()),1e-8)
 # Reconstructed display, not exact VLM input; use a documented relative heat scale.
 import matplotlib.cm as cm
 heat=Image.fromarray((cm.get_cmap('jet')(a)[...,:3]*255).astype('uint8')); overlay=Image.blend(q,heat,.45); ImageDraw.Draw(overlay).rectangle((b[0],b[1],b[2]-1,b[3]-1),outline='white',width=2)
 if y:
  with Image.open(mask) as m: gt=m.convert('L').resize((224,224),Image.Resampling.NEAREST).point(lambda v:255 if v else 0)
 else: gt=Image.new('L',(224,224))
 def crop(path):
  with Image.open(path) as im:
   w,h=im.size; z=im.convert('RGB').crop((int(b[0]*w/224),int(b[1]*h/224),int(np.ceil(b[2]*w/224)),int(np.ceil(b[3]*h/224)))); z.thumbnail((448,448)); return z
 return [q,n,overlay,q.crop(tuple(b)),gt,crop(path),crop(ref)]

def atomic(df,path):
 tmp=path.with_suffix('.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,path)

def stats(scores,key):
 d=scores.merge(key,on=['review_id','id'],validate='one_to_one'); metrics=list(RUBRIC)
 for c in metrics: d[c]=pd.to_numeric(d[c],errors='coerce')
 rows=[]
 for arm,g in d.groupby('arm'):
  for subset,h in [('all',g),('anomaly',g[g.y==1]),('normal',g[g.y==0])]:
   for c in metrics:
    rows.append(dict(arm=arm,subset=subset,metric=c,n=h[c].count(),mean=h[c].mean()))
 summary=pd.DataFrame(rows); pairs=[]; rng=np.random.default_rng(2027)
 for a,b in [('R0','V4'),('R1','R0'),('R2','R1'),('R3','R2')]:
  for c in metrics:
   w=d.pivot(index='id',columns='arm',values=c)[[a,b]].dropna(); delta=(w[a]-w[b]).to_numpy(); n=len(delta)
   if not n: continue
   # Resample image pairs within label, preserving the balanced sample composition.
   labels=d.drop_duplicates('id').set_index('id').loc[w.index,'y'].to_numpy(); boot=np.zeros(2000)
   for label in np.unique(labels):
    v=delta[labels==label]; boot+=rng.choice(v,(2000,len(v)),replace=True).sum(axis=1)/n
   win=int((delta>0).sum()); loss=int((delta<0).sum())
   pairs.append(dict(arm=a,baseline=b,metric=c,n=n,mean_difference=delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),higher=win,lower=loss,sign_test_p=binomtest(win,win+loss,.5).pvalue if win+loss else 1.))
 return summary,pd.DataFrame(pairs)

st.title('EVA-AD · Semantic explanation review')
try: r,k,f,e=load()
except Exception as exc: st.error('Input validation failed: '+str(exc)); st.stop()
if not args.reviewer.replace('_','').replace('-','').isalnum(): st.error('Invalid reviewer name'); st.stop()
folder=exp/'semantic_scores'; folder.mkdir(exist_ok=True)
path=folder/(args.reviewer+'.csv'); fingerprint=hashlib.sha256((exp/'semantic_review_120.csv').read_bytes()+(exp/'semantic_review_key.csv').read_bytes()).hexdigest(); stamp=folder/(args.reviewer+'.sha256')
if stamp.exists() and stamp.read_text()!=fingerprint: st.error('Review inputs changed; use a new reviewer name.'); st.stop()
if path.exists() and not stamp.exists(): st.error('Missing review fingerprint; restore original fingerprint.'); st.stop()
stamp.write_text(fingerprint)
cols=['review_id','id','y']+list(RUBRIC)+['review_notes']
scores=pd.read_csv(path,keep_default_na=False) if path.exists() else pd.DataFrame(columns=cols)
assert scores.review_id.is_unique and set(scores.review_id)<=set(r.review_id)
completed=set(scores.review_id); pending=r[~r.review_id.isin(completed)]
st.progress(len(completed)/len(r)); st.caption(f'{len(completed)} / {len(r)} saved · reviewer: {args.reviewer} · arm labels hidden')
with st.sidebar:
 st.header('Review guide'); st.write('Score the generated text, not the detector accuracy. Use actual query and GT for defect correctness. Heatmap colors are artificial. Reference crops are not registered. Do not infer manufacturing causes. For normal images, a correct specific description of normal appearance earns 2. For uncertainty, an empty field is a failure when uncertainty is warranted. N/A only if no opposing contribution was supplied; if supplied but omitted in rationale score 0.')
 st.write('For rationale, judge against information supplied to that explanation; no SHAP is required for V4/R0. An unsupported claim flag is worse when higher.')
 st.download_button('Download saved scores',scores.to_csv(index=False),'semantic_scores.csv')
if len(completed)==len(r):
 st.success('Review complete. Arm mapping can now be revealed.')
 if st.checkbox('Reveal arm-level results'):
  s,t=stats(scores,k); atomic(s,folder/(args.reviewer+'_summary.csv')); atomic(t,folder/(args.reviewer+'_paired.csv'))
  st.dataframe(s[s.subset=='all'].pivot(index='arm',columns='metric',values='mean')); st.dataframe(t)
  st.caption('Pointwise 95% paired bootstrap intervals, conditional on this sample and reviewer; sign-test p-values unadjusted. N/A excluded. Higher unsupported_claim is worse.')
  st.download_button('Download summary',s.to_csv(index=False),'semantic_summary.csv'); st.download_button('Download paired comparisons',t.to_csv(index=False),'semantic_paired.csv')
options=r.review_id.tolist(); default=int(pending.review_id.iloc[0]) if len(pending) else int(options[0]);
if 'current' not in st.session_state: st.session_state.current=default
if st.button('Next unreviewed',disabled=pending.empty): st.session_state.current=default
rid=st.selectbox('Review ID',options,key='current',format_func=lambda x:f'{x}'+(' — saved' if x in completed else ''))
x=r.set_index('review_id').loc[rid]; a=f.loc[int(x.id)]; match=k[k.review_id==rid].iloc[0]; actual=e[(e.id==x.id)&(e.arm==match.arm)].iloc[0]
st.subheader(f'Image {x.id} · {x.category} · ground truth: {x.defect}'); st.write(f'Detector: {x.detector_prediction} · score {float(x.classifier_score):.6f}')
try:
 ims=visuals(str(a.path),str(a.reference),str(a['mask']),int(x.y),str(root/'maps'/f'{x.id}.npy'),box(x.explanation_bbox))
except Exception as exc: st.error('Cannot load visual evidence: '+str(exc)); st.stop()
for c,im,title in zip(st.columns(4),ims[:4],['Query','Normal reference','Relative heatmap + ROI','Query ROI']): c.image(im,caption=title,use_column_width=True)
for c,im,title in zip(st.columns(3),ims[4:],['Ground truth mask (review only)','Native query crop','Native reference crop (unaligned)']): c.image(im,caption=title,use_column_width=True)
st.caption('Heatmap reconstructed with per-image min-max colors for review; not guaranteed pixel-identical to original VLM overlay.')
for name in ['defect_type','visual_explanation','decision_rationale','uncertainty','visual_support','cited_features']:
 st.markdown('**'+name.replace('_',' ').title()+'**'); st.text(str(x[name]) or '(empty)')
# Show supplied attribution evidence, without arm name or ranking label. R1 received all 20.
attrs=pd.read_csv(root/'oof_feature_attribution.csv'); ar=attrs[attrs.id==x.id].iloc[0]
if match.arm in ['R1','R2','R3']:
 if match.arm=='R1': supplied=[{'feature':c[5:],'shap_value':float(ar[c])} for c in attrs if c.startswith('shap_')]
 else: supplied=ast.literal_eval(str(actual.deterministic_attributions))
 st.write('Supplied signed evidence (log-odds)'); st.dataframe(pd.DataFrame(supplied))
else: supplied=[]
if match.arm!='V4': st.write('Feature values supplied'); st.dataframe(pd.DataFrame([{'feature':c[5:],'value':a[c[5:]]} for c in attrs if c.startswith('shap_')]))
old=scores[scores.review_id==rid]; old=old.iloc[0].to_dict() if len(old) else {}
with st.form('score_'+str(rid)):
 vals={}
 for c,(title,opts) in RUBRIC.items():
  available=['Choose…']+opts
  # If SHAP opposing contribution exists, N/A is not allowed.
  if c=='counter_evidence_interpretation':
   opposing=any(float(z['shap_value'])<0 if str(x.detector_prediction).lower()=='true' else float(z['shap_value'])>0 for z in supplied)
   available=['Choose…']+(opts[:3] if opposing else opts[3:])
  prev=str(old.get(c,'')); idx=next((i for i,o in enumerate(available) if o.split(' — ')[0]==prev),0)
  vals[c]=st.radio(title,available,index=idx,horizontal=True).split(' — ')[0]
 notes=st.text_area('Review notes (optional)',value=str(old.get('review_notes','')))
 if st.form_submit_button('Save rating'):
  if 'Choose…' in vals.values(): st.error('Please score every criterion.')
  else:
   new=dict(review_id=int(rid),id=int(x.id),y=int(x.y),review_notes=notes,**vals)
   scores=pd.concat([scores[scores.review_id!=rid],pd.DataFrame([new])],ignore_index=True); atomic(scores,path); st.success('Saved. Click Next unreviewed to continue.'); st.experimental_rerun() if not hasattr(st,'rerun') else st.rerun()
