"""Paired explanation ablation using an Ollama vision model. No test labels in prompts."""
import argparse, base64, json, io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from PIL import Image
from .features import read, ALL

def encode(im):
    b=io.BytesIO(); Image.fromarray(im).save(b,format='PNG'); return base64.b64encode(b.getvalue()).decode()
def iou(a,b):
    if len(a)!=4 or len(b)!=4: return 0.
    x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y; return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='artifacts'); p.add_argument('--model',default='qwen2.5vl:7b'); p.add_argument('--url',default='http://localhost:11434'); p.add_argument('--limit',type=int,default=100); a=p.parse_args(); out=Path(a.out); df=pd.read_csv(out/'test_predictions.csv').sample(frac=1,random_state=42).head(a.limit); results=[]
    for r in df.to_dict('records'):
        im=read(r['path']); ref=read(r['reference']); x,y,x2,y2=json.loads(r['box']); roi=im[y:y2,x:x2]; amap=np.load(out/'maps'/f"{r['id']}.npy"); import cv2
        heat=cv2.resize(amap,(224,224)); heat=(255*heat/max(heat.max(),1e-8)).astype('uint8'); overlay=cv2.addWeighted(im,.65,cv2.applyColorMap(heat,cv2.COLORMAP_JET)[...,::-1],.35,0)
        for arm,images,extra in [('E0',[im],''),('E1',[im,overlay,roi],'Second image: detector heatmap; third: candidate ROI.'),('E2',[im,ref],'Second image: normal reference.'),('E3',[im,overlay,roi,ref],'Second: heatmap; third: ROI; fourth: normal reference.'),('E4',[im,overlay,roi,ref],'Second: heatmap; third: ROI; fourth: normal reference. Detector features (not ground truth): '+json.dumps({k:round(r[k],4) for k in ALL}))]:
            prompt=f'Inspect the first image of a {r["category"]}. {extra} Evidence may be wrong. Return JSON with anomaly (boolean), defect_type (string), bbox (four integer xyxy coordinates in first image, 224x224, or empty list), explanation (string). Describe only visible evidence; say uncertain if needed. Do not infer manufacturing root cause.'
            rec={'id':r['id'],'arm':arm,'y':r['y'],'defect':r['defect'],'status':'ok'}
            try:
                resp=requests.post(a.url+'/api/chat',json={'model':a.model,'messages':[{'role':'user','content':prompt,'images':[encode(i) for i in images]}],'stream':False,'format':'json','options':{'temperature':0,'seed':42}},timeout=180); resp.raise_for_status(); v=json.loads(resp.json()['message']['content']); rec.update({k:v.get(k) for k in ['anomaly','defect_type','bbox','explanation']});
                if not isinstance(v.get('anomaly'),bool): raise ValueError('invalid anomaly field')
                rec['correct']=int(v['anomaly']==bool(r['y'])); mask=r.get('mask'); box=v.get('bbox',[])
                if isinstance(mask,str) and Path(mask).exists() and isinstance(box,list) and len(box)==4:
                    m=np.asarray(Image.open(mask).convert('L').resize((224,224),Image.Resampling.NEAREST)); yy,xx=np.where(m>0); rec['bbox_iou']=iou(box,[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]) if len(xx) else 0
            except Exception as e: rec.update(status='error',error=str(e),correct=0)
            results.append(rec); pd.DataFrame(results).to_csv(out/'explanations.csv',index=False)
    table=pd.DataFrame(results); table.groupby('arm').agg(n=('id','size'),accuracy=('correct','mean'),errors=('status',lambda x:(x!='ok').sum())).to_csv(out/'explanation_summary.csv'); table[['id','arm','defect','defect_type','explanation']].assign(type_correct='',grounded='',unsupported_claim='').to_csv(out/'human_review.csv',index=False)
if __name__=='__main__': main()
