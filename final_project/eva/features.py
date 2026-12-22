import numpy as np
import cv2
from scipy.ndimage import label
from sklearn.neighbors import NearestNeighbors
from PIL import Image

RAW = ['visual_max','semantic_score','normal_similarity','anomaly_similarity']
GROUPS = {'spatial':['mean','std','p95','top5','area','entropy','components','largest'], 'reference':['nearest','topk','local_distance','local_global_ratio'], 'semantic':['margin','prompt_variance','roi_gap'], 'disagreement':['disagreement']}
ALL = RAW + sum(GROUPS.values(), [])

def unit(x):
    x=np.asarray(x,dtype=np.float32); return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def read(path):
    return np.asarray(Image.open(path).convert('RGB').resize((224,224)))

class Encoder:
    def __init__(self, mode='deep', device='cpu'):
        self.mode=mode; self.device=device
        if mode=='deep':
            import torch, torchvision, open_clip
            self.torch=torch
            self.net=torchvision.models.wide_resnet50_2(weights=torchvision.models.Wide_ResNet50_2_Weights.DEFAULT).eval().to(device)
            self.clip,_,self.preprocess=open_clip.create_model_and_transforms('ViT-B-32',pretrained='laion2b_s34b_b79k',device=device)
            self.clip.eval(); self.tokenizer=open_clip.get_tokenizer('ViT-B-32'); self.text={}
    def patches(self, im):
        if self.mode=='lite':
            a=cv2.resize(im,(28,28)).astype('float32')/255
            g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY); gx=cv2.Sobel(g,-1,1,0); gy=cv2.Sobel(g,-1,0,1)
            return np.concatenate([a,gx[...,None],gy[...,None]],axis=-1)
        t=self.torch; x=t.from_numpy(im.copy()).permute(2,0,1).float().to(self.device)[None]/255
        x=(x-t.tensor([.485,.456,.406],device=self.device)[None,:,None,None])/t.tensor([.229,.224,.225],device=self.device)[None,:,None,None]
        with t.inference_mode():
            n=self.net; x=n.maxpool(n.relu(n.bn1(n.conv1(x)))); x=n.layer1(x); a=n.layer2(x); b=n.layer3(a)
            a=t.nn.functional.avg_pool2d(a,3,1,1); b=t.nn.functional.avg_pool2d(b,3,1,1); b=t.nn.functional.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
            return unit(t.cat([a,b],1)[0].permute(1,2,0).cpu().numpy())
    def embed(self, im):
        if self.mode=='lite':
            return unit(cv2.resize(im,(8,8)).astype('float32').ravel()/255)
        with self.torch.inference_mode():
            return unit(self.clip.encode_image(self.preprocess(Image.fromarray(im)).unsqueeze(0).to(self.device)).float().cpu().numpy()[0])
    def scores(self, emb, category):
        if self.mode=='lite':
            # Diagnostic proxy only; never report as CLIP.
            v=float(np.std(emb)); return v,1-v,v,0.
        if category not in self.text:
            prompts=[f'a photo of a normal {category}',f'a flawless {category}',f'a photo of a defective {category}',f'a damaged {category}']
            with self.torch.inference_mode(): self.text[category]=unit(self.clip.encode_text(self.tokenizer(prompts).to(self.device)).float().cpu().numpy())
        a=self.text[category]@emb; n=float(a[:2].mean()); d=float(a[2:].mean()); return float(1/(1+np.exp(-10*(d-n)))),n,d,float(np.var(a[2:]-a[:2]))

class Bank:
    def __init__(self, enc, paths, seed=42, max_patches=12000):
        self.enc=enc; self.paths=list(paths); rng=np.random.default_rng(seed); patches=[]; embeddings=[]
        for path in self.paths:
            im=read(path); p=enc.patches(im); p=p.reshape(-1,p.shape[-1]); patches.append(p[rng.choice(len(p),min(len(p),256),replace=False)]); embeddings.append(enc.embed(im))
        p=np.concatenate(patches); p=p[rng.choice(len(p),min(len(p),max_patches),replace=False)]; self.nn=NearestNeighbors(n_neighbors=1).fit(p); self.emb=np.stack(embeddings)
        # Leave-one-reference-out calibration for map threshold and score scale.
        # Split reference patches from calibration images in caller; calibration uses independent normal images.
        self.tau=None; self.scale=None
    def map(self, im):
        p=self.enc.patches(im); return self.nn.kneighbors(p.reshape(-1,p.shape[-1]))[0].reshape(p.shape[:2])
    def calibrate(self, paths):
        maps=[self.map(read(p)) for p in paths]; self.tau=float(np.quantile(np.concatenate([m.ravel() for m in maps]),.99)); self.scale=max(float(np.quantile([m.max() for m in maps],.95)),1e-8)
    def extract(self, im, category):
        a=self.map(im); emb=self.enc.embed(im); dist=1-self.emb@emb; idx=int(np.argmin(dist)); ref=read(self.paths[idx]); s,n,d,var=self.enc.scores(emb,category)
        mask=a>self.tau; lab,k=label(mask); counts=np.bincount(lab.ravel())[1:]; flat=a.ravel(); mass=flat/ max(flat.sum(),1e-8); entropy=float(-(mass*np.log(np.maximum(mass,1e-12))).sum()/np.log(len(flat)))
        # Fixed-size crop centered on peak, mapped back to original coordinates.
        y,x=np.unravel_index(a.argmax(),a.shape); cy=int((y+.5)*224/a.shape[0]); cx=int((x+.5)*224/a.shape[1]); x0=max(0,min(168,cx-28)); y0=max(0,min(168,cy-28)); box=[x0,y0,x0+56,y0+56]; roi=im[y0:y0+56,x0:x0+56]; rr=ref[y0:y0+56,x0:x0+56]
        re=self.enc.embed(roi); local=float(1-re@self.enc.embed(rr)); rs=self.enc.scores(re,category)[0]; nearest=max(0,float(dist[idx])); visual=float(a.max());
        values=[visual,s,n,d,float(flat.mean()),float(flat.std()),float(np.quantile(flat,.95)),float(np.sort(flat)[-max(1,int(.05*len(flat))):].mean()),float(mask.mean()),entropy,float(k),float(counts.max()/max(mask.sum(),1)) if k else 0.,nearest,float(np.sort(dist)[:min(5,len(dist))].mean()),local,local/max(nearest,1e-5),d-n,var,rs-s,abs(visual/(visual+self.scale)-s)]
        return dict(zip(ALL,values)),a,box,str(self.paths[idx])
