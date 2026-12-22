"""Generate toy dataset for software smoke tests; not research evidence."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='toy_data'); a=p.parse_args(); root=Path(a.out)/'toy'; rng=np.random.default_rng(42)
    for split,n in [('train/good',12),('test/good',40),('test/scratch',40)]:
        d=root/split; d.mkdir(parents=True,exist_ok=True)
        for i in range(n):
            im=np.clip(rng.normal(130,8,(224,224,3)),0,255).astype('uint8'); mask=np.zeros((224,224),dtype='uint8')
            if split.endswith('scratch'):
                x,y=rng.integers(30,160,2); im[y:y+35,x:x+8]=20; mask[y:y+35,x:x+8]=255; m=root/'ground_truth'/'scratch'; m.mkdir(parents=True,exist_ok=True); Image.fromarray(mask).save(m/f'{i:03}_mask.png')
            Image.fromarray(im).save(d/f'{i:03}.png')
if __name__=='__main__': main()
