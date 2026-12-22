import numpy as np
from eva.features import Encoder, Bank, ALL
from eva.reason import iou
from PIL import Image

def test_features(tmp_path):
    rng=np.random.default_rng(42); paths=[]
    for i in range(4):
        p=tmp_path/f'{i}.png'; Image.fromarray(rng.integers(0,255,(224,224,3),dtype=np.uint8)).save(p); paths.append(p)
    b=Bank(Encoder('lite'),paths[:3],max_patches=300); b.calibrate(paths[3:]); f,a,box,ref=b.extract(np.zeros((224,224,3),dtype=np.uint8),'test'); assert list(f)==ALL and np.isfinite(list(f.values())).all(); assert a.shape==(28,28)
def test_iou(): assert iou([0,0,10,10],[0,0,10,10])==1
