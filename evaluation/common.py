import os;os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import sys,json,glob,gc,time,random,pickle,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,tensorflow as tf,keras,cv2
from keras import layers,ops
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import *
W='./';RRD=W+'run/'
C=json.load(open(glob.glob(W+'pkg/*/04_Notebooks/*adaptive_CPU_executed.ipynb')[0]))['cells']
src=lambda i:''.join(C[i]['source'])
o=pd.read_pickle(W+'o.pkl');N=595;NV=8;IMG=224;N_FOLDS=5;EPOCHS=120;LOG_EVERY=1000;BATCH=32;SEED=42;SEEDS=[42,43,44];MODEL='H-LCDTNet-B'
IDX=np.arange(N);Y=o.y_true.values.astype('float32');yt=Y.astype(int)
groups=o.person.values.copy();folds=o.fold.values.copy()
def merge():
    """Same photo filed under two person numbers: one person, one fold."""
    P=[(1,20),(2,27),(3,28),(4,29),(5,33),(7,36),(10,34),(41,50)]
    import itertools
    best=None;h=Y==0
    for ch in itertools.product((0,1),repeat=len(P)):
        f=folds.copy()
        for (a,b),c in zip(P,ch): f[np.isin(groups,(a,b))]=folds[groups==(a,b)[c]][0]
        n=np.bincount(f[h],minlength=6)[1:];k=(n.max()-n.min(),n.std(),ch)
        if best is None or k<best[0]: best=(k,f)
    folds[:]=best[1]
    for a,b in P+[(31,51)]: groups[groups==b]=a
    return best[0]
def set_seed(s=SEED): random.seed(s);np.random.seed(s);tf.random.set_seed(s)
HP=dict(width=192,dropout=.4,lr=1e-3,wd=1e-4,hc=True)
F={b:{k:np.load(RRD+f'{a}{k[0] if k=="mid" else "t"}.npy',mmap_mode='r') for k in('top','mid')} for b,a in(('DenseNet121','d'),('MobileNetV2','m'))}
G={b:F[b]['top'].astype('float32').mean((2,3)) for b in F}
SHAPES={(b,k):F[b][k].shape[2:] for b in F for k in F[b]}
hp_=RRD+'hf.npy'
exec(src(11).split('hf_path')[0])
if not os.path.exists(hp_):
    A=W+'aug/HLCDTNet_Dataset_v2_augmented/';am=pd.read_csv(A+'metadata_augmented.csv');am=am[am.view=='v0_original'].set_index('source_image').path
    np.save(hp_,np.nan_to_num(np.array([handcrafted(np.asarray(Image.open(A+am[p]).convert('RGB'))) for p in o.path],'float32')))
HF=np.load(hp_)
exec(src(13).split('backbone_params')[0])
s16=src(16);exec(s16[:s16.index('maps_data = Data')])
maps_data=Data('maps')
