# Google Colab: mount Drive and work inside the project folder (see README, "Running in Google Colab")
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/H-LCDTNet_Project')
except ImportError:
    pass
import os;os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import numpy as np,pandas as pd,keras,glob,time,sys
from PIL import Image
from keras import layers,ops
W='./';A=W+'aug/HLCDTNet_Dataset_v2_augmented/'
@keras.saving.register_keras_serializable(package='hlcdtnet')
class CBAM(layers.Layer):
    def __init__(self, ratio=8, **kw): super().__init__(**kw); self.ratio = ratio
    def build(self, s):
        c = s[-1]
        self.d1 = layers.Dense(max(c // self.ratio, 8), activation='relu'); self.d2 = layers.Dense(c)
        self.conv = layers.Conv2D(1, 7, padding='same', activation='sigmoid')
        self.d1.build((None, c)); self.d2.build((None, max(c // self.ratio, 8))); self.conv.build((None, s[1], s[2], 2))
    def call(self, x):
        ca = ops.sigmoid(self.d2(self.d1(ops.mean(x, axis=(1, 2)))) + self.d2(self.d1(ops.max(x, axis=(1, 2)))))
        x = x * ops.expand_dims(ops.expand_dims(ca, 1), 1)
        return x * self.conv(ops.concatenate([ops.mean(x, axis=-1, keepdims=True), ops.max(x, axis=-1, keepdims=True)], axis=-1))
    def get_config(self): return {**super().get_config(), 'ratio': self.ratio}
m=keras.saving.load_model(glob.glob(W+'pkg/*/07_Final_model/*.keras')[0],compile=False,safe_mode=False)
print([i.name for i in m.inputs]);nm=[l.name for l in m.layers]
print([n for n in nm if 'pool' in n.lower() or 'head' in n or 'preprocess' in n][:20],len(nm))
head=[l for l in m.layers if 'head' in l.name][0]
ins=head._inbound_nodes[-1].input_tensors if hasattr(head,'_inbound_nodes') else None
print([ (t.name,t.shape) for t in ins])
fx=keras.Model(m.inputs[0],ins[:4])
meta=pd.read_csv(A+'metadata_augmented.csv');meta['v']=meta.view.str.extract(r'^v(\d)').astype(int)
o=pd.read_pickle(W+'o.pkl');pos={p:i for i,p in enumerate(o.path)};meta=meta[meta.source_image.isin(pos)]
print(len(meta))
out=[np.zeros((595,8)+tuple(t.shape[1:]),'float16') for t in ins[:4]]
R=list(meta.itertuples());t0=time.time()
for s in range(0,len(R),48):
    b=R[s:s+48];x=np.stack([np.asarray(Image.open(A+r.path).convert('RGB')) for r in b]).astype('float32');f=fx.predict_on_batch(x)
    for q,g in zip(out,f):
        for r,v in zip(b,np.asarray(g)): q[pos[r.source_image],r.v]=v
    if s%960==0: print(s,round(time.time()-t0),flush=True)
for n,q in zip(['dm','dt','mm','mt'],out): np.save(W+f'rr/{n}.npy',q)
print('done',round(time.time()-t0))
