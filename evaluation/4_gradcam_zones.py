# Google Colab: mount Drive and work inside the project folder (see README, "Running in Google Colab")
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/H-LCDTNet_Project')
except ImportError:
    pass
exec(open('evaluation/common.py').read());merge()
exec(src(44).split('def zone_feats')[0].split("MODEL_Z = 'H-LCDTNet-ZRF'")[1])
from scipy.stats import wilcoxon
A=W+'aug/HLCDTNet_Dataset_v2_augmented/';am=pd.read_csv(A+'metadata_augmented.csv');am=am[am.view=='v0_original'].set_index('source_image').path
V0=[np.asarray(Image.open(A+am[p]).convert('RGB')) for p in o.path]
HP=dict(width=192,dropout=.4,lr=1e-3,wd=1e-4,hc=True);rows=[];CAM=np.zeros((N,7,7),'float32')
for k in range(1,6):
    hs=[]
    for s in SEEDS: h=build_head();h.load_weights(RRD+f'cv/E_s{s}_{k}.weights.h5');hs.append(h)
    te=IDX[folds==k]
    for s in range(0,len(te),32):
        b=te[s:s+32];x=[tf.constant(q) for q in maps_data.x(b,np.zeros(len(b),int))] if 0 else [tf.constant(F[a][m][b,0].astype('float32')) for a,m in MAPS]+[tf.constant(HF[b])]
        with tf.GradientTape() as t: t.watch(x[1]);p=tf.add_n([h(x,training=False) for h in hs])/3
        g=t.gradient(p,x[1]);w=tf.reduce_mean(g,(1,2));CAM[b]=tf.nn.relu(tf.reduce_sum(x[1]*w[:,None,None,:],-1)).numpy()
    print('fold',k,flush=True)
np.save(RRD+'cam.npy',CAM)
for i in range(N):
    img=V0[i];h=cv2.resize(CAM[i],(224,224),interpolation=cv2.INTER_LINEAR);zm=zone_masks(img);t=img.max(2)>12;tot=h[t].sum()+1e-12
    rows.append(dict(person=groups[i],y=int(Y[i]),**{f'{z}|a':h[zm[z]].sum()/tot for z in ZONES},**{f'{z}|s':zm[z].sum()/t.sum() for z in ZONES}))
per=pd.DataFrame(rows).groupby('person').mean();out=[]
for n,s in(('all',per),('healthy',per[per.y==0]),('lung cancer',per[per.y>.5])):
    for z in ZONES: a,r=s[f'{z}|a'],s[f'{z}|s'];out.append(dict(group=n,zone=z,people=len(s),ratio=(a/r).median(),p=wilcoxon(a,r).pvalue))
d=pd.DataFrame(out);d.to_csv(RRD+'tab/zones.csv',index=False);print(d.round(4).to_string())
