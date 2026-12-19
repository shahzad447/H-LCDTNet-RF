# Google Colab: mount Drive and work inside the project folder (see README, "Running in Google Colab")
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/H-LCDTNet_Project')
except ImportError:
    pass
exec(open('evaluation/common.py').read())
class _B: pass
merge();exec(open('evaluation/evaluation_functions.py').read().split('def ml()')[0].split('HF=np.load')[1].split('\n',1)[1].replace('RR+','RRD+'))
groups_=groups
from sklearn.ensemble import RandomForestClassifier
from lime import lime_image
from skimage.segmentation import mark_boundaries
k=1;tr,va=inner_split(k);te=IDX[folds==k]
HP=dict(width=192,dropout=.4,lr=1e-3,wd=1e-4,hc=True);hs=[]
for s in SEEDS: h=build_head();h.load_weights(RRD+f'cv/E_s{s}_{k}.weights.h5');hs.append(h)
RFs=[]
for s in SEEDS:
    sel=np.sort(np.argsort(-RandomForestClassifier(300,class_weight='balanced_subsample',random_state=s,n_jobs=1).fit(HF[tr],Y[tr].astype(int)).feature_importances_)[:60]);RFs.append((RandomForestClassifier(500,class_weight='balanced_subsample',random_state=s,max_features='sqrt').fit(HF[tr][:,sel],Y[tr].astype(int)),sel))
mm=json.load(open(RRD+'tab/main.json'));tc,tf_=mm['tcnn']['1'],mm['trf']['1']
m=keras.saving.load_model(glob.glob(W+'pkg/*/07_Final_model/*.keras')[0],compile=False,safe_mode=False)
hd=[l for l in m.layers if 'head' in l.name][0];fx=keras.Model(m.inputs[0],hd._inbound_nodes[-1].input_tensors[:4])
logit=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)));sig=lambda z:1/(1+np.exp(-z))
def full(imgs,mirror=True):
    x=np.clip(np.asarray(imgs),0,255).astype('uint8');h=np.nan_to_num(np.array([handcrafted(i) for i in x],'float32'));pc=0;vs=[x,x[:,:,::-1]] if mirror else [x]
    for v in vs:
        f=[np.asarray(q) for q in fx.predict(v.astype('float32'),batch_size=32,verbose=0)];pc=pc+np.mean([np.asarray(a([tf.constant(q) for q in f]+[tf.constant(h)],training=False)).ravel() for a in hs],0)/len(vs)
    pr=np.mean([c.predict_proba(h[:,s])[:,1] for c,s in RFs],0);a=sig(logit(pc)-logit(tc));b=sig(logit(pr)-logit(tf_));ca,cb=abs(2*a-1)+1e-3,abs(2*b-1)+1e-3;w=.4*ca/(.4*ca+.6*cb);P=w*a+(1-w)*b;return np.stack([1-P,P],1)
A=W+'aug/HLCDTNet_Dataset_v2_augmented/';am=pd.read_csv(A+'metadata_augmented.csv');am=am[am.view=='v0_original'].set_index('source_image').path
img=lambda i:np.asarray(Image.open(A+am[o.path[i]]).convert('RGB'))
pm=pickle.load(open(RRD+'main.pkl','rb'))['prop'];P,t1=pm['P'],pm['thr'][1];print('check',np.abs(full([img(i) for i in te[:6]])[:,1]-P[te[:6]]).max())
pick=[]
for c in (0,1):
    cand=te[(Y[te]==c)&((P[te]>=t1)==bool(c))];cand=cand[np.argsort(-np.abs(P[cand]-.5),kind='stable')];u=[]
    for i in cand:
        if groups[i] not in [groups[j] for j in u]: u.append(i)
    pick+=u[:2]
CAM=np.load(RRD+'cam.npy');out=[]
for i in pick:
    x=img(i);c=int(Y[i]);h=np.clip(cv2.resize(CAM[i]/CAM[i].max(),(224,224),interpolation=cv2.INTER_CUBIC),0,1)*(x.max(2)>12)
    ov=(.55*x+.45*cv2.cvtColor(cv2.applyColorMap((h*255).astype('uint8'),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)).astype('uint8')
    ex=lime_image.LimeImageExplainer(random_state=42).explain_instance(x.astype('double'),lambda b:full(b,False),labels=(c,),top_labels=None,hide_color=0,num_samples=300,batch_size=32)
    _,lm=ex.get_image_and_mask(c,positive_only=True,num_features=6,hide_rest=False);lm=(lm>0)&(x.max(2)>12)
    big=lambda a:cv2.resize(a,(448,448),interpolation=cv2.INTER_NEAREST);e=(mark_boundaries(big(x)/255.,big(lm.astype('uint8')),color=(1,1,0))*255).astype('uint8')
    out.append([big(x),big(ov),e,big((x*lm[...,None]).astype('uint8'))]);print(i,groups[i],c,round(float(P[i]),3),flush=True)
np.save(RRD+'explain.npy',np.array(out))
