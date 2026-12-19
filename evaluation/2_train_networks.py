# Google Colab: mount Drive and work inside the project folder (see README, "Running in Google Colab")
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/H-LCDTNet_Project')
except ImportError:
    pass
exec(open('evaluation/common.py').read());print(merge());exec(open('evaluation/training_loop.py').read())
E_=dict(width=192,dropout=.4,lr=1e-3,wd=1e-4,hc=True);T_=[('DenseNet121','top'),('MobileNetV2','top')];DN=[('DenseNet121','mid'),('DenseNet121','top')]
C_={'A':dict(width=192,dropout=.4,lr=1e-3,wd=1e-4),'B':dict(width=128,dropout=.5,lr=5e-4,wd=1e-3),'C':dict(width=64,dropout=.5,lr=5e-4,wd=1e-3),'D':dict(width=64,dropout=.6,lr=3e-4,wd=1e-2),'F':dict(width=128,dropout=.5,lr=5e-4,wd=1e-3,hc=True)}
def plain(dim):
    def f():
        i=keras.Input((dim,));return keras.Model(i,layers.Dense(1,activation='sigmoid')(layers.Dropout(.4)(i)))
    return f
J=[]
for s in SEEDS:J+=[(f'E_s{s}',E_,build_head,Data('maps'),{},s)]
for b in F:J+=[(f'DL_{b}',C_['A'],plain(G[b].shape[-1]),Data('gap',gap=b),{},42)]
for n in 'ABCDF':J+=[(f'HP_{n}',C_[n],build_head,Data('maps'),{},42)]
for s in SEEDS:
    J+=[(f'noCBAM_s{s}',E_,lambda:build_head(attention=False),Data('maps'),{},s),(f'top_s{s}',E_,lambda:build_head(maps=T_),Data('maps',maps=T_),{},s),
        (f'dense_s{s}',E_,lambda:build_head(maps=DN),Data('maps',maps=DN),{},s),(f'bce_s{s}',E_,build_head,Data('maps'),dict(loss_kind='bce'),s)]
    if s!=42:J+=[(f'HP_A_s{s}',C_['A'],build_head,Data('maps'),{},s)]
for n,hp,bd,da,kw,s in J:
    for k in range(1,6):
        f=RRD+f'cv/{n}_{k}'
        try: os.close(os.open(f+'.lock',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        HP=dict(hp);tr,va=inner_split(k);te=IDX[folds[IDX]==k];t=time.time()
        assert not set(groups[tr])&set(groups[te]) and not set(groups[va])&set(groups[te]) and not set(groups[tr])&set(groups[va])
        m,h,be=train_model(bd,da,tr,va,seed=s,jit=False,**kw)
        pickle.dump(dict(P=predict_probs(m,da,te),Pva=predict_probs(m,da,va),va=va,te=te,hist=h,best=be),open(f+'.pkl','wb'))
        if n.startswith('E_'):m.save_weights(f+'.weights.h5')
        print(n,k,be,round(roc_auc_score(Y[te],pickle.load(open(f+'.pkl','rb'))['P']),3),round(time.time()-t),'s',flush=True)
