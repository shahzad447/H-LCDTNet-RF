# All numbers of the corrected evaluation, computed from the stored runs.
import os,sys,json,pickle,glob,warnings;warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from scipy.stats import chi2,norm
RR='run/';TB=RR+'tab/'
G_=pd.read_csv(RR+'groups.csv');Y=G_.y.values.astype(int);groups=G_.person.values.copy();folds=G_.fold.values.copy();photo=G_.photo.values;N=len(Y);IDX=np.arange(N);SEEDS=[42,43,44];HF=np.load(RR+'hf.npy')
def inner_split(k):
    r=IDX[folds!=k];a,b=next(GroupShuffleSplit(1,test_size=.15,random_state=42).split(r,groups=groups[r]));return r[a],r[b]
def best_threshold(y,p):
    cand=np.unique(np.r_[p,.5]);ba=np.array([balanced_accuracy_score(y,p>=t) for t in cand]);b=cand[ba>=ba.max()-1e-9];return float((b.min()+b.max())/2)
def scores(y,p,d):
    tn,fp,fn,tp=confusion_matrix(y,d,labels=[0,1]).ravel()
    return dict(TP=tp,FN=fn,TN=tn,FP=fp,Accuracy=accuracy_score(y,d),Balanced_Acc=balanced_accuracy_score(y,d),Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),Precision=precision_score(y,d,zero_division=0),Macro_F1=f1_score(y,d,average='macro'),MCC=matthews_corrcoef(y,d),Kappa=cohen_kappa_score(y,d),MAE=np.mean(np.abs(y-p)),RMSE=np.sqrt(np.mean((y-p)**2)),AUC=roc_auc_score(y,p),PR_AUC=average_precision_score(y,p))
def decide(r):
    d=np.zeros(N,bool)
    for k in range(1,6): d[folds==k]=r['P'][folds==k]>=r['thr'][k]
    return d
S=lambda r:scores(Y,r['P'],decide(r))
def ensemble(runs):
    thr={k:best_threshold(Y[runs[0]['va'][k][0]],np.mean([r['va'][k][1] for r in runs],0)) for k in range(1,6)};return dict(P=np.mean([r['P'] for r in runs],0),thr=thr,va={k:(runs[0]['va'][k][0],np.mean([r['va'][k][1] for r in runs],0)) for k in range(1,6)})
def load(n):
    P=np.full(N,np.nan);va={};h={};b={}
    for k in range(1,6):
        r=pickle.load(open(f'{RR}cv/{n}_{k}.pkl','rb'));assert (r['te']==IDX[folds==k]).all();P[r['te']]=r['P'];va[k]=(r['va'],r['Pva']);h[k]=r['hist'];b[k]=r['best'];assert (r['va']==inner_split(k)[1]).all()
    return dict(P=P,va=va,hist=h,best=b,thr={k:best_threshold(Y[va[k][0]],va[k][1]) for k in va})
inner=lambda va:float(np.mean([roc_auc_score(Y[v],p) for v,p in va.values()]))
def rf(K):
    out=[];fit={}
    for s in SEEDS:
        P=np.full(N,np.nan);va={}
        for k in range(1,6):
            tr,v=inner_split(k);te=IDX[folds==k];sel=np.arange(156)
            if K<156: sel=np.sort(np.argsort(-RandomForestClassifier(300,class_weight='balanced_subsample',random_state=s).fit(HF[tr],Y[tr]).feature_importances_)[:K])
            c=RandomForestClassifier(500,class_weight='balanced_subsample',random_state=s,max_features='sqrt').fit(HF[tr][:,sel],Y[tr]);P[te]=c.predict_proba(HF[te][:,sel])[:,1];va[k]=(v,c.predict_proba(HF[v][:,sel])[:,1]);fit[(s,k)]=(c,sel)
        out.append(dict(P=P,va=va))
    return out,fit
def ml():
    M={'SVM':lambda:SVC(C=3,probability=True,class_weight='balanced',random_state=42),'LR':lambda:LogisticRegression(C=1,max_iter=5000,class_weight='balanced'),'KNN':lambda:KNeighborsClassifier(7,weights='distance'),'ANN':lambda:MLPClassifier((128,64),max_iter=1500,early_stopping=True,random_state=42)};R={}
    for n,mk in M.items():
        P=np.full(N,np.nan);va={}
        for k in range(1,6):
            tr,v=inner_split(k);te=IDX[folds==k];c=make_pipeline(StandardScaler(),mk()).fit(HF[tr],Y[tr]);P[te]=c.predict_proba(HF[te])[:,1];va[k]=(v,c.predict_proba(HF[v])[:,1])
        R[n]=dict(P=P,va=va,thr={k:best_threshold(Y[va[k][0]],va[k][1]) for k in va})
    return R
logit=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)));sig=lambda z:1/(1+np.exp(-z));center=lambda p,t:sig(logit(p)-logit(t))
def comb(pc,pr,w0,mode):
    if mode=='fixed':return w0*pc+(1-w0)*pr
    cc,cr=np.abs(2*pc-1)+1e-3,np.abs(2*pr-1)+1e-3;w=w0*cc/(w0*cc+(1-w0)*cr);return w*pc+(1-w)*pr
def fuse(c,r,w0,mode,raw=False):
    P=np.full(N,np.nan);va={}
    for k in range(1,6):
        t=folds==k;f=(lambda p,_:p) if raw else center
        P[t]=comb(f(c['P'][t],c['thr'][k]),f(r['P'][t],r['thr'][k]),w0,mode);va[k]=(c['va'][k][0],comb(f(c['va'][k][1],c['thr'][k]),f(r['va'][k][1],r['thr'][k]),w0,mode))
    return dict(P=P,va=va,thr={k:best_threshold(Y[va[k][0]],va[k][1]) for k in va})
def mcn(a,b):
    ca,cb=decide(a)==Y,decide(b)==Y;x,y=int((ca&~cb).sum()),int((~ca&cb).sum());return x,y,float(chi2.sf((abs(x-y)-1)**2/(x+y),1)) if x+y else 1.
def delong(p1,p2):
    a,b=Y==1,Y==0;m,n=a.sum(),b.sum();V10=[];V01=[];A=[]
    for p in(p1,p2):
        q=(p[a][:,None]>p[b][None])+.5*(p[a][:,None]==p[b][None]);A.append(q.mean());V10.append(q.mean(1));V01.append(q.mean(0))
    c=np.cov(V10)/m+np.cov(V01)/n;v=c[0,0]+c[1,1]-2*c[0,1];return A[0]-A[1],float(2*norm.sf(abs(A[0]-A[1])/np.sqrt(v))) if v>0 else 1.
ug=np.unique(groups);gi={g:np.where(groups==g)[0] for g in ug}
def boots(f,n=2000):
    rng=np.random.default_rng(42);o=[]
    for _ in range(n):
        i=np.concatenate([gi[g] for g in rng.choice(ug,len(ug))])
        if Y[i].min()!=Y[i].max():o.append(f(i))
    return np.percentile(o,[2.5,97.5],0)
def fold_table(r):
    d=decide(r);t=pd.DataFrame({k:scores(Y[folds==k],r['P'][folds==k],d[folds==k]) for k in range(1,6)}).T;t.loc['Mean']=t.iloc[:5].mean();t.loc['SD']=t.iloc[:5].std();return t
