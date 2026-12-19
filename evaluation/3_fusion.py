# Google Colab: mount Drive and work inside the project folder (see README, "Running in Google Colab")
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    os.chdir('/content/drive/MyDrive/H-LCDTNet_Project')
except ImportError:
    pass
exec(open('evaluation/evaluation_functions.py').read())
import itertools
ML=pickle.load(open(RR+'ml.pkl','rb'));RFP=pickle.load(open(RR+'rf.pkl','rb'))
have=lambda n:all(os.path.exists(f'{RR}cv/{n}_{k}.pkl') for k in range(1,6))
E3=[load(f'E_s{s}') for s in SEEDS];cnn=ensemble(E3)
ksel={K:inner(ensemble(RFP[K])['va']) for K in RFP};KB=max(ksel,key=ksel.get);rfr=RFP[KB];forest=ensemble(rfr)
fsel={(m,round(w,1)):inner(fuse(cnn,forest,round(w,1),m)['va']) for m in('fixed','adaptive') for w in np.arange(0,1.01,.1)}
MB,W0=max(fsel,key=lambda t:(round(fsel[t],6),t[0]=='adaptive',-abs(t[1]-.5)))
raw={round(w,1):inner(fuse(cnn,forest,round(w,1),'fixed',raw=True)['va']) for w in np.arange(0,1.01,.1)};WR=max(raw,key=lambda w:(round(raw[w],6),-abs(w-.5)))
PROP=fuse(cnn,forest,W0,MB)
