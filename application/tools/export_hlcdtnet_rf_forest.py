import joblib, json, numpy as np
d=joblib.load('./run/results_exp2c/weights/H-LCDTNet-ZRF_final_rf_branch.joblib')
out=dict(forests=[]); tot=0
for clf,sel in d['forests']:
    trees=[]
    for e in clf.estimators_:
        t=e.tree_; v=t.value[:,0,:]; p1=v[:,1]/v.sum(1); leaf=t.children_left<0
        # arrays: feature(-1 leaf), threshold, left, right, p1
        trees.append([t.feature.tolist(), [round(float(x),7) for x in t.threshold], t.children_left.tolist(), t.children_right.tolist(), [round(float(x),6) for x in p1]])
        tot+=t.node_count
    out['forests'].append(dict(sel=[int(i) for i in sel], trees=trees))
for k in ['model','descriptors','K','fusion','w0','cnn_threshold','rf_threshold','threshold']: out[k]=d[k]
out['descriptor_names']=d['descriptor_names']
json.dump(out,open('hlcdtnet_rf.json','w'),separators=(',',':'))
print('nodes',tot)
# numpy reference check vs sklearn
HF=np.nan_to_num(np.load('./run/cache_v2/handcrafted.npy').astype('float32'))
def pred(x):
    ps=[]
    for f in out['forests']:
        xs=x[f['sel']]; s=0
        for fe,th,l,r,p in f['trees']:
            n=0
            while l[n]>=0: n = l[n] if xs[fe[n]]<=th[n] else r[n]
            s+=p[n]
        ps.append(s/len(f['trees']))
    return np.mean(ps)
sk=np.mean([c.predict_proba(HF[:20][:,s])[:,1] for c,s in d['forests']],0)
mine=np.array([pred(HF[i]) for i in range(20)]); print('max diff',np.abs(sk-mine).max())
