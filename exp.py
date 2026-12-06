# -*- coding: utf-8 -*-
"""Individual experiment: validation-only threshold selection for the AxleGuard decision layer."""
import os, re, json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fftpack import dct
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, accuracy_score

DATA = Path("/Users/elowyn/Documents/501/期末作业/Dataset")
OUT = Path("/tmp/ind")
CACHE = OUT/"cache"; CACHE.mkdir(exist_ok=True)
RS = 42; IMG_SIZE=(64,64); HASH_SIZE=32; DUP=10; GRP=6
COST_FP, COST_FN = 50.0, 1000.0

# ---------- file list ----------
paths, labels, sids = [], [], []
for cls in ("Positive","Negative"):
    for name in sorted(f for f in os.listdir(DATA/cls) if f.lower().endswith((".jpg",".jpeg",".png"))):
        m = re.match(r"(\d+)(?:_\d+)?\.jpg$", name)
        sid = f"{cls[0]}_{int(m.group(1))}" if m else f"{cls[0]}_{name}"
        paths.append(str(DATA/cls/name)); labels.append(cls); sids.append(sid)
n=len(paths); y_all=np.array(labels)
print(f"n={n}", dict(Counter(labels)), flush=True)

# ---------- pHash ----------
hcache=CACHE/"ph.npz"
if hcache.exists() and str(hcache.with_suffix('.key')).__len__():
    H=np.load(hcache)["h"].astype(np.uint64)
    print("h cache loaded", flush=True)
else:
    def phash(p, size=HASH_SIZE):
        with Image.open(p) as im: g=im.convert("L").resize((size,size))
        a=np.asarray(g, dtype=np.float64)
        c=dct(dct(a,axis=0,norm="ortho"),axis=1,norm="ortho")[:8,:8]
        bits=(c>np.median(c)).reshape(-1); h=0
        for i,b in enumerate(bits):
            if b: h |= 1<<i
        return h
    t=time.time(); H=np.array([phash(p) for p in paths], dtype=np.uint64)
    np.savez_compressed(hcache, h=H); print(f"phash {time.time()-t:.1f}s", flush=True)

# ---------- LSH ----------
t=time.time(); buckets=defaultdict(list)
for i,h in enumerate(H):
    hi=int(h)
    for b in range(8): buckets[(b,(hi>>(8*b))&0xFF)].append(i)
pairs=[]
for k,idxs in buckets.items():
    if len(idxs)<2: continue
    for ai in range(len(idxs)):
        for bi in range(ai+1,len(idxs)):
            i,j=idxs[ai],idxs[bi]; d=bin(int(H[i])^int(H[j])).count("1")
            if d<=DUP: pairs.append((i,j,d))
print(f"LSH pairs(d<={DUP})={len(pairs)} in {time.time()-t:.1f}s", flush=True)

class UF:
    def __init__(s,n): s.p=list(range(n))
    def f(s,x):
        while s.p[x]!=x: s.p[x]=s.p[s.p[x]]; x=s.p[x]
        return x
    def u(s,a,b):
        ra,rb=s.f(a),s.f(b)
        if ra!=rb: s.p[rb]=ra
uf=UF(n)
# notebook rule: within-class edges at d<=6; cross-class edges at d<=10 (conservative merge)
g6=[(i,j) for i,j,d in pairs if d<=GRP and y_all[i]==y_all[j]]
cross=[(i,j) for i,j,d in pairs if d<=DUP and y_all[i]!=y_all[j]]
for i,j in g6+cross: uf.u(i,j)
roots=np.array([uf.f(i) for i in range(n)])
uniq={g:k for k,g in enumerate(np.unique(roots))}
groups=np.array([uniq[r] for r in roots])
sizes=Counter(groups); nsing=sum(1 for v in sizes.values() if v>1)
print(f"within-class edges d<={GRP}: {len(g6)}; cross-class edges d<={DUP}: {len(cross)}", flush=True)
print(f"non-singleton groups={nsing}, images in them={sum(v for v in sizes.values() if v>1)}, "
      f"singletons={sum(1 for v in sizes.values() if v==1)}, total groups={len(sizes)}, "
      f"largest={max(sizes.values())}", flush=True)

# ---------- split ----------
def split3(n, groups, rs=RS, tf=0.6):
    idx=np.arange(n)
    tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=1-tf,random_state=rs).split(idx,groups=groups))
    va,te=next(GroupShuffleSplit(n_splits=1,test_size=0.5,random_state=rs+1).split(idx[rest],groups=groups[rest]))
    return tr, rest[va], rest[te]
tr,va,te=split3(n,groups)
print(f"train={len(tr)} val={len(va)} test={len(te)}", flush=True)
for nm,p in [("train",tr),("val",va),("test",te)]:
    print("  ",nm, dict(Counter(y_all[p])), flush=True)

# ---------- features ----------
def feats(idx, name):
    c=CACHE/f"{name}.npz"
    if c.exists():
        z=np.load(c); 
        if np.array_equal(z["idx"], idx.astype(np.int64)): return z["X"]
    X=np.empty((len(idx), IMG_SIZE[0]*IMG_SIZE[1],), dtype=np.float32)
    for k,i in enumerate(idx):
        with Image.open(paths[i]) as im: g=im.convert("L").resize(IMG_SIZE)
        X[k]=np.asarray(g,dtype=np.float32).reshape(-1)/255.0
    np.savez_compressed(c, X=X, idx=idx.astype(np.int64)); return X
t=time.time()
Xtr=feats(tr,"tr"); Xva=feats(va,"va"); Xte=feats(te,"te")
print(f"features {time.time()-t:.0f}s", flush=True)
ytr=(y_all[tr]=="Positive").astype(int); yva=(y_all[va]=="Positive").astype(int); yte=(y_all[te]=="Positive").astype(int)

def metrics(yt, yp, prob=None):
    tn=int(((yt==0)&(yp==0)).sum()); fp=int(((yt==0)&(yp==1)).sum())
    fn=int(((yt==1)&(yp==0)).sum()); tp=int(((yt==1)&(yp==1)).sum())
    rec=tp/(tp+fn) if tp+fn else 0; prec=tp/(tp+fp) if tp+fp else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0
    cost=fp*COST_FP+fn*COST_FN
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,recall=rec,precision=prec,f1=f1,
                acc=(tp+tn)/len(yt), cost=cost, load=fp/len(yt))

# ---------- LR ----------
lr=make_pipeline(StandardScaler(), LogisticRegression(C=1e-3,max_iter=1000,random_state=RS))
t=time.time(); lr.fit(Xtr,ytr); lr_t=time.time()-t
pv=lr.predict_proba(Xva)[:,1]; pt=lr.predict_proba(Xte)[:,1]
print(f"LR fit {lr_t:.2f}s, val AUC={roc_auc_score(yva,pv):.4f}, test AUC={roc_auc_score(yte,pt):.4f}", flush=True)

grid=np.unique(np.concatenate([[1e-6],np.logspace(-4,0,401)]))
sweep=[]
for th in grid:
    m=metrics(yva,(pv>=th).astype(int)); m["thr"]=float(th); sweep.append(m)
import pandas as pd
sw=pd.DataFrame(sweep); sw.to_csv(OUT/"val_sweep.csv",index=False)

# operating points chosen on VALIDATION ONLY
f1_th=float(sw.loc[sw.f1.idxmax(),"thr"])
cost_th=float(sw.loc[sw.cost.idxmin(),"thr"])
# recall target 0.95 -> highest threshold still reaching it
r95=sw[sw.recall>=0.95]; rec95_th=float(r95.thr.max()) if len(r95) else float(sw.thr.min())
# review-load budget 6% (FP <= 6% of val negatives) -> highest threshold meeting it
bud=0.06; b=sw[sw["load"]<=bud]
bud_th=float(b.thr.max()) if len(b) else float(sw.thr.min())
# precision target 0.95
p95=sw[sw.precision>=0.95]; prec95_th=float(p95.thr.min()) if len(p95) else float(sw.thr.max())
ops={"default 0.50":0.5,"F1-max":f1_th,"min expected cost":cost_th,
     "recall>=0.95":"", "review-load<=6%":"", "precision>=0.95":""}
thr_map={"default 0.50":0.5,"F1-max":f1_th,"min expected cost":cost_th,
         "recall>=0.95":rec95_th,"review-load<=6%":bud_th,"precision>=0.95":prec95_th}
print({k:round(v,4) for k,v in thr_map.items()}, flush=True)

rows=[]
for name,th in thr_map.items():
    mv=metrics(yva,(pv>=th).astype(int)); mt=metrics(yte,(pt>=th).astype(int))
    fcs=[]
    rng=np.random.default_rng(7)
    for _ in range(1000):
        ix=rng.integers(0,len(yte),len(yte))
        fcs.append(metrics(yte[ix],(pt[ix]>=th).astype(int))["cost"])
    rows.append(dict(op=name, thr=round(th,4), val_recall=mv["recall"], val_prec=mv["precision"],
                     val_fn=mv["fn"], val_fp=mv["fp"], val_cost=mv["cost"], val_load=mv["load"],
                     test_recall=mt["recall"], test_prec=mt["precision"], test_fn=mt["fn"],
                     test_fp=mt["fp"], test_cost=mt["cost"], test_load=mt["load"],
                     cost_lo=float(np.percentile(fcs,2.5)), cost_hi=float(np.percentile(fcs,97.5))))
res=pd.DataFrame(rows).round(4); res.to_csv(OUT/"operating_points.csv",index=False)
print(res.to_string(index=False), flush=True)

# ---------- SVM ----------
sv=make_pipeline(StandardScaler(), LinearSVC(C=1e-3,dual=False,max_iter=5000,random_state=RS))
t=time.time(); sv.fit(Xtr,ytr); sv_t=time.time()-t
dv=sv.decision_function(Xva); dt=sv.decision_function(Xte)
sweep2=[]
for th in np.linspace(dv.min()-1e-3,dv.max()+1e-3,401):
    m=metrics(yva,(dv>=th).astype(int)); m["thr"]=float(th); sweep2.append(m)
sw2=pd.DataFrame(sweep2); sw2.to_csv(OUT/"val_sweep_svm.csv",index=False)
sf1=float(sw2.loc[sw2.f1.idxmax(),"thr"]); scost=float(sw2.loc[sw2.cost.idxmin(),"thr"])
sr95=sw2[sw2.recall>=0.95]; srec=float(sr95.thr.max()) if len(sr95) else float(sw2.thr.min())
sb=sw2[sw2["load"]<=bud]; sbud=float(sb.thr.max()) if len(sb) else float(sw2.thr.min())
srows=[]
for name,th in {"F1-max":sf1,"min expected cost":scost,"recall>=0.95":srec,"review-load<=6%":sbud}.items():
    mv=metrics(yva,(dv>=th).astype(int)); mt=metrics(yte,(dt>=th).astype(int))
    srows.append(dict(op=name,thr=round(th,4),val_recall=mv["recall"],val_fn=mv["fn"],val_fp=mv["fp"],
                      val_cost=mv["cost"],test_recall=mt["recall"],test_prec=mt["precision"],
                      test_fn=mt["fn"],test_fp=mt["fp"],test_cost=mt["cost"],test_load=mt["load"]))
sres=pd.DataFrame(srows).round(4); sres.to_csv(OUT/"op_svm.csv",index=False)
print("SVM fit %.1fs"%sv_t, flush=True); print(sres.to_string(index=False), flush=True)

# review capacity scenario: how many hours to clear FP queue (3 s per review)
hours=res[["op","test_fp"]].copy(); hours["hours@3s"]=hours.test_fp*3/3600
json.dump({"n":n,"split":[len(tr),len(va),len(te)],
           "val_pos":int(yva.sum()),"test_pos":int(yte.sum()),
           "lr_auc_test":float(roc_auc_score(yte,pt)),
           "lr_fit_s":round(lr_t,2),"svm_fit_s":round(sv_t,1),
           "thresholds":thr_map,"svm_thresholds":{"f1":sf1,"cost":scost,"r95":srec,"budget":sbud}},
          open(OUT/"summary.json","w"), indent=1)
print("done", flush=True)
