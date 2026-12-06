# -*- coding: utf-8 -*-
import json, numpy as np, pandas as pd
from pathlib import Path
OUT=Path("/tmp/ind")
z=np.load(OUT/"probs.npz"); pv,pt,yv,yt=z["pv"],z["pt"],z["yva"],z["yte"]
sw=pd.read_csv(OUT/"val_sweep_lr.csv")
C_FP,C_FN=50.,1000.
def stat(yt_,p,t):
    pred=(p>=t).astype(int)
    tn=int(((yt_==0)&(pred==0)).sum()); fp=int(((yt_==0)&(pred==1)).sum())
    fn=int(((yt_==1)&(pred==0)).sum()); tp=int(((yt_==1)&(pred==1)).sum())
    rec=tp/(tp+fn) if tp+fn else 0; prec=tp/(tp+fp) if tp+fp else 0
    return dict(fp=fp,fn=fn,tp=tp,recall=rec,precision=prec,cost=fp*C_FP+fn*C_FN,load=fp/len(yt_))

# ---- capacity: max recall s.t. validation FP <= B% of validation negatives ----
negva=int((yv==0).sum()); rows=[]
for pct in [2,5,10,15,20,25,30]:
    B=int(round(negva*pct/100))
    ok=sw[sw.fp<=B]
    if len(ok)==0: continue
    thr=float(ok.thr.min())          # lowest threshold that still respects the budget -> max recall
    mv=stat(yv,pv,thr); mt=stat(yt,pt,thr)
    rows.append(dict(budget_pct=pct, budget_fp=B, thr=round(thr,4), val_fp=mv["fp"], val_recall=mv["recall"],
                     test_fp=mt["fp"], test_fn=mt["fn"], test_recall=mt["recall"], test_prec=mt["precision"],
                     test_cost=mt["cost"], hours=round(mt["fp"]*3/3600,1)))
cap=pd.DataFrame(rows); cap.to_csv(OUT/"capacity_points.csv",index=False); print(cap.to_string(index=False))

# ---- max recall at fixed TEST load fractions ----
tt=np.unique(np.concatenate([[1e-6],np.logspace(-4,0.0,401)]))
best={}
for pct in [2,5,10,20,30,40,50]:
    B=len(yt)*pct/100; cand=[]
    for t in tt:
        m=stat(yt,pt,t)
        if m["fp"]<=B: cand.append((m["recall"],t,m["fp"],m["fn"]))
    best[pct]=max(cand) if cand else None
for k,v in best.items(): print(f"test load<={k}%: recall={v[0]:.4f} thr={v[1]:.4f} fp={v[2]} fn={v[3]}")

# ---- break-even cost ratio where min-cost threshold hits the grid floor ----
def argmin_thr(r):
    cost=sw.fp+r*sw.fn; return float(sw.thr[int(cost.idxmin())])
lo,hi=1.,50.
for _ in range(40):
    mid=(lo+hi)/2
    if argmin_thr(mid)<=0.008: hi=mid
    else: lo=mid
print("break-even ratio ~", round(hi,2))

# ---- ratio table with fixed 1000/50 numerics for r in 2..8 ----
rows=[]
for r in [2,3,4,5,6,7,8,10]:
    thr=argmin_thr(r); mv=stat(yv,pv,thr); mt=stat(yt,pt,thr)
    rows.append(dict(ratio=r,thr=round(thr,4),val_fp=mv["fp"],val_fn=mv["fn"],test_fp=mt["fp"],test_fn=mt["fn"],
                     test_recall=mt["recall"],test_cost=mt["fp"]*C_FP+mt["fn"]*C_FN))
rr=pd.DataFrame(rows); rr.to_csv(OUT/"ratio2.csv",index=False); print(rr.to_string(index=False))
json.dump({"neg_val":negva,"test_n":len(yt),"breakeven":hi,"best_by_load":{str(k):[round(v[0],4),round(v[1],5),v[2],v[3]] for k,v in best.items()}},
          open(OUT/"anal2.json","w"),indent=1)
