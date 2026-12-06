# -*- coding: utf-8 -*-
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

OUT=Path("/tmp/ind"); C=OUT/"cache"
Xtr=np.load(C/"tr.npz")["X"]; Xva=np.load(C/"va.npz")["X"]; Xte=np.load(C/"te.npz")["X"]
ytr=np.load(C/"tr.npz")["idx"]; yva=np.load(C/"va.npz")["idx"]; yte=np.load(C/"te.npz")["idx"]
# rebuild labels
import os,re
from pathlib import Path as P
DATA=P("/Users/elowyn/Documents/501/期末作业/Dataset")
lab=[]
for cls in ("Positive","Negative"):
    for name in sorted(f for f in os.listdir(DATA/cls) if f.lower().endswith((".jpg",".jpeg",".png"))):
        lab.append(1 if cls=="Positive" else 0)
Ytr=np.array(lab)[ytr]; Yva=np.array(lab)[yva]; Yte=np.array(lab)[yte]

lr=make_pipeline(StandardScaler(), LogisticRegression(C=1e-3,max_iter=2000,random_state=42))
lr.fit(Xtr,Ytr); pv=lr.predict_proba(Xva)[:,1]; pt=lr.predict_proba(Xte)[:,1]
sv=make_pipeline(StandardScaler(), LinearSVC(C=1e-3,dual=False,max_iter=5000,random_state=42))
sv.fit(Xtr,Ytr); dv=sv.decision_function(Xva); dt=sv.decision_function(Xte)
np.savez(OUT/"probs.npz", pv=pv, pt=pt, dv=dv, dt=dt, yva=Yva, yte=Yte)
C_FP, C_FN = 50.0, 1000.0

def tab(yt,pred):
    tn=int(((yt==0)&(pred==0)).sum()); fp=int(((yt==0)&(pred==1)).sum())
    fn=int(((yt==1)&(pred==0)).sum()); tp=int(((yt==1)&(pred==1)).sum())
    return tn,fp,fn,tp

def stat(yt,p,t):
    pred=(p>=t).astype(int); tn,fp,fn,tp=tab(yt,pred)
    rec=tp/(tp+fn) if tp+fn else 0; prec=tp/(tp+fp) if tp+fp else 0
    f1=2*prec*rec/(prec+rec) if prec+rec else 0
    return dict(tn=tn,fp=fp,fn=fn,tp=tp,recall=rec,precision=prec,f1=f1,cost=fp*C_FP+fn*C_FN,
                load=fp/len(yt))

# ---- 1. fixed-grid sweep on validation ----
grid=np.unique(np.concatenate([[1e-6],np.logspace(-4,0.0,401)]))
sw=pd.DataFrame([dict(thr=float(t),**stat(Yva,pv,t)) for t in grid])
sw.to_csv(OUT/"val_sweep_lr.csv",index=False)

# ---- 2. cost-ratio sensitivity ----
ratios=[2,5,10,20,50,100]
rows=[]
for r in ratios:
    cost=sw.fp + r*sw.fn
    i=int(cost.idxmin()); thr=float(sw.thr[i])
    mv=stat(Yva,pv,thr); mt=stat(Yte,pt,thr)
    rows.append(dict(ratio=r, thr=round(thr,5), val_fp=mv["fp"], val_fn=mv["fn"],
                     val_cost_norm=int(mv["fp"]+r*mv["fn"]),
                     test_fp=mt["fp"], test_fn=mt["fn"], test_recall=mt["recall"],
                     test_cost=mt["fp"]*C_FP+mt["fn"]*C_FN))
ratio_df=pd.DataFrame(rows); ratio_df.to_csv(OUT/"ratio_sensitivity.csv",index=False)

# ---- 3. capacity-constrained operating points (max recall s.t. FP <= B) ----
budgets=[100,250,500,1000,2000,3000]
rows=[]
for B in budgets:
    ok=sw[sw.fp<=B]
    if len(ok)==0: continue
    thr=float(ok.thr.max())
    mv=stat(Yva,pv,thr); mt=stat(Yte,pt,thr)
    rows.append(dict(budget=B, thr=round(thr,4), val_fp=mv["fp"], val_fn=mv["fn"], val_recall=mv["recall"],
                     test_fp=mt["fp"], test_fn=mt["fn"], test_recall=mt["recall"], test_prec=mt["precision"],
                     test_cost=mt["fp"]*C_FP+mt["fn"]*C_FN, hours_fp=mt["fp"]*3/3600))
cap_df=pd.DataFrame(rows); cap_df.to_csv(OUT/"capacity_points.csv",index=False)

# ---- 4. iso-recall: minimum FP at recall targets ----
targets=[0.90,0.95,0.98,0.99]
iso=[]
for rec in targets:
    ok=sw[sw.recall>=rec]
    if len(ok)==0: continue
    i=ok.fp.idxmin(); thr=float(sw.thr[i])
    mv=stat(Yva,pv,thr); mt=stat(Yte,pt,thr)
    iso.append(dict(target=rec, thr=round(thr,4), val_fp=mv["fp"], val_recall=mv["recall"],
                    test_fp=mt["fp"], test_fn=mt["fn"], test_recall=mt["recall"], test_prec=mt["precision"],
                    test_cost=mt["fp"]*C_FP+mt["fn"]*C_FN))
iso_df=pd.DataFrame(iso); iso_df.to_csv(OUT/"iso_recall.csv",index=False)

# ---- 5. bootstrap CI for selected points ----
rng=np.random.default_rng(11); B=1000
pts={"default 0.50":0.5,"F1-max":float(sw.loc[sw.f1.idxmax(),"thr"]),
     "recall>=0.95":float(iso_df.loc[iso_df.target==0.95,"thr"].iloc[0]),
     "min expected cost":float(sw.loc[(sw.fp+20*sw.fn).idxmin(),"thr"])}
boot={}
for k,t in pts.items():
    fn_l,rec_l,cost_l=[],[],[]
    for _ in range(B):
        ix=rng.integers(0,len(Yte),len(Yte))
        m=stat(Yte[ix],pt[ix],t); fn_l.append(m["fn"]); rec_l.append(m["recall"]); cost_l.append(m["cost"])
    boot[k]=dict(fn=[float(np.percentile(fn_l,2.5)),float(np.percentile(fn_l,97.5))],
                 recall=[float(np.percentile(rec_l,2.5)),float(np.percentile(rec_l,97.5))],
                 cost=[float(np.percentile(cost_l,2.5)),float(np.percentile(cost_l,97.5))])
json.dump(boot,open(OUT/"boot.json","w"),indent=1)

# ---- figures ----
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.grid":True,
                     "grid.alpha":.3,"axes.spines.top":False,"axes.spines.right":False})
NAVY="#1F3864"; RED="#C00000"; BLUE="#2E75B6"; GREEN="#38761D"; GRAY="#7F7F7F"

# fig1 PR curve on validation with operating points
fig,ax=plt.subplots(figsize=(4.2,3.3))
pr,rc,_=precision_recall_curve(Yva,pv)
ax.plot(rc,pr,lw=1.6,color=BLUE)
for k,t,c,mk in [("F1-optimal",pts["F1-max"],RED,"o"),("Recall 0.95",pts["recall>=0.95"],GREEN,"s"),("Cost-minimal",pts["min expected cost"],GRAY,"^")]:
    m=stat(Yva,pv,t); ax.scatter(m["recall"],m["precision"],s=36,color=c,marker=mk,zorder=5,label=f"{k} (t={t:.2f})")
ax.set_xlabel("Recall (crack detection rate)"); ax.set_ylabel("Precision")
ax.set_xlim(0.5,1.0); ax.set_ylim(0.4,1.02); ax.legend(fontsize=7,loc="lower left")
ax.set_title("Validation PR curve, LR on 64×64 pixels",fontsize=9)
fig.tight_layout(); fig.savefig(OUT/"fig1_pr.png",dpi=300); plt.close(fig)

# fig2 FN/FP vs threshold
fig,ax=plt.subplots(figsize=(4.6,3.1))
ax.plot(sw.thr,sw.fn,lw=1.6,color=RED,label="False negatives (missed cracks)")
ax.set_xscale("log"); ax.set_xlabel("Decision threshold (log scale)"); ax.set_ylabel("False negatives",color=RED)
ax2=ax.twinx(); ax2.plot(sw.thr,sw.fp,lw=1.4,color=BLUE,ls="--",label="False positives (reviews)")
ax2.set_ylabel("False positives",color=BLUE); ax2.spines["right"].set_visible(True)
for t,c in [(pts["F1-max"],RED),(pts["recall>=0.95"],GREEN)]:
    ax.axvline(t,color=c,ls=":",lw=1.2)
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,fontsize=7,loc="upper center")
ax.set_title("Validation error counts across thresholds",fontsize=9)
fig.tight_layout(); fig.savefig(OUT/"fig2_errors.png",dpi=300); plt.close(fig)

# fig3 cost vs threshold, r=20 normalized, plus test curve
fig,ax=plt.subplots(figsize=(4.6,3.2))
ax.plot(sw.thr,(sw.fp*C_FP+sw.fn*C_FN)/1e6,lw=1.8,color=NAVY,label="Validation cost")
tt=np.unique(np.concatenate([[1e-6],np.logspace(-4,0.0,401)]))
tc=[(stat(Yte,pt,t)["cost"])/1e6 for t in tt]
ax.plot(tt,tc,lw=1.2,color=GRAY,ls="--",label="Test cost")
ax.set_xscale("log"); ax.set_xlabel("Decision threshold (log scale)"); ax.set_ylabel("Expected cost (million CNY)")
ax.legend(fontsize=7); ax.set_title("Cost curve: minimum sits at the grid lower bound",fontsize=9)
fig.tight_layout(); fig.savefig(OUT/"fig3_cost.png",dpi=300); plt.close(fig)

# fig4 recall vs review load (test)
fig,ax=plt.subplots(figsize=(4.6,3.2))
tt=np.unique(np.concatenate([[1e-6],np.logspace(-4,0.0,401)]))
xs=[];ys=[]
for t in tt:
    m=stat(Yte,pt,t); xs.append(m["fp"]/len(Yte)*100); ys.append(m["recall"])
ax.plot(xs,ys,lw=1.8,color=NAVY)
for k,t,c,mk in [("F1-optimal",pts["F1-max"],RED,"o"),("Recall 0.95",pts["recall>=0.95"],GREEN,"s")]:
    m=stat(Yte,pt,t); ax.scatter(m["fp"]/len(Yte)*100,m["recall"],s=36,color=c,marker=mk,label=f"{k}: {m['fp']} reviews, R={m['recall']:.3f}",zorder=5)
ax.axvline(6,color=GRAY,ls="--",lw=1); ax.text(6.2,0.55,"6% review budget",fontsize=7,color=GRAY)
ax.set_xlabel("Review load (% of test images flagged)"); ax.set_ylabel("Recall (test)")
ax.legend(fontsize=6.5,loc="lower right"); ax.set_title("Recall–capacity trade-off (held-out test)",fontsize=9)
fig.tight_layout(); fig.savefig(OUT/"fig4_capacity.png",dpi=300); plt.close(fig)

# fig5 decision flow schematic
fig,ax=plt.subplots(figsize=(6.4,2.2)); ax.axis("off")
boxes=[(0.02,"Image\n(64×64 grey)",BLUE),(0.24,"LR score\np(crack)",NAVY),(0.46,"Threshold\nτ (from val)",RED),
       (0.68,"Label +\nreview flag",GREEN),(0.88,"Inspector\nqueue",GRAY)]
for x,txt,c in boxes:
    ax.add_patch(plt.Rectangle((x,0.35),0.14,0.34,fill=True,facecolor="white",edgecolor=c,lw=1.6))
    ax.text(x+0.07,0.52,txt,ha="center",va="center",fontsize=8,color=c)
for x in [0.16,0.38,0.60,0.82]:
    ax.annotate("",xy=(x+0.08,0.52),xytext=(x,0.52),arrowprops=dict(arrowstyle="->",lw=1.2,color="#404040"))
ax.text(0.5,0.12,"p ≥ τ → reported as crack (and queued for review);  p < τ → reported as no crack",ha="center",fontsize=7.5,color="#404040")
ax.text(0.5,0.92,"Decision layer evaluated in this report: only τ changes, the model is fixed",ha="center",fontsize=8.5,color=NAVY)
fig.tight_layout(); fig.savefig(OUT/"fig5_flow.png",dpi=300); plt.close(fig)

json.dump({"split":[len(Ytr),len(Yva),len(Yte)],"val_pos":int(Yva.sum()),"test_pos":int(Yte.sum()),
           "auc_val":float(roc_auc_score(Yva,pv)),"auc_test":float(roc_auc_score(Yte,pt)),
           "svm_auc_test":float(roc_auc_score(Yte,dt)),
           "pts":{k:round(v,5) for k,v in pts.items()}},open(OUT/"anal_summary.json","w"),indent=1)
print(ratio_df.to_string(index=False))
print(cap_df.to_string(index=False))
print(iso_df.to_string(index=False))
print(json.dumps(boot,indent=1))
print(open(OUT/"anal_summary.json").read())
