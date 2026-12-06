import os,re,json,numpy as np, pandas as pd
from PIL import Image, ImageFilter
from pathlib import Path
DATA=Path("/Users/elowyn/Documents/501/期末作业/Dataset")
z=np.load("/tmp/ind/probs.npz"); pt=z["pt"]; yt=z["yte"]
idx=np.load("/tmp/ind/cache/te.npz")["idx"]
paths=[]; labels=[]
for cls in ("Positive","Negative"):
    d=DATA/cls
    for n in sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg",".jpeg",".png"))):
        paths.append(str(d/n)); labels.append(1 if cls=="Positive" else 0)
P=[paths[i] for i in idx]; Y=np.array(labels)[idx]
thr=0.42658
pred=(pt>=thr).astype(int)
rows=[]
for p,y,pr in zip(P,Y,pred):
    with Image.open(p) as im:
        g=np.asarray(im.convert("L").resize((128,128)),dtype=np.float32)
    b=float(g.mean()); c=float(g.std())
    gx=np.abs(np.diff(g,axis=1)).mean(); gy=np.abs(np.diff(g,axis=0)).mean()
    rows.append((b,c,float((gx+gy)/2)))
st=np.array(rows)
df=pd.DataFrame({"bright":st[:,0],"contrast":st[:,1],"grad":st[:,2],"y":Y,"pred":pred})
grp=df.assign(g=np.where((df.y==1)&(df.pred==1),"TP",np.where((df.y==1)&(df.pred==0),"FN",
                      np.where((df.y==0)&(df.pred==1),"FP","TN"))))
summ=grp.groupby("g")[["bright","contrast","grad"]].agg(["mean","count"]).round(1)
print(summ)
# correlation of score with brightness
print("corr(p,bright)=%.3f corr(p,contrast)=%.3f"%(np.corrcoef(pt,st[:,0])[0,1],np.corrcoef(pt,st[:,1])[0,1]))
summ.to_csv("/tmp/ind/failure_stats.csv")
