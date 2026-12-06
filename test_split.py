import os,re,numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
DATA=Path("/Users/elowyn/Documents/501/期末作业/Dataset")
H=np.load("cache/ph.npz")["h"].astype(np.uint64)
paths,labels,sids=[],[],[]
for cls in ("Positive","Negative"):
    for name in sorted(f for f in os.listdir(DATA/cls) if f.lower().endswith((".jpg",".jpeg",".png"))):
        m=re.match(r"(\d+)(?:_\d+)?\.jpg$",name)
        sids.append(f"{cls[0]}_{int(m.group(1))}" if m else f"{cls[0]}_{name}")
        labels.append(cls); paths.append(f"{cls}/{name}")
y=np.array(labels)
# LSH pairs
buckets=defaultdict(list)
for i,h in enumerate(H):
    hi=int(h)
    for b in range(8): buckets[(b,(hi>>(8*b))&0xFF)].append(i)
pairs=[]
for k,idxs in buckets.items():
    if len(idxs)<2: continue
    for a in range(len(idxs)):
        for b in range(a+1,len(idxs)):
            i,j=idxs[a],idxs[b]; d=bin(int(H[i])^int(H[j])).count("1")
            if d<=10: pairs.append((i,j,d))
class UF:
    def __init__(s,n): s.p=list(range(n))
    def f(s,x):
        while s.p[x]!=x: s.p[x]=s.p[s.p[x]]; x=s.p[x]
        return x
    def u(s,a,b):
        ra,rb=s.f(a),s.f(b)
        if ra!=rb: s.p[rb]=ra
uf=UF(len(y))
for i,j,d in pairs:
    if (d<=6 and y[i]==y[j]) or (d<=10 and y[i]!=y[j]): uf.u(i,j)
roots=[uf.f(i) for i in range(len(y))]
# component label = lexicographically smallest surface id
comp={}
for i,r in enumerate(roots):
    comp[r]=min(comp.get(r,sids[i]),sids[i])
gstr=np.array([comp[r] for r in roots])
gnum=np.array([ {v:k for k,v in enumerate(sorted(set(gstr)))}[g] for g in gstr])
def split3(g,rs=42,tf=0.6):
    idx=np.arange(len(g))
    tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=1-tf,random_state=rs).split(idx,groups=g))
    va,te=next(GroupShuffleSplit(n_splits=1,test_size=0.5,random_state=rs+1).split(idx[rest],groups=g[rest]))
    return tr,rest[va],rest[te]
for nm,g in (("string-sorted",gstr),("numeric-reindex",gnum)):
    tr,va,te=split3(g)
    print(nm, len(tr),len(va),len(te), "pos:", int((y[tr]=="Positive").sum()), int((y[va]=="Positive").sum()), int((y[te]=="Positive").sum()))
