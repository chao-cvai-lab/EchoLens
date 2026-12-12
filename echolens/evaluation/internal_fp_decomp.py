"""Annotation density per view and false positives of the top five boxes per frame (internal test set).

False positives are split into boxes of a structure that is annotated on the frame (wrong place) and boxes of a
structure that is not annotated on it (cannot be scored).
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections, math
COCO_DIR=(f"{PATHS.bmode_coco}")
PRED_DIR=(f"{PATHS.bmode_test_pred}")
TOPK,NMS_T,IOU_T=5,0.7,0.5
ALIAS={"TV":"Tricuspid Valve","Apex":"LV Apex"}
def wilson(k,n,z=1.96):
    if n==0: return (float('nan'),)*3
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return p,max(0,c-h),min(1,c+h)
def ci(k,n):
    if n==0: return "n/a"
    p,lo,hi=wilson(k,n); return f"{k}/{n}={100*p:.0f}% [{100*lo:.0f}-{100*hi:.0f}]"
def iou(a,b):
    x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    if x1<=x0 or y1<=y0: return 0.0
    I=(x1-x0)*(y1-y0); U=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I
    return I/U if U>0 else 0.0
g=json.load(open(f"{COCO_DIR}/instances_test.json"))
cat={c["id"]:c["name"] for c in g["categories"]}
so=lambda n:(lambda s:ALIAS.get(s,s))(n.split("_",1)[1])
qs=[json.loads(l) for l in open("logs/queryset_internal_test.jsonl")]
keep={q["image_id"] for q in qs}; fname={q["image_id"]:q["file_name"] for q in qs}
vof={q["image_id"]:q["view"] for q in qs}
gtb=collections.defaultdict(list)
for x in g["annotations"]:
    if x["image_id"] not in keep: continue
    b=x["bbox"]; gtb[(x["image_id"],so(cat[x["category_id"]]))].append([b[0],b[1],b[0]+b[2],b[1]+b[3]])
nstr=collections.Counter()
for (iid,st) in gtb: nstr[iid]+=1
V=sorted(set(vof.values()))
print("GT ANNOTATION DENSITY -- how many structures are annotated per frame")
print(f"{'GT view':<17}{'frames':>7}{'mean GT structures/frame':>26}{'top-5 slots':>13}")
for v in V:
    fr=[i for i in fname if vof[i]==v]
    m=sum(nstr[i] for i in fr)/len(fr)
    print(f"{v:<17}{len(fr):>7}{m:>26.1f}{TOPK:>13}")
print(f"{'ALL':<17}{len(fname):>7}{sum(nstr.values())/len(fname):>26.1f}\n")

print("FALSE-POSITIVE DECOMPOSITION (top-5, NMS@0.7, view-independent)")
print("  'no GT for that structure' = the structure is not annotated on that frame,")
print("  so the unit CANNOT be scored right -- it is not demonstrably wrong either.")
print(f"\n{'GT view':<17}{'units':>7}{'TP':>6}{'FP: GT exists':>15}{'FP: no GT':>11}"
      f"{'precision among scoreable':>28}")
T=F1=F2=0
for v in V:
    tp=fp_g=fp_n=0
    for iid in [i for i in fname if vof[i]==v]:
        p=os.path.join(PRED_DIR,fname[iid].rsplit(".jpg",1)[0]+".txt")
        if not os.path.exists(p): continue
        dets=[]
        for line in open(p):
            q=line.split()
            if len(q)<6: continue
            c=int(float(q[0]))
            if c not in cat: continue
            cx,cy,w,h,s=(float(x) for x in q[1:6])
            dets.append((s,[(cx-w/2)*640,(cy-h/2)*640,(cx+w/2)*640,(cy+h/2)*640],so(cat[c])))
        dets.sort(key=lambda t:-t[0])
        gg=collections.defaultdict(list)
        for s,b,st in dets[:TOPK]: gg[st].append((s,b))
        for st,lst in gg.items():
            kept=[]
            for s,b in sorted(lst,key=lambda t:-t[0]):
                if all(iou(b,kb)<NMS_T for _,kb in kept): kept.append((s,b))
            for s,b in kept:
                if gtb[(iid,st)]:
                    if any(iou(b,x)>=IOU_T for x in gtb[(iid,st)]): tp+=1
                    else: fp_g+=1
                else: fp_n+=1
    T+=tp; F1+=fp_g; F2+=fp_n
    print(f"{v:<17}{tp+fp_g+fp_n:>7}{tp:>6}{fp_g:>15}{fp_n:>11}{ci(tp,tp+fp_g):>28}")
print(f"{'POOLED':<17}{T+F1+F2:>7}{T:>6}{F1:>15}{F2:>11}{ci(T,T+F1):>28}")
print(f"\nnaive precision (all units)        : {ci(T,T+F1+F2)}")
print(f"precision among SCOREABLE units    : {ci(T,T+F1)}")
print(f"share of units with no GT to match : {100*F2/(T+F1+F2):.0f}%")
