"""Select the B-mode confidence threshold on the internal validation set, then report it once on the internal test set
and on CAMUS. The test sets are never used for selection.

Every box at or above the threshold is counted, after NMS at IoU 0.7 within each structure, whatever its view label.
A box is correct at IoU >= 0.5. Recall is the share of all labelled structures found. MIMIC-IV-ECHO has no reference
boxes; it is scored from physician review in ``external_validation/mimic/``.
"""
from echolens.paths import PATHS  # noqa: E402  (data locations: configs/paths.yaml)
import json, os, collections, math
ALIAS={"TV":"Tricuspid Valve","Apex":"LV Apex"}; NMS=0.7
def wilson(k,n,z=1.96):
    if n==0: return (float('nan'),)*3
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return p,max(0,c-h),min(1,c+h)
def ci(k,n):
    if n==0: return "n/a"
    p,lo,hi=wilson(k,n); return f"{100*p:.1f}% [{100*lo:.0f}-{100*hi:.0f}]"
def iou(a,b):
    x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    if x1<=x0 or y1<=y0: return 0.0
    I=(x1-x0)*(y1-y0); U=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I
    return I/U if U>0 else 0.0
def load(gtp,qsp,pred):
    g=json.load(open(gtp)); cat={c["id"]:c["name"] for c in g["categories"]}
    so=lambda n:(lambda s:ALIAS.get(s,s))(n.split("_",1)[1])
    vs=collections.defaultdict(set)
    for n in cat.values(): vs[n.split("_",1)[0]].add(so(n))
    qs=[json.loads(l) for l in open(qsp)]
    fn_={q["image_id"]:q["file_name"] for q in qs}; vof={q["image_id"]:q["view"] for q in qs}
    gtb=collections.defaultdict(list)
    for x in g["annotations"]:
        if x["image_id"] not in fn_: continue
        b=x["bbox"]; gtb[(x["image_id"],so(cat[x["category_id"]]))].append([b[0],b[1],b[0]+b[2],b[1]+b[3]])
    raw={}
    for iid,f in fn_.items():
        p=os.path.join(pred,f.rsplit(".jpg",1)[0]+".txt")
        if not os.path.exists(p): continue
        d=[]
        for line in open(p):
            q=line.split()
            if len(q)<6: continue
            k=int(float(q[0]))
            if k not in cat: continue
            cx,cy,w,h,s=(float(v) for v in q[1:6])
            d.append((s,[(cx-w/2)*640,(cy-h/2)*640,(cx+w/2)*640,(cy+h/2)*640],so(cat[k])))
        d.sort(key=lambda t:-t[0]); raw[iid]=d
    return raw,gtb,vof,vs
def score(D,thr):
    raw,gtb,vof,vs=D
    TP=FPg=FPn=0; H=C=0; F=0
    for iid,d in raw.items():
        grp=collections.defaultdict(list)
        for s,b,st in d:
            if s>=thr: grp[st].append((s,b))
        hit=set(); ok=False
        for st,lst in grp.items():
            kept=[]
            for s,b in sorted(lst,key=lambda t:-t[0]):
                if all(iou(b,kb)<NMS for _,kb in kept): kept.append((s,b))
            for s,b in kept:
                G=gtb[(iid,st)]
                if G and any(iou(b,x)>=0.5 for x in G): TP+=1; hit.add(st); ok=True
                elif G: FPg+=1
                else: FPn+=1
        F+=ok
        exp={st for st in vs[vof[iid]] if gtb[(iid,st)]}
        H+=len(hit&exp); C+=len(exp)
    U=TP+FPg+FPn
    P=TP/U if U else 0; R=H/C if C else 0
    return dict(U=U,TP=TP,FPg=FPg,FPn=FPn,P=P,R=R,H=H,C=C,
                F1=2*P*R/(P+R) if P+R else 0, frames=F, n=len(raw))
BASE=f"{PATHS.bmode_coco}"
VAL =load(f"{BASE}/instances_val.json","logs/queryset_internal_val.jsonl",PATHS.bmode_val_pred)
TEST=load(f"{BASE}/instances_test.json","logs/queryset_internal_test.jsonl",
          f"{PATHS.bmode_test_pred}")
CAM =load(PATHS.camus_GT_boxes,"logs/queryset_camus_box.jsonl",
          f"{PATHS.camus_pred}")
print(f"frames: val {VAL[0] and len(VAL[0])} | test {len(TEST[0])} | CAMUS {len(CAM[0])}\n")
grid=[round(0.05*i,2) for i in range(1,19)]
print("=== internal VALIDATION sweep (selection set) ===")
print(f"  {'thr':>5}{'units':>7}{'TP':>6}{'prec-all':>10}{'recall':>9}{'F1':>8}{'frames>=1':>11}")
rows={}
for t in grid:
    r=score(VAL,t); rows[t]=r
    print(f"  {t:>5}{r['U']:>7}{r['TP']:>6}{100*r['P']:>9.1f}%{100*r['R']:>8.1f}%{100*r['F1']:>7.1f}%{100*r['frames']/r['n']:>10.0f}%")
best_f1=max(grid,key=lambda t:rows[t]['F1'])
cand=[t for t in grid if rows[t]['R']>=0.80]
best_p_at_r80=max(cand,key=lambda t:rows[t]['P']) if cand else None
print(f"\nVal-selected candidates:")
print(f"  A) max F1            -> thr {best_f1}  (val P {100*rows[best_f1]['P']:.1f}% R {100*rows[best_f1]['R']:.1f}%)")
if best_p_at_r80 is not None:
    print(f"  B) max P s.t. R>=80% -> thr {best_p_at_r80}  (val P {100*rows[best_p_at_r80]['P']:.1f}% R {100*rows[best_p_at_r80]['R']:.1f}%)")
print("\n=== applying the val-selected thresholds ONCE to held-out data ===")
for name,t in [("A) max-F1",best_f1)]+([("B) P@R>=80",best_p_at_r80)] if best_p_at_r80 is not None else []):
    print(f"\n-- {name}: threshold {t} (selected on val) --")
    for lab,D in [("internal test",TEST),("CAMUS (external)",CAM)]:
        r=score(D,t)
        print(f"   {lab:<22} units {r['U']:>5} | prec-all {ci(r['TP'],r['U'])} | "
              f"prec-scoreable {ci(r['TP'],r['TP']+r['FPg'])} | recall {ci(r['H'],r['C'])} | "
              f"frames>=1 {r['frames']}/{r['n']}")
