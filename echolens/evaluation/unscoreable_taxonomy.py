"""Classify detections of structures that are not annotated on the frame (top five boxes per frame).

L: the predicted class belongs to another view of the same family (PSAX, subcostal or apical); X: to another family;
S: to the frame's own view.
"""
import json, os, collections, math, argparse, statistics
ALIAS = {"TV": "Tricuspid Valve", "Apex": "LV Apex"}
TOPK, NMS_T = 5, 0.7

def wilson(k, n, z=1.96):
    if n == 0: return (float('nan'),)*3
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return p, max(0,c-h), min(1,c+h)
def ci(k, n):
    if n == 0: return "n/a"
    p,lo,hi = wilson(k,n); return f"{k}/{n}={100*p:.1f}% [{100*lo:.1f}-{100*hi:.1f}]"
def iou(a,b):
    x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    if x1<=x0 or y1<=y0: return 0.0
    I=(x1-x0)*(y1-y0); U=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I
    return I/U if U>0 else 0.0
def family(v):
    if v.startswith("PSAX"): return "PSAX"
    if v.startswith("Subcostal"): return "Subcostal"
    if v in ("A2C","A3C","A4C","A5C"): return "apical"
    return v

ap = argparse.ArgumentParser()
ap.add_argument("--queryset", required=True); ap.add_argument("--gt", required=True)
ap.add_argument("--pred-dir", required=True); ap.add_argument("--label", required=True)
a = ap.parse_args()

g = json.load(open(a.gt))
cat = {c["id"]: c["name"] for c in g["categories"]}
so = lambda n: (lambda s: ALIAS.get(s, s))(n.split("_", 1)[1])
vstruct = collections.defaultdict(set)
for n in cat.values(): vstruct[n.split("_",1)[0]].add(so(n))

qs = [json.loads(l) for l in open(a.queryset)]
fname = {q["image_id"]: q["file_name"] for q in qs}
vof   = {q["image_id"]: q["view"] for q in qs}
keep  = set(fname)
gtb, gtall = collections.defaultdict(list), collections.defaultdict(list)
for x in g["annotations"]:
    if x["image_id"] not in keep: continue
    b = x["bbox"]; box = [b[0],b[1],b[0]+b[2],b[1]+b[3]]
    st = so(cat[x["category_id"]])
    gtb[(x["image_id"], st)].append(box); gtall[x["image_id"]].append((st, box))

TP=FPg=0; L=X=S=0; missing=0
pair = collections.Counter(); pair_iou = collections.defaultdict(list)
Lgeo = collections.Counter()
for iid, fn in fname.items():
    p = os.path.join(a.pred_dir, fn.rsplit(".jpg",1)[0] + ".txt")
    if not os.path.exists(p): missing += 1; continue
    dets = []
    for line in open(p):
        q = line.split()
        if len(q) < 6: continue
        c = int(float(q[0]))
        if c not in cat: continue
        cx,cy,w,h,s = (float(v) for v in q[1:6])
        dets.append((s,[(cx-w/2)*640,(cy-h/2)*640,(cx+w/2)*640,(cy+h/2)*640],so(cat[c]),cat[c]))
    dets.sort(key=lambda t: -t[0])
    grp = collections.defaultdict(list)
    for s,b,st,cn in dets[:TOPK]: grp[st].append((s,b,cn))
    gv = vof[iid]
    for st,lst in grp.items():
        kept=[]
        for s,b,cn in sorted(lst,key=lambda t:-t[0]):
            if all(iou(b,kb)<NMS_T for _,kb,_ in kept): kept.append((s,b,cn))
        for s,b,cn in kept:
            if gtb[(iid,st)]:
                if any(iou(b,x)>=0.5 for x in gtb[(iid,st)]): TP+=1
                else: FPg+=1
                continue
            tv = cn.split("_",1)[0]
            best = max([iou(b,ob) for _,ob in gtall[iid]], default=0.0)
            if tv == gv: S+=1
            elif family(tv) == family(gv):
                L+=1; pair[(gv,cn)]+=1; pair_iou[(gv,cn)].append(best)
                Lgeo["on annotated anatomy (IoU>=0.5)" if best>=0.5 else
                     "partial (0.3-0.5)" if best>=0.3 else
                     "grazing (0-0.3)" if best>0 else "disjoint from all GT"] += 1
            else: X+=1
U = TP+FPg+L+X+S
print(f"### {a.label}")
print(f"units {U} = TP {TP} + FP-with-GT {FPg} + unscoreable {L+X+S}")
print(f"  L  sibling-view confusion (same family)       : {L:>4}  ({100*L/U:.1f}% of units)")
print(f"  X  cross-family                               : {X:>4}  ({100*X/U:.1f}%)")
print(f"  S  own-view schema lacks the structure        : {S:>4}  ({100*S/U:.1f}%)")
print(f"\nPrecision ladder")
print(f"  strict, all units charged      : {ci(TP, U)}")
print(f"  excluding L (sibling-view conf) : {ci(TP, U-L)}")
print(f"  scoreable units only           : {ci(TP, TP+FPg)}")
if L:
    print(f"\nSibling-view confusion pairs (GT view <- predicted class), with box geometry")
    print(f"  {'GT view':<17}{'predicted class':<34}{'n':>4}  {'median best IoU vs any GT box'}")
    for (gv,cn),n in pair.most_common():
        print(f"  {gv:<17}{cn:<34}{n:>4}  {statistics.median(pair_iou[(gv,cn)]):.2f}")
    print(f"\n  where the L boxes sit:")
    for k,v in Lgeo.most_common(): print(f"    {k:<34}{v:>4}  ({100*v/L:.0f}%)")
