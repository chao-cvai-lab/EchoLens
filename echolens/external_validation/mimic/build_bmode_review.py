"""Build the B-mode physician review page, view_review.html: each of the top five detections is marked correct (TP) or
incorrect (FP), and the classifier view is marked correct, incorrect or unsure.

The page loads the frames by relative path. Verdicts stay in the browser until they are exported (JSON or CSV).
"""
import collections
import json
import os

import pandas as pd

from echolens import ontology
from echolens.postprocessing.view_assignment import ALIAS

TOPK = 5

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>View Adjudication</title>
<style>
:root{--s:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#8a8982;--gr:#e4e3de;
--b:#2a78d6;--o:#eb6834;--g:#1baf7a;--y:#eda100;--v:#6250d6;}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--s:#141413;--ink:#f5f4ee;
--ink2:#c9c7bd;--mut:#8a8982;--gr:#2b2a28;}}
:root[data-theme=dark]{--s:#141413;--ink:#f5f4ee;--ink2:#c9c7bd;--gr:#2b2a28;}
*{box-sizing:border-box}
body{margin:0;background:var(--s);color:var(--ink);
font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;}
header{position:sticky;top:0;background:var(--s);border-bottom:1px solid var(--gr);
padding:10px 16px;z-index:10;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0 10px 0 0;font-weight:650}
button,select{font:inherit;padding:5px 10px;border:1px solid var(--gr);border-radius:7px;
background:transparent;color:var(--ink);cursor:pointer}
button.p{background:var(--b);color:#fff;border-color:var(--b)}
button.sm{padding:2px 8px;font-size:12.5px}
.wrap{padding:16px;max-width:1240px;margin:0 auto}
.card{border:1px solid var(--gr);border-radius:11px;padding:14px;margin-bottom:16px;
display:grid;grid-template-columns:430px 1fr;gap:18px}
@media(max-width:900px){.card{grid-template-columns:1fr}}
canvas{width:100%;height:auto;border-radius:8px;background:#000;display:block}
.k{color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em;
margin:10px 0 4px}
.chip{display:inline-block;padding:2px 8px;border:1px solid var(--gr);border-radius:999px;
margin:0 5px 5px 0;font-size:12.5px}
.chip.hit{border-color:var(--g);color:var(--g)}
.big{font-size:17px;font-weight:650}
.agree{color:var(--g)} .dis{color:var(--o);font-weight:650}
table{border-collapse:collapse;width:100%;font-size:12.5px}
td,th{text-align:left;padding:4px 7px;border-bottom:1px solid var(--gr)}
th{color:var(--mut);font-weight:550}
tr.det{cursor:pointer} tr.det:hover{background:rgba(42,120,214,.09)}
tr.det.tp td:first-child{box-shadow:inset 3px 0 0 var(--g)}
tr.det.fp td:first-child{box-shadow:inset 3px 0 0 var(--o)}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;
vertical-align:-1px}
.q{border-top:1px solid var(--gr);margin-top:12px;padding-top:10px}
.row{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin:5px 0}
.done{outline:2px solid var(--g)}
textarea{width:100%;font:inherit;padding:6px;border:1px solid var(--gr);border-radius:7px;
background:transparent;color:var(--ink)}
#prog{color:var(--ink2)}
</style></head><body>
<header>
<h1>View adjudication</h1>
<span id="prog"></span>
<select id="filt">
 <option value="all">all frames</option>
 <option value="todo">only unreviewed</option>
</select>
<button id="exp" class="p">Export frame CSV</button>
<button id="expd">Export detection CSV</button>
<button id="expj">Export JSON</button>
<button id="th">Theme</button>
</header>
<div class="wrap" id="list"></div>
<script>
const DATA = __PAYLOAD__;
const KEY = "mimic_view_adjudication_v2";
const NL = String.fromCharCode(10);
let ann = {};
try { ann = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch(e) { ann = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(ann)); } catch(e){} };
const A = im => (ann[im] = ann[im] || {dets:{}});

const COL = {tp:"#1baf7a", fp:"#eb6834", none:"#dcdcd4"};

function painter(cv, it){
  const img = new Image();
  let ready = false, hot = -1;
  const paint = () => {
    if (!ready) return;
    const S = 640; cv.width = S; cv.height = S;
    const x = cv.getContext("2d");
    x.drawImage(img, 0, 0, S, S);
    const a = A(it.image);
    it.top.forEach((d,i) => {
      const st = a.dets[i] || "none";
      const w = d.box[2]-d.box[0], h = d.box[3]-d.box[1];
      if (i === hot){ x.strokeStyle = "#2a78d6"; x.lineWidth = 5;
        x.strokeRect(d.box[0]-2, d.box[1]-2, w+4, h+4); }
      x.strokeStyle = COL[st]; x.lineWidth = (i===hot)?3:2.2;
      x.strokeRect(d.box[0], d.box[1], w, h);
      const lab = String(i+1);
      x.font = "700 16px sans-serif";
      const tw = x.measureText(lab).width;
      x.fillStyle = COL[st];
      x.fillRect(d.box[0], Math.max(0,d.box[1]-19), tw+10, 19);
      x.fillStyle = (st==="none")?"#0b0b0b":"#ffffff";
      x.fillText(lab, d.box[0]+5, Math.max(14, d.box[1]-5));
    });
  };
  img.onload = () => { ready = true; paint(); };
  img.src = it.file;
  return {paint, hover:(i)=>{hot=i; paint();}};
}

function card(it){
  const d = document.createElement("div");
  d.className = "card"; d.id = "c_" + it.image;
  const a = A(it.image);
  const opts = DATA.views.map(v => `<option ${a.correct_view===v?"selected":""}>${v}</option>`).join("");
  d.innerHTML = `
   <div><canvas></canvas>
     <div class="row" style="margin-top:8px">
       <button class="sm" data-all="tp">all TP</button>
       <button class="sm" data-all="fp">all FP</button>
       <button class="sm" data-all="">clear</button>
       <span id="dc_${it.image}" style="color:var(--mut);font-size:12.5px"></span>
     </div>
   </div>
   <div>
     <div class="big">VC says <span style="color:var(--b)">${it.view_vc}</span>
       <span style="color:var(--mut);font-weight:400">p=${it.prob_vc}</span></div>
     <div class="k">Structures anticipated for ${it.view_vc}</div>
     <div>${it.anticipated.map(s=>`<span class="chip ${it.found.includes(s)?"hit":""}">${s}</span>`).join("")}</div>
     <div class="k">EchoLens implied view
       <span class="${it.agree?"agree":"dis"}">${it.implied_view||"—"}
       ${it.agree?"(agrees)":"(DISAGREES)"}</span>
       <span style="color:var(--mut)">share ${it.implied_share}</span></div>
     <div class="k">Detections — mark each correct (TP) or incorrect (FP)</div>
     <table><tr><th>#</th><th>structure</th><th>class view</th><th>score</th>
       <th style="text-align:center">TP</th><th style="text-align:center">FP</th></tr>
     ${it.top.map((t,i)=>`<tr class="det" data-i="${i}">
        <td><span class="sw" style="background:${COL[(a.dets[i]||"none")]}"></span>${i+1}</td>
        <td>${t.structure}</td><td>${t.view}</td><td>${t.score}</td>
        <td style="text-align:center"><input type="radio" name="d_${it.image}_${i}" value="tp" ${a.dets[i]==="tp"?"checked":""}></td>
        <td style="text-align:center"><input type="radio" name="d_${it.image}_${i}" value="fp" ${a.dets[i]==="fp"?"checked":""}></td>
       </tr>`).join("")}
     </table>
     <div class="q">
       <div class="row"><b>Is the VC view correct?</b>
         <label><input type="radio" name="v_${it.image}" value="yes" ${a.vc_correct==="yes"?"checked":""}> yes</label>
         <label><input type="radio" name="v_${it.image}" value="no" ${a.vc_correct==="no"?"checked":""}> no</label>
         <label><input type="radio" name="v_${it.image}" value="unsure" ${a.vc_correct==="unsure"?"checked":""}> unsure / poor quality</label>
         <span>correct view: <select class="cv"><option value="">—</option>${opts}</select></span>
       </div>
       <div class="row" style="flex-wrap:nowrap"><textarea rows="2" placeholder="notes (optional)">${a.notes||""}</textarea></div>
     </div>
   </div>`;
  const P = painter(d.querySelector("canvas"), it);
  const counts = () => {
    const a2 = A(it.image);
    const tp = Object.values(a2.dets).filter(v=>v==="tp").length;
    const fp = Object.values(a2.dets).filter(v=>v==="fp").length;
    d.querySelector("#dc_"+it.image).textContent =
      `${tp} TP · ${fp} FP · ${it.top.length-tp-fp} unmarked`;
    d.querySelectorAll("tr.det").forEach(tr=>{
      const i = +tr.dataset.i, st = a2.dets[i]||"none";
      tr.classList.toggle("tp", st==="tp"); tr.classList.toggle("fp", st==="fp");
      tr.querySelector(".sw").style.background = COL[st];
    });
  };
  const rec = () => {
    const a2 = A(it.image);
    const g = n => { const e = d.querySelector(`input[name="${n}_${it.image}"]:checked`); return e?e.value:""; };
    a2.vc_correct = g("v");
    a2.correct_view = d.querySelector(".cv").value;
    a2.notes = d.querySelector("textarea").value;
    a2.vc_view = it.view_vc; a2.implied = it.implied_view; a2.agree = it.agree;
    it.top.forEach((t,i)=>{
      const e = d.querySelector(`input[name="d_${it.image}_${i}"]:checked`);
      if (e) a2.dets[i] = e.value;
    });
    d.classList.toggle("done", !!a2.vc_correct);
    counts(); P.paint(); save(); prog();
  };
  d.querySelectorAll("input,select,textarea").forEach(e => e.addEventListener("change", rec));
  d.querySelector("textarea").addEventListener("input", rec);
  d.querySelectorAll("tr.det").forEach(tr => {
    const i = +tr.dataset.i;
    tr.addEventListener("mouseenter", ()=>P.hover(i));
    tr.addEventListener("mouseleave", ()=>P.hover(-1));
    tr.addEventListener("click", ev => {
      if (ev.target.tagName === "INPUT") return;
      const a2 = A(it.image);
      a2.dets[i] = a2.dets[i]==="tp" ? "fp" : a2.dets[i]==="fp" ? undefined : "tp";
      if (a2.dets[i]===undefined) delete a2.dets[i];
      const sel = d.querySelector(`input[name="d_${it.image}_${i}"][value="${a2.dets[i]}"]`);
      d.querySelectorAll(`input[name="d_${it.image}_${i}"]`).forEach(x=>x.checked=false);
      if (sel) sel.checked = true;
      counts(); P.paint(); save(); prog();
    });
  });
  d.querySelectorAll("button[data-all]").forEach(b => b.addEventListener("click", ()=>{
    const a2 = A(it.image), v = b.dataset.all;
    it.top.forEach((t,i)=>{ if(v) a2.dets[i]=v; else delete a2.dets[i]; });
    d.querySelectorAll('input[type=radio]').forEach(x=>{
      if (x.name.startsWith("d_")) x.checked = v ? (x.value===v) : false; });
    counts(); P.paint(); save(); prog();
  }));
  if (a.vc_correct) d.classList.add("done");
  counts();
  return d;
}

function prog(){
  const n = DATA.items.filter(i => (ann[i.image]||{}).vc_correct).length;
  const bad = DATA.items.filter(i => (ann[i.image]||{}).vc_correct === "no").length;
  let tp=0, fp=0, tot=0;
  DATA.items.forEach(i => { tot += i.top.length;
    const dd = (ann[i.image]||{}).dets || {};
    Object.values(dd).forEach(v => { if(v==="tp") tp++; if(v==="fp") fp++; }); });
  document.getElementById("prog").textContent =
    `${n}/${DATA.items.length} frames done · ${bad} VC errors · ` +
    `detections ${tp} TP / ${fp} FP of ${tot}` +
    (tp+fp ? ` (precision ${(tp/(tp+fp)).toFixed(3)})` : "");
}

function render(){
  const f = document.getElementById("filt").value;
  const L = document.getElementById("list"); L.innerHTML = "";
  DATA.items.filter(i => f==="all" || !(ann[i.image]||{}).vc_correct)
            .forEach(i => L.appendChild(card(i)));
  prog();
}
document.getElementById("filt").addEventListener("change", render);
document.getElementById("th").onclick = () => {
  const r = document.documentElement;
  r.dataset.theme = r.dataset.theme === "dark" ? "light" : "dark";
};
function dl(name, text, type){
  const b = new Blob([text], {type}); const u = URL.createObjectURL(b);
  const el = document.createElement("a"); el.href = u; el.download = name; el.click();
  URL.revokeObjectURL(u);
}
document.getElementById("exp").onclick = () => {
  const h = ["image","vc_view","implied_view","agree",
             "vc_correct","correct_view","n_det","n_tp","n_fp","notes"];
  const rows = [h.join(",")];
  DATA.items.forEach(i => { const a = ann[i.image]||{}; const dd = a.dets||{};
    const tp = Object.values(dd).filter(v=>v==="tp").length;
    const fp = Object.values(dd).filter(v=>v==="fp").length;
    rows.push([i.image,i.view_vc,i.implied_view,i.agree,a.vc_correct||"",
      a.correct_view||"",i.top.length,tp,fp,
      '"'+String(a.notes||"").replace(/"/g,'""')+'"'].join(","));});
  dl("view_adjudication_frames.csv", rows.join(NL), "text/csv");
};
document.getElementById("expd").onclick = () => {
  const h = ["image","vc_view","det_rank","structure","det_class_view",
             "score","verdict","vc_correct","correct_view"];
  const rows = [h.join(",")];
  DATA.items.forEach(i => { const a = ann[i.image]||{}; const dd = a.dets||{};
    i.top.forEach((t,k) => rows.push([i.image,i.view_vc,k+1,t.structure,t.view,t.score,
      dd[k]||"",a.vc_correct||"",a.correct_view||""].join(",")));});
  dl("view_adjudication_detections.csv", rows.join(NL), "text/csv");
};
document.getElementById("expj").onclick = () =>
  dl("view_adjudication.json", JSON.stringify(ann,null,2), "application/json");
render();
</script></body></html>"""


def main():
    names = ontology.bmode_classes()
    view_structs = collections.defaultdict(set)
    for n in names:
        view, s = n.split("_", 1)
        view_structs[view].add(ALIAS.get(s, s))

    man = pd.read_csv("manifest.csv")
    items = []
    for r in man[man.in_review == 1].itertuples():
        dets, mass = [], collections.defaultdict(float)
        for line in open(os.path.join("echolens_result", r.image + ".txt")):
            c, cx, cy, w, h, s = (float(v) for v in line.split()[:6])
            view, st = names[int(c)].split("_", 1)
            mass[view] += s
            dets.append(dict(view=view, structure=ALIAS.get(st, st), score=round(s, 4),
                             box=[round(v * 640, 1) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]))
        top = sorted(dets, key=lambda d: -d["score"])[:TOPK]
        implied = max(mass, key=mass.get) if mass else ""
        items.append(dict(image=r.image, file=f"frames640/{r.image}.jpg", view_vc=r.view_ourVC,
                          prob_vc=round(float(r.view_prob_ourVC), 3), anticipated=sorted(view_structs[r.view_ourVC]),
                          implied_view=implied, implied_share=round(mass[implied] / sum(mass.values()), 3) if mass else 0,
                          agree=implied == r.view_ourVC, top=top, found=sorted({d["structure"] for d in top})))
    with open("view_review.html", "w") as f:
        f.write(HTML.replace("__PAYLOAD__", json.dumps(dict(items=items, views=sorted(view_structs)))))
    print(f"wrote view_review.html: {len(items)} frames, {sum(len(i['top']) for i in items)} detections")


if __name__ == "__main__":
    main()
