"""Build the spectral Doppler physician review page, doppler_review.html.

The reviewer records the signal type and image quality before the detections are shown (saved as "pre"), then marks each
of the top five detections correct (TP), incorrect (FP) or undecidable. Verdicts stay in the browser until exported.
"""
import json
import os

import pandas as pd

from echolens import ontology

TOPK = 5
NOT_IN_ONTOLOGY = ["Hepatic Vein", "Pulmonary Vein", "MV forward flow", "Abdominal Aorta regurgitant",
                   "other - not in ontology"]

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MIMIC Spectral Doppler Review</title>
<style>
:root{--bg:#f7f7f8;--panel:#fff;--ink:#17181a;--ink2:#55585e;--muted:#8a8f98;
--line:#e3e5e9;--tp:#1f9d55;--fp:#e07b39;--un:#8257c5;--accent:#2f6fd0}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#15171a;
--panel:#1d2024;--ink:#eceef1;--ink2:#b3b8c0;--muted:#848b95;--line:#2b2f35}}
:root[data-theme=dark]{--bg:#15171a;--panel:#1d2024;--ink:#eceef1;--ink2:#b3b8c0;
--muted:#848b95;--line:#2b2f35}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.5 ui-sans-serif,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;z-index:9;background:var(--panel);
border-bottom:1px solid var(--line);padding:10px 16px;display:flex;
gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:650}
.stat{font-variant-numeric:tabular-nums;color:var(--ink2)}
.stat b{color:var(--ink)}
button,select{font:inherit;color:var(--ink);background:var(--panel);
border:1px solid var(--line);border-radius:7px;padding:5px 10px;cursor:pointer}
button:hover{border-color:var(--accent)}
button:disabled{opacity:.45;cursor:not-allowed}
main{padding:16px;display:flex;flex-direction:column;gap:16px;max-width:1180px;margin:0 auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;
padding:14px;display:grid;grid-template-columns:minmax(0,440px) 1fr;gap:16px}
@media(max-width:860px){.card{grid-template-columns:1fr}}
.wrap{position:relative;width:100%;aspect-ratio:1}
.wrap img{width:100%;height:100%;object-fit:contain;border-radius:8px;
background:#000;display:block}
.wrap svg{position:absolute;inset:0;width:100%;height:100%}
table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);
font-variant-numeric:tabular-nums}
th{color:var(--muted);font-weight:600;font-size:12px}
tr.det{cursor:pointer}
tr.det:hover{background:rgba(47,111,208,.07)}
tr.det.tp{background:rgba(31,157,85,.10)}
tr.det.fp{background:rgba(224,123,57,.10)}
tr.det.unsure{background:rgba(130,87,197,.10)}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:12px;
border:1px solid var(--line);color:var(--ink2);margin-right:4px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:10px}
label.q{color:var(--ink2);font-size:13px}
.done{outline:2px solid var(--tp)}
.gate{border:1px dashed var(--un);border-radius:10px;padding:12px;margin-top:4px}
.gate h3{margin:0 0 4px;font-size:13px;color:var(--un)}
.gate p{margin:0 0 8px;color:var(--ink2);font-size:12.5px}
footer{padding:0 16px 40px;max-width:1180px;margin:0 auto;color:var(--muted);font-size:12px}
</style></head><body>
<header>
  <h1>MIMIC spectral Doppler &mdash; detection review</h1>
  <span class="stat">frames <b id="sdone">0</b>/<b id="stot">0</b></span>
  <span class="stat">TP <b id="stp">0</b> / FP <b id="sfp">0</b> / ? <b id="sun">0</b></span>
  <span class="stat">precision <b id="sprec">&ndash;</b></span>
  <select id="filter">
    <option value="all">all frames</option>
    <option value="todo">unreviewed</option>
  </select>
  <button id="exd">detection CSV</button>
  <button id="exf">frame CSV</button>
  <button id="exj">JSON</button>
  <button id="theme">theme</button>
</header>
<main id="main"></main>
<footer>
Credentialed MIMIC data: annotations stay in this browser until you export them.
</footer>
<script>
const DATA = __DATA__, FLOWS = __FLOWS__, OOO = __OOO__;
const KEY = "doppler_review_v1";
let ann = {};
try { ann = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { ann = {}; }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(ann)); } catch (e) {} };
const rec = id => (ann[id] = ann[id] || {flow: "", quality: "", v: {}});
const COL = {TP: "#1f9d55", FP: "#e07b39", UNSURE: "#8257c5"};
const judged = id => Object.keys((ann[id] || {}).v || {}).length > 0;
const gated = it => !(ann[it.image] || {}).revealed;

function boxes(it, id, hidden) {
  const a = rec(id);
  let s = "";
  if (hidden) return s;
  it.top.forEach((d, i) => {
    const v = a.v[i], col = COL[v] || "#2f6fd0", w = v ? 3 : 2;
    s += `<g class="bx" data-i="${i}"><rect x="${d.box[0]}" y="${d.box[1]}"
      width="${Math.max(1,d.box[2]-d.box[0])}" height="${Math.max(1,d.box[3]-d.box[1])}"
      fill="none" stroke="${col}" stroke-width="${w}" opacity="${v?1:.85}"/>
      <circle cx="${d.box[0]+11}" cy="${d.box[1]+11}" r="10" fill="${col}"/>
      <text x="${d.box[0]+11}" y="${d.box[1]+15}" font-size="12" fill="#fff"
        text-anchor="middle" font-family="sans-serif">${i+1}</text></g>`;
  });
  return s;
}

const flowOptions = sel => `<option value="">&mdash; choose &mdash;</option>` +
  FLOWS.map(x => `<option ${sel===x?"selected":""}>${x}</option>`).join("") +
  `<optgroup label="NOT in the model's ontology">` +
  OOO.map(x => `<option ${sel===x?"selected":""}>${x}</option>`).join("") +
  `</optgroup><option ${sel==="unsure"?"selected":""}>unsure</option>` +
  `<option ${sel==="not spectral"?"selected":""}>not spectral</option>`;

function render() {
  const f = document.getElementById("filter").value;
  const list = DATA.filter(it => f === "all" || !judged(it.image));
  const m = document.getElementById("main");
  m.innerHTML = list.map(it => {
    const id = it.image, a = rec(id), hide = gated(it);
    const nj = Object.keys(a.v).length;
    const ready = a.flow && a.quality;
    const gate = `<div class="gate"><h3>Step 1 &mdash; grade before you see the boxes</h3>
        <p>Quality and flow type are recorded BEFORE the detections are revealed, so the
        quality grade cannot be influenced by whether the boxes look right.</p>
        <div class="row">
          <label class="q">What flow IS this?</label>
          <select data-flow="${id}">${flowOptions(a.flow)}</select>
          <label class="q">Image quality</label>
          <select data-qual="${id}">
            <option value="">&mdash;</option>
            <option ${a.quality==="good"?"selected":""}>good</option>
            <option ${a.quality==="fair"?"selected":""}>fair</option>
            <option ${a.quality==="poor"?"selected":""}>poor</option>
          </select>
          <button data-reveal="${id}" ${ready?"":"disabled"}>reveal detections</button>
        </div></div>`;
    const rows = it.top.map((d, i) => `
      <tr class="det ${a.v[i] ? a.v[i].toLowerCase() : ""}" data-id="${id}" data-i="${i}">
        <td>${i+1}</td><td>${d.flow}</td><td>${d.score.toFixed(3)}</td>
        <td>
          <label><input type="radio" name="${id}_${i}" value="TP"
            ${a.v[i]==="TP"?"checked":""}> TP</label>
          <label><input type="radio" name="${id}_${i}" value="FP"
            ${a.v[i]==="FP"?"checked":""}> FP</label>
          <label><input type="radio" name="${id}_${i}" value="UNSURE"
            ${a.v[i]==="UNSURE"?"checked":""}> can't tell</label>
        </td></tr>`).join("");
    const panel = hide ? gate : `
        <div class="row">
          <label class="q">Flow type</label>
          <select data-flow="${id}">${flowOptions(a.flow)}</select>
          <label class="q">Quality</label>
          <select data-qual="${id}">
            <option value="">&mdash;</option>
            <option ${a.quality==="good"?"selected":""}>good</option>
            <option ${a.quality==="fair"?"selected":""}>fair</option>
            <option ${a.quality==="poor"?"selected":""}>poor</option>
          </select>
        </div>
        <table><thead><tr><th>#</th><th>predicted flow</th><th>score</th>
          <th>on the correct envelope?</th></tr></thead><tbody>${rows}</tbody></table>
        <div class="row">
          <button data-all="TP" data-id="${id}">all TP</button>
          <button data-all="FP" data-id="${id}">all FP</button>
          <button data-all="UNSURE" data-id="${id}">all can't tell</button>
          <button data-clear="${id}">clear</button>
        </div>`;
    return `<section class="card ${nj===it.top.length&&nj>0?"done":""}" data-card="${id}">
      <div class="wrap">
        <img src="${it.file}" alt="">
        <svg viewBox="0 0 640 640" data-svg="${id}">${boxes(it, id, hide)}</svg>
      </div>
      <div>
        <div><span class="pill">top ${it.top.length} detections</span></div>
        ${panel}
      </div></section>`;
  }).join("") || "<p>Nothing matches this filter.</p>";
  stats();
}

function repaint(id) {
  const it = DATA.find(d => d.image === id);
  const svg = document.querySelector(`[data-svg="${id}"]`);
  if (svg) svg.innerHTML = boxes(it, id, gated(it));
  const a = rec(id), card = document.querySelector(`[data-card="${id}"]`);
  if (card) card.classList.toggle("done",
    Object.keys(a.v).length === it.top.length && it.top.length > 0);
  document.querySelectorAll(`tr.det[data-id="${id}"]`).forEach(tr => {
    const v = a.v[tr.dataset.i];
    tr.className = "det " + (v ? v.toLowerCase() : "");
    tr.querySelectorAll("input").forEach(x => { x.checked = (x.value === v); });
  });
  stats();
}

function stats() {
  let tp = 0, fp = 0, un = 0, done = 0;
  DATA.forEach(it => {
    const a = ann[it.image]; if (!a) return;
    const n = Object.keys(a.v || {}).length;
    if (n === it.top.length && n > 0) done++;
    Object.values(a.v || {}).forEach(v =>
      v === "TP" ? tp++ : v === "FP" ? fp++ : v === "UNSURE" ? un++ : 0);
  });
  document.getElementById("sdone").textContent = done;
  document.getElementById("stot").textContent = DATA.length;
  document.getElementById("stp").textContent = tp;
  document.getElementById("sfp").textContent = fp;
  document.getElementById("sun").textContent = un;
  document.getElementById("sprec").textContent = (tp + fp)
    ? (100 * tp / (tp + fp)).toFixed(1) + "%"
      + (un ? ` (bounds ${(100*tp/(tp+fp+un)).toFixed(0)}\\u2013${(100*(tp+un)/(tp+fp+un)).toFixed(0)}%)` : "")
    : "\\u2013";
}

const CYCLE = {undefined: "TP", TP: "FP", FP: "UNSURE", UNSURE: undefined};
document.addEventListener("click", e => {
  const rv = e.target.closest("[data-reveal]");
  if (rv) {
    const a = rec(rv.dataset.reveal);
    a.revealed = true;
    a.pre = {flow: a.flow, quality: a.quality};   // what was graded blind
    save(); render(); return;
  }
  const tr = e.target.closest("tr.det");
  if (tr && e.target.tagName !== "INPUT") {
    const a = rec(tr.dataset.id), i = tr.dataset.i;
    const nxt = CYCLE[a.v[i]];
    if (nxt === undefined) delete a.v[i]; else a.v[i] = nxt;
    save(); repaint(tr.dataset.id); return;
  }
  const all = e.target.closest("[data-all]");
  if (all) {
    const it = DATA.find(d => d.image === all.dataset.id), a = rec(all.dataset.id);
    it.top.forEach((_, i) => a.v[i] = all.dataset.all);
    save(); repaint(all.dataset.id); return;
  }
  const cl = e.target.closest("[data-clear]");
  if (cl) { rec(cl.dataset.clear).v = {}; save(); repaint(cl.dataset.clear); }
});
document.addEventListener("change", e => {
  if (e.target.type === "radio") {
    const tr = e.target.closest("tr.det");
    rec(tr.dataset.id).v[tr.dataset.i] = e.target.value;
    save(); repaint(tr.dataset.id);
  }
  if (e.target.dataset.flow) {
    rec(e.target.dataset.flow).flow = e.target.value; save();
    if (gated(DATA.find(d => d.image === e.target.dataset.flow))) render();
  }
  if (e.target.dataset.qual) {
    rec(e.target.dataset.qual).quality = e.target.value; save();
    if (gated(DATA.find(d => d.image === e.target.dataset.qual))) render();
  }
});
document.addEventListener("mouseover", e => {
  const tr = e.target.closest("tr.det"); if (!tr) return;
  const g = document.querySelector(`[data-svg="${tr.dataset.id}"] g[data-i="${tr.dataset.i}"]`);
  if (g) g.setAttribute("filter", "drop-shadow(0 0 6px #2f6fd0)");
});
document.addEventListener("mouseout", e => {
  const tr = e.target.closest("tr.det"); if (!tr) return;
  const g = document.querySelector(`[data-svg="${tr.dataset.id}"] g[data-i="${tr.dataset.i}"]`);
  if (g) g.removeAttribute("filter");
});

const dl = (name, text) => {
  const b = new Blob([text], {type: "text/plain"}), u = URL.createObjectURL(b);
  const a2 = document.createElement("a"); a2.href = u; a2.download = name; a2.click();
  URL.revokeObjectURL(u);
};
document.getElementById("exd").onclick = () => {
  let o = "image,det_idx,pred_flow,score,x0,y0,x1,y1,verdict,frame_flow,quality\\n";
  DATA.forEach(it => { const a = ann[it.image] || {v: {}};
    it.top.forEach((d, i) => { o += [it.image, i + 1, '"' + d.flow + '"',
      d.score, d.box[0], d.box[1], d.box[2], d.box[3], a.v?.[i] || "",
      '"' + (a.flow || "") + '"', a.quality || ""].join(",") + "\\n"; }); });
  dl("doppler_detection_review.csv", o);
};
document.getElementById("exf").onclick = () => {
  let o = "image,n_shown,n_judged,n_tp,n_fp,n_unsure,frame_flow,quality\\n";
  DATA.forEach(it => { const a = ann[it.image] || {v: {}};
    const vs = Object.values(a.v || {});
    o += [it.image, it.top.length, vs.length,
      vs.filter(x => x === "TP").length, vs.filter(x => x === "FP").length,
      vs.filter(x => x === "UNSURE").length,
      '"' + (a.flow || "") + '"', a.quality || ""].join(",") + "\\n"; });
  dl("doppler_frame_review.csv", o);
};
document.getElementById("exj").onclick = () =>
  dl("doppler_review.json", JSON.stringify(ann, null, 1));
document.getElementById("filter").onchange = render;
document.getElementById("theme").onclick = () => {
  const r = document.documentElement;
  r.dataset.theme = r.dataset.theme === "dark" ? "light" : "dark";
};
render();
</script></body></html>
"""


def main():
    names = [n.split("_", 1)[1] for n in ontology.doppler_classes()]
    man = pd.read_csv("manifest.csv")
    items = []
    for r in man[man.in_review == 1].itertuples():
        dets = []
        for line in open(os.path.join("echolens_result", r.image + ".txt")):
            c, cx, cy, w, h, s = (float(v) for v in line.split()[:6])
            dets.append(dict(flow=names[int(c)], score=round(s, 4),
                             box=[round(v * 640, 1) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]))
        dets.sort(key=lambda d: -d["score"])
        items.append(dict(image=r.image, file=f"frames_review/{r.image}.jpg", top=dets[:TOPK]))
    page = (HTML.replace("__DATA__", json.dumps(items)).replace("__FLOWS__", json.dumps(sorted(set(names))))
            .replace("__OOO__", json.dumps(NOT_IN_ONTOLOGY)))
    with open("doppler_review.html", "w") as f:
        f.write(page)
    print(f"wrote doppler_review.html: {len(items)} frames, {sum(len(i['top']) for i in items)} detections")


if __name__ == "__main__":
    main()
