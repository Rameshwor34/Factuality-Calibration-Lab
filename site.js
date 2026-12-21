const ns = "http://www.w3.org/2000/svg";
const byId = id => document.getElementById(id);
const unit = v => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 1;
function shape(svg, tag, attrs, label) {
  const e = document.createElementNS(ns, tag);
  Object.entries(attrs).forEach(([k,v]) => e.setAttribute(k, String(v)));
  if (label !== undefined) e.textContent = label;
  svg.appendChild(e); return e;
}
const X = v => 40 + 280*v, Y = v => 235 - 210*v;
function axes(svg) {
  svg.replaceChildren();
  for (let i=0;i<=4;i++) { const v=i/4;
    shape(svg,"line",{x1:X(0),x2:X(1),y1:Y(v),y2:Y(v),stroke:"#dce4dd"});
    shape(svg,"text",{x:8,y:Y(v)+4,fill:"#566d69","font-size":11},v.toFixed(2));
    shape(svg,"text",{x:X(v),y:255,fill:"#566d69","font-size":11,"text-anchor":"middle"},v.toFixed(2));
  }
  shape(svg,"path",{d:`M ${X(0)} ${Y(1)} V ${Y(0)} H ${X(1)}`,fill:"none",stroke:"#768d80"});
}
function render(r) {
  if (r.schema_version !== 1 || !r.cohort || !r.reliability || !r.selective || !Array.isArray(r.reliability.bins) || !Array.isArray(r.selective.curve) || !unit(r.reliability.ece) || !unit(r.reliability.brier) || !unit(r.selective.aurc) || !Number.isInteger(r.reliability.n) || r.reliability.n < 1) throw Error("Unsupported or invalid report");
  const bins = r.reliability.bins.filter(b => b.count > 0);
  if (bins.some(b => !unit(b.confidence) || !unit(b.accuracy)) || r.selective.curve.some(p => !unit(p.coverage) || !unit(p.risk))) throw Error("Invalid plot values");
  const a=byId("reliability"), b=byId("risk"); axes(a); axes(b);
  shape(a,"line",{x1:X(0),y1:Y(0),x2:X(1),y2:Y(1),stroke:"#a6b9a9","stroke-dasharray":"5 5"});
  bins.forEach(p => { const dot=shape(a,"circle",{cx:X(p.confidence),cy:Y(p.accuracy),r:6,fill:"#126d56"}); shape(dot,"title",{},`n=${p.count}; confidence=${p.confidence.toFixed(3)}; accuracy=${p.accuracy.toFixed(3)}`); });
  let last=0, d=""; r.selective.curve.forEach((p,i) => { d += `${i ? "L" : "M"} ${X(last)} ${Y(p.risk)} H ${X(p.coverage)} `; last=p.coverage; });
  shape(b,"path",{d,fill:"none",stroke:"#126d56","stroke-width":3});
  const m=byId("metrics"); m.replaceChildren();
  [["Examples",r.reliability.n],["ECE",r.reliability.ece.toFixed(3)],["Brier",r.reliability.brier.toFixed(3)],["AURC",r.selective.aurc.toFixed(3)]].forEach(([label,value]) => {const card=document.createElement("div");card.className="metric";const n=document.createElement("strong");n.textContent=value;const t=document.createElement("small");t.textContent=label;card.append(n,t);m.append(card);});
  byId("status").textContent = [r.cohort.dataset,r.cohort.mode,r.cohort.split,r.cohort.confidence_method].join(" / ") + " · SHA-256 " + String(r.input_sha256).slice(0,12);
}
axes(byId("reliability")); axes(byId("risk"));
byId("file").addEventListener("change", async event => {
  const file=event.target.files[0]; if (!file) return;
  try { if (file.size > 10000000) throw Error("Report exceeds 10 MB"); render(JSON.parse(await file.text())); }
  catch (error) { byId("status").textContent="Could not read report: " + error.message; byId("metrics").replaceChildren(); axes(byId("reliability")); axes(byId("risk")); }
});
