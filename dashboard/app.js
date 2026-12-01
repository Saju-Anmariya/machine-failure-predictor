// Live dashboard: polls the API every second and renders machine cards + alerts.
// Plain JavaScript, no build step, no external libraries.

const POLL_MS = 1000;
const LEVEL_LABEL = { ok: "Healthy", warning: "Warning", critical: "Critical" };
const cards = new Map();          // machine_id -> { el, data }
let model = null;                 // /model/info
const tooltip = document.getElementById("tooltip");

const esc = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => (p < 0.01 ? "<1%" : `${Math.round(p * 100)}%`);
const fmt = (n, d = 0) => Number(n).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const time = (iso) => new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

async function getJSON(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

// ---------- machine cards ----------

function createCard(id) {
  const el = document.createElement("article");
  el.className = "card";
  el.innerHTML = `
    <div class="card-head">
      <div class="card-title">${esc(id)}<span class="card-type"></span></div>
      <span class="badge"><span class="status-icon"></span><span class="badge-text"></span></span>
    </div>
    <div class="prob-row"><span class="prob"></span><span class="prob-label">failure probability</span></div>
    <svg class="spark" aria-label="Failure probability over time"></svg>
    <dl class="readings"></dl>
    <ul class="findings"></ul>`;
  const entry = { el, data: null, hoverX: null };
  const svg = el.querySelector(".spark");
  svg.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    entry.hoverX = (e.clientX - r.left) / r.width;
    drawSpark(entry);
    positionTooltip(e.clientX, e.clientY);
  });
  svg.addEventListener("mouseleave", () => {
    entry.hoverX = null;
    tooltip.hidden = true;
    drawSpark(entry);
  });
  cards.set(id, entry);
  return entry;
}

function updateCard(entry, m) {
  entry.data = m;
  const { el } = entry;
  el.className = `card ${m.risk_level}`;
  el.querySelector(".card-type").textContent = `type ${m.machine_type}`;
  el.querySelector(".badge .status-icon").className = `status-icon ${m.risk_level}`;
  el.querySelector(".badge-text").textContent = LEVEL_LABEL[m.risk_level];
  el.querySelector(".prob").textContent = pct(m.failure_probability);

  const r = m.reading, d = m.derived;
  el.querySelector(".readings").innerHTML = [
    ["Air", `${fmt(r.air_temperature_k, 1)} K`],
    ["Process", `${fmt(r.process_temperature_k, 1)} K`],
    ["Temp gap", `${fmt(d.temp_diff_k, 1)} K`],
    ["Speed", `${fmt(r.rotational_speed_rpm)} rpm`],
    ["Torque", `${fmt(r.torque_nm, 1)} Nm`],
    ["Power", `${fmt(d.power_w / 1000, 1)} kW`],
    ["Tool wear", `${fmt(r.tool_wear_min)} min`],
    ["Strain", `${fmt(d.strain_min_nm / 1000, 1)}k`],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  el.querySelector(".findings").innerHTML = m.findings.length
    ? m.findings.map((f) => `<li><span class="status-icon ${f.severity}" aria-label="${f.severity}"></span>${esc(f.message)}</li>`).join("")
    : `<li class="none">All operating limits normal</li>`;

  drawSpark(entry);
}

function drawSpark(entry) {
  const m = entry.data;
  if (!m) return;
  const svg = entry.el.querySelector(".spark");
  const W = svg.clientWidth || 300, H = 64, padTop = 6, padBottom = 2;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const pts = m.history;
  const thr = model ? model.alert_threshold : 0.5;
  const maxP = Math.max(...pts.map((p) => p.p), 0);
  const yMax = Math.min(1, Math.max(thr * 1.6, maxP * 1.1, 0.05));
  const n = Math.max(pts.length - 1, 1);
  const x = (i) => (i / n) * W;
  const y = (p) => padTop + (1 - p / yMax) * (H - padTop - padBottom);

  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.p).toFixed(1)}`).join("");
  const area = pts.length ? `${line}L${x(pts.length - 1)},${H}L0,${H}Z` : "";
  let html = `
    <line class="base" x1="0" x2="${W}" y1="${H - 0.5}" y2="${H - 0.5}"/>
    <path class="area" d="${area}"/>
    <line class="thr" x1="0" x2="${W}" y1="${y(thr)}" y2="${y(thr)}"/>
    <path class="line" d="${line}"/>
    <text class="thr-label" x="${W - 2}" y="${y(thr) - 3}" text-anchor="end">alert ${pct(thr)}</text>`;

  if (entry.hoverX !== null && pts.length) {
    const i = Math.max(0, Math.min(pts.length - 1, Math.round(entry.hoverX * n)));
    html += `<line class="cross" x1="${x(i)}" x2="${x(i)}" y1="0" y2="${H}"/>
             <circle class="marker" cx="${x(i)}" cy="${y(pts[i].p)}" r="4"/>`;
    tooltip.innerHTML = `<strong>${esc(m.machine_id)}</strong> · ${time(pts[i].t)}<br>Failure probability ${pct(pts[i].p)}`;
    tooltip.hidden = false;
  }
  svg.innerHTML = html;
}

function positionTooltip(cx, cy) {
  const r = tooltip.getBoundingClientRect();
  let left = cx + 14, top = cy - r.height - 10;
  if (left + r.width > window.innerWidth - 8) left = cx - r.width - 14;
  if (top < 8) top = cy + 14;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}

// ---------- alerts ----------

function renderAlerts(alerts) {
  const hideAcked = document.getElementById("hide-acked").checked;
  const visible = alerts.filter((a) => !(hideAcked && a.acknowledged));
  document.getElementById("no-alerts").hidden = visible.length > 0;
  document.getElementById("alerts").innerHTML = visible.map((a) => `
    <li class="alert ${a.acknowledged ? "acked" : ""}">
      <span class="status-icon ${a.level}" aria-label="${a.level}"></span>
      <div>
        <div class="alert-title">${esc(a.machine_id)} · ${LEVEL_LABEL[a.level]}</div>
        <div class="alert-time">${time(a.timestamp)}</div>
      </div>
      ${a.acknowledged ? `<span class="alert-time">acknowledged</span>`
                       : `<button class="ack" data-id="${a.id}">Acknowledge</button>`}
      <div class="alert-msg">${esc(a.message)}</div>
    </li>`).join("");
}

document.getElementById("alerts").addEventListener("click", async (e) => {
  const btn = e.target.closest(".ack");
  if (!btn) return;
  btn.disabled = true;
  await fetch(`/alerts/${btn.dataset.id}/ack`, { method: "POST" });
  refresh();
});
document.getElementById("hide-acked").addEventListener("change", () => refresh());

// ---------- polling loop ----------

function setLive(ok, text) {
  const el = document.getElementById("live");
  el.className = `live ${ok ? "on" : "off"}`;
  document.getElementById("live-text").textContent = text;
}

async function refresh() {
  try {
    if (!model) {
      model = await getJSON("/model/info");
      const t = model.test_metrics;
      document.getElementById("model-line").textContent =
        `${model.model_name.replaceAll("_", " ")} · test PR-AUC ${t.pr_auc.toFixed(2)}, ` +
        `recall ${pct(t.tuned.recall)} at alert threshold ${pct(model.alert_threshold)}`;
    }
    const [machines, alerts, summary] = await Promise.all([
      getJSON("/machines"), getJSON("/alerts?limit=50"), getJSON("/summary"),
    ]);

    const grid = document.getElementById("machines");
    for (const m of machines) {
      const entry = cards.get(m.machine_id) || createCard(m.machine_id);
      if (!entry.el.isConnected) grid.appendChild(entry.el);
      updateCard(entry, m);
    }
    const ids = new Set(machines.map((m) => m.machine_id));
    for (const [id, entry] of cards) {
      if (!ids.has(id)) { entry.el.remove(); cards.delete(id); }
    }
    document.getElementById("empty").hidden = machines.length > 0;

    renderAlerts(alerts);
    for (const k of ["machines", "ok", "warning", "critical"]) {
      document.getElementById(`k-${k}`).textContent = summary[k];
    }
    document.getElementById("k-alerts").textContent = summary.open_alerts;
    document.getElementById("k-readings").textContent = fmt(summary.readings_received);

    const last = machines.map((m) => m.last_seen).sort().pop();
    setLive(true, last ? `live · last reading ${time(last)}` : "connected · waiting for data");
  } catch (err) {
    setLive(false, "API unreachable");
    console.error(err);
  }
}

refresh();
setInterval(refresh, POLL_MS);
