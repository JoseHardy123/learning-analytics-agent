const NS = "http://www.w3.org/2000/svg";

const STATE_META = {
  focused:    { label: "专注",  color: "var(--st-focused)",  ink: "var(--on-color)" },
  normal:     { label: "正常",  color: "var(--st-normal)",   ink: "var(--on-color)" },
  distracted: { label: "分心",  color: "var(--st-distracted)", ink: "var(--on-warning)" },
  fatigued:   { label: "疲劳",  color: "var(--st-fatigued)", ink: "var(--on-color)" },
  absent:     { label: "离岗",  color: "var(--st-absent)",   ink: "var(--on-color)" },
  uncertain:  { label: "不确定", color: "var(--st-uncertain)", ink: "var(--text-primary)" },
};

const STUDENT = new URLSearchParams(window.location.search).get("student") || "";

function withStudent(url) {
  if (!STUDENT) return url;
  const joiner = url.includes("?") ? "&" : "?";
  return `${url}${joiner}student=${encodeURIComponent(STUDENT)}`;
}

const EXPRESSION_ZH = {
  neutral: "中性", happiness: "快乐", sadness: "悲伤", surprise: "惊讶",
  fear: "恐惧", disgust: "厌恶", anger: "愤怒", contempt: "轻蔑",
};

const state = {
  windows: [],
  states: [],
  events: [],
  summary: null,
  status: null,
  report: null,
};

function el(name, attrs = {}, parent = null) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

function fmtMinutes(value) {
  const minutes = Math.round(Number(value) || 0);
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  if (h && m) return `${h}<span class="unit">小时</span>${m}<span class="unit">分钟</span>`;
  if (h) return `${h}<span class="unit">小时</span>`;
  return `${m}<span class="unit">分钟</span>`;
}

function fmtClock(iso) {
  const d = new Date(iso);
  return isNaN(d) ? "--:--" : d.toTimeString().slice(0, 5);
}

function pct(v) {
  return `${Math.round((Number(v) || 0) * 100)}%`;
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

/* ------------------------------------------------------------------ theme */
function currentTheme() {
  const stamped = document.documentElement.dataset.theme;
  if (stamped) return stamped;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.getElementById("theme").textContent = theme === "dark" ? "浅色" : "深色";
  localStorage.setItem("la-theme", theme);
  renderAll();
}

/* ------------------------------------------------------------------ data */
async function load() {
  const date = document.getElementById("date").value || "today";
  try {
    const [timeline, summary, events, status, report] = await Promise.all([
      fetchJSON(withStudent(`/api/timeline?date=${date}`)),
      fetchJSON(withStudent(`/api/summary?date=${date}`)),
      fetchJSON(withStudent(`/api/events?date=${date}`)),
      fetchJSON(withStudent(`/api/status`)),
      fetchJSON(withStudent(`/api/report?date=${date}`)),
    ]);
    state.windows = timeline.windows || [];
    state.states = timeline.states || [];
    state.summary = summary.ok ? summary.data : null;
    state.events = events.events || [];
    state.status = status;
    state.report = report.exists ? report : null;
    renderAll();
  } catch (error) {
    document.getElementById("stateMeta").textContent = `加载失败：${error.message}`;
  }
}

/* ---------------------------------------------------------------- render */
function renderAll() {
  renderStatus();
  renderTiles();
  renderBand();
  renderLines();
  renderEvents();
  renderReport();
}

function renderStatus() {
  const pill = document.getElementById("statePill");
  const meta = document.getElementById("stateMeta");
  const latest = state.status && state.status.state;
  if (!latest) {
    pill.textContent = "暂无状态";
    pill.style.background = "var(--st-uncertain)";
    return;
  }
  const metaInfo = STATE_META[latest.learning_state] || STATE_META.uncertain;
  pill.style.background = metaInfo.color;
  pill.style.color = metaInfo.ink;
  pill.innerHTML = `${metaInfo.label}<span class="conf">置信度 ${Math.round(latest.confidence * 100)}%</span>`;
  meta.textContent = `${fmtClock(latest.timestamp)} · ${latest.suggestion || "无建议"}`;
}

function renderTiles() {
  const data = state.summary || {};
  document.getElementById("tileStudy").innerHTML = fmtMinutes(data.effective_study_minutes || 0);
  document.getElementById("tilePresence").innerHTML = fmtMinutes(data.presence_minutes || 0);
  document.getElementById("tileAbsence").innerHTML = fmtMinutes(data.absence_minutes || 0);
  document.getElementById("tileLongest").innerHTML = fmtMinutes(data.max_continuous_study_minutes || 0);
}

function renderBand() {
  const svg = document.getElementById("band");
  svg.innerHTML = "";
  const width = svg.clientWidth || svg.parentElement.clientWidth;
  const height = 54;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const legend = document.getElementById("bandLegend");
  legend.innerHTML = Object.entries(STATE_META)
    .map(([key, meta]) => `<span><i class="swatch" style="background:${meta.color}"></i>${meta.label}</span>`)
    .join("");

  const segments = state.states
    .map((row) => ({
      start: new Date(row.window_start || row.timestamp),
      end: new Date(row.window_end || row.timestamp),
      state: row.learning_state,
      confidence: row.confidence,
    }))
    .filter((seg) => !isNaN(seg.start) && !isNaN(seg.end));

  if (!segments.length) {
    el("text", { x: 0, y: 28, fill: "var(--text-secondary)", "font-size": 12 }, svg)
      .textContent = "当天还没有状态分析记录";
    return;
  }

  const t0 = Math.min(...segments.map((s) => s.start.getTime()));
  const t1 = Math.max(...segments.map((s) => s.end.getTime()));
  const span = Math.max(1, t1 - t0);
  const x = (time) => ((time - t0) / span) * width;

  // hour gridlines
  const startHour = new Date(t0);
  startHour.setMinutes(0, 0, 0);
  const ticks = [];
  for (let t = startHour.getTime(); t <= t1; t += 3600 * 1000) {
    if (t >= t0) ticks.push(t);
  }
  ticks.forEach((t) => {
    el("line", { x1: x(t), x2: x(t), y1: 38, y2: 42, stroke: "var(--axis)", "stroke-width": 1 }, svg);
    el("text", {
      x: x(t), y: 52, fill: "var(--text-secondary)", "font-size": 10,
      "text-anchor": "middle",
    }, svg).textContent = new Date(t).getHours().toString().padStart(2, "0");
  });

  let lastEndX = -Infinity;
  segments.forEach((seg) => {
    const meta = STATE_META[seg.state] || STATE_META.uncertain;
    const left = x(seg.start.getTime());
    const right = Math.max(left + 1.5, x(seg.end.getTime()));
    const widthSeg = Math.max(1, right - left - 2);
    const rect = el("rect", {
      x: left, y: 8, width: widthSeg, height: 28, rx: 4,
      fill: meta.color, opacity: 1,
    }, svg);
    rect.style.cursor = "default";
    rect.addEventListener("mousemove", (event) => {
      showTooltip(
        event,
        `<b>${meta.label}</b> · 置信度 ${Math.round((seg.confidence || 0) * 100)}%<br>` +
        `${seg.start.toTimeString().slice(0, 5)} – ${seg.end.toTimeString().slice(0, 5)}`
      );
    });
    rect.addEventListener("mouseleave", hideTooltip);
    if (right - left > 46 && meta.label.length <= 2) {
      el("text", {
        x: left + 6, y: 26, fill: meta.ink, "font-size": 11, "pointer-events": "none",
      }, svg).textContent = meta.label;
    }
    lastEndX = right;
  });
}

function renderLines() {
  const svg = document.getElementById("lines");
  svg.innerHTML = "";
  const width = svg.clientWidth || svg.parentElement.clientWidth;
  const height = 230;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const legend = document.getElementById("lineLegend");
  legend.innerHTML =
    `<span><i class="swatch line" style="background:var(--series-1)"></i>闭眼比例</span>` +
    `<span><i class="swatch line" style="background:var(--series-2)"></i>低头比例</span>`;

  const points = state.windows
    .map((row) => ({
      t: new Date(row.window_end).getTime(),
      eye: Number(row.eye_closed_ratio) || 0,
      down: Number(row.head_down_ratio) || 0,
      presence: Number(row.presence_ratio) || 0,
    }))
    .filter((p) => !isNaN(p.t));

  if (points.length < 2) {
    el("text", { x: 0, y: 32, fill: "var(--text-secondary)", "font-size": 12 }, svg)
      .textContent = "数据不足两个窗口，无法绘制趋势";
    return;
  }

  const pad = { left: 42, right: 64, top: 14, bottom: 26 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const t0 = points[0].t;
  const t1 = points[points.length - 1].t;
  const span = Math.max(1, t1 - t0);
  const x = (t) => pad.left + ((t - t0) / span) * plotW;
  const y = (v) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    el("line", { x1: pad.left, x2: pad.left + plotW, y1: y(v), y2: y(v), stroke: "var(--grid)", "stroke-width": 1 }, svg);
    el("text", {
      x: pad.left - 8, y: y(v) + 4, "text-anchor": "end",
      fill: "var(--text-secondary)", "font-size": 10, "font-variant-numeric": "tabular-nums",
    }, svg).textContent = `${v * 100}%`;
  });

  const step = Math.max(1, Math.ceil(points.length / 400));
  const sampled = points.filter((_, index) => index % step === 0);
  if (sampled[sampled.length - 1] !== points[points.length - 1]) sampled.push(points[points.length - 1]);

  const pathFor = (key) =>
    sampled.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ");

  el("path", {
    d: pathFor("eye"), fill: "none", stroke: "var(--series-1)",
    "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
  }, svg);
  el("path", {
    d: pathFor("down"), fill: "none", stroke: "var(--series-2)",
    "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
  }, svg);

  // direct labels at the right end (relief for the light-mode contrast warning)
  const last = points[points.length - 1];
  el("text", {
    x: x(last.t) + 8, y: y(last.eye) + 4, fill: "var(--text-primary)", "font-size": 11,
  }, svg).textContent = `闭眼 ${pct(last.eye)}`;
  el("text", {
    x: x(last.t) + 8, y: y(last.down) + 4, fill: "var(--text-primary)", "font-size": 11,
  }, svg).textContent = `低头 ${pct(last.down)}`;

  // time axis
  const tickCount = Math.min(6, Math.max(2, Math.floor(plotW / 110)));
  for (let i = 0; i <= tickCount; i += 1) {
    const t = t0 + (span * i) / tickCount;
    el("text", {
      x: x(t), y: height - 8, "text-anchor": "middle",
      fill: "var(--text-secondary)", "font-size": 10,
    }, svg).textContent = new Date(t).toTimeString().slice(0, 5);
  }

  // crosshair layer
  const crosshair = el("line", {
    x1: 0, x2: 0, y1: pad.top, y2: pad.top + plotH,
    stroke: "var(--axis)", "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0,
  }, svg);
  const dotEye = el("circle", { r: 4, fill: "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2, opacity: 0 }, svg);
  const dotDown = el("circle", { r: 4, fill: "var(--series-2)", stroke: "var(--surface)", "stroke-width": 2, opacity: 0 }, svg);

  const overlay = el("rect", {
    x: pad.left, y: pad.top, width: plotW, height: plotH, fill: "transparent",
  }, svg);

  overlay.addEventListener("mousemove", (event) => {
    const box = svg.getBoundingClientRect();
    const px = event.clientX - box.left;
    const t = t0 + ((px - pad.left) / plotW) * span;
    let nearest = points[0];
    for (const p of points) {
      if (Math.abs(p.t - t) < Math.abs(nearest.t - t)) nearest = p;
    }
    const cx = x(nearest.t);
    crosshair.setAttribute("x1", cx);
    crosshair.setAttribute("x2", cx);
    crosshair.setAttribute("opacity", 1);
    dotEye.setAttribute("cx", cx); dotEye.setAttribute("cy", y(nearest.eye)); dotEye.setAttribute("opacity", 1);
    dotDown.setAttribute("cx", cx); dotDown.setAttribute("cy", y(nearest.down)); dotDown.setAttribute("opacity", 1);
    showTooltip(
      event,
      `<b>${new Date(nearest.t).toTimeString().slice(0, 5)}</b><br>` +
      `闭眼 ${pct(nearest.eye)} · 低头 ${pct(nearest.down)}<br>` +
      `在岗 ${pct(nearest.presence)}`
    );
  });
  overlay.addEventListener("mouseleave", () => {
    crosshair.setAttribute("opacity", 0);
    dotEye.setAttribute("opacity", 0);
    dotDown.setAttribute("opacity", 0);
    hideTooltip();
  });
}

function showTooltip(event, html) {
  const tooltip = document.getElementById("tooltip");
  tooltip.innerHTML = html;
  tooltip.style.opacity = 1;
  const wrap = tooltip.parentElement.getBoundingClientRect();
  const x = event.clientX - wrap.left + 14;
  const y = event.clientY - wrap.top - 10;
  tooltip.style.left = `${Math.min(x, wrap.width - 180)}px`;
  tooltip.style.top = `${Math.max(0, y)}px`;
}

function hideTooltip() {
  document.getElementById("tooltip").style.opacity = 0;
}

function renderEvents() {
  const list = document.getElementById("events");
  if (!state.events.length) {
    list.innerHTML = '<li class="empty">暂无典型事件</li>';
    return;
  }
  const tagColor = {
    fatigue: "var(--st-fatigued)",
    distraction: "var(--st-distracted)",
    absence: "var(--st-absent)",
    focus: "var(--st-focused)",
    long_session: "var(--st-normal)",
  };
  list.innerHTML = state.events
    .map((event) => {
      const color = tagColor[event.event_type] || "var(--st-normal)";
      const ink = event.event_type === "distraction" ? "var(--on-warning)" : "var(--on-color)";
      return `<li>
        <time>${fmtClock(event.start_time)}–${fmtClock(event.end_time)}</time>
        <div><span class="tag" style="background:${color};color:${ink}">${event.event_type}</span>
        <div>${escapeHTML(event.summary)}</div></div>
      </li>`;
    })
    .join("");
}

function renderReport() {
  const node = document.getElementById("report");
  if (!state.report || !state.report.report_md) {
    node.innerHTML = '<div class="empty">尚未生成。点击下方按钮，由 Qwen3 结合统计数据生成日报。</div>';
    return;
  }
  node.innerHTML = markdownToHTML(state.report.report_md);
}

function markdownToHTML(text) {
  const lines = escapeHTML(text).split("\n");
  const out = [];
  let inList = false;
  const closeList = () => { if (inList) { out.push("</ul>"); inList = false; } };
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) { closeList(); continue; }
    if (line.startsWith("### ")) { closeList(); out.push(`<h2>${line.slice(4)}</h2>`); continue; }
    if (line.startsWith("## ")) { closeList(); out.push(`<h2>${line.slice(3)}</h2>`); continue; }
    if (line.startsWith("# ")) { closeList(); out.push(`<h1>${line.slice(2)}</h1>`); continue; }
    if (line.startsWith("- ")) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${line.slice(2).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${line.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")}</p>`);
  }
  closeList();
  return out.join("");
}

function escapeHTML(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/* --------------------------------------------------------------- actions */
async function generateReport() {
  const button = document.getElementById("genReport");
  const date = document.getElementById("date").value || "today";
  button.disabled = true;
  button.innerHTML = '<span class="spinner"></span> 生成中…';
  try {
    const result = await fetchJSON(withStudent(`/api/report?date=${date}`), { method: "POST", body: "" });
    state.report = result;
    renderReport();
  } catch (error) {
    document.getElementById("report").innerHTML = `<div class="empty">生成失败：${escapeHTML(error.message)}</div>`;
  } finally {
    button.disabled = false;
    button.textContent = "生成 / 重新生成";
  }
}

async function ask(question) {
  const answer = document.getElementById("answer");
  answer.innerHTML = '<span class="spinner"></span> 思考中…';
  try {
    const result = await fetchJSON(withStudent("/api/ask"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    answer.textContent = result.answer;
  } catch (error) {
    answer.textContent = `请求失败：${error.message}`;
  }
}

/* ------------------------------------------------------------------ init */
function top3Expression(distribution) {
  if (!distribution) return "—";
  const items = Object.entries(distribution)
    .filter(([, value]) => value > 0.005)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([label, value]) => `${EXPRESSION_ZH[label] || label} ${Math.round(value * 100)}%`);
  return items.length ? items.join(" · ") : "—";
}

function toggleTable() {
  const wrap = document.getElementById("tableWrap");
  if (!wrap.hidden) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const rows = state.windows.map((row) => `
    <tr>
      <td>${fmtClock(row.window_start)}</td>
      <td>${pct(row.presence_ratio)}</td>
      <td>${pct(row.eye_closed_ratio)}</td>
      <td>${pct(row.head_down_ratio)}</td>
      <td>${Math.round(row.avg_head_pitch)}°</td>
      <td>${escapeHTML(top3Expression(row.expression_distribution) || row.top1_expression || "—")}</td>
      <td>${escapeHTML(row.quality)}</td>
    </tr>`).join("");
  wrap.innerHTML = `<table>
    <thead><tr><th>时间</th><th>在岗</th><th>闭眼</th><th>低头</th><th>俯仰</th><th>表情分布</th><th>证据质量</th></tr></thead>
    <tbody>${rows || '<tr><td colspan="7">无数据</td></tr>'}</tbody>
  </table>`;
}

function init() {
  const today = new Date();
  const dateInput = document.getElementById("date");
  const pad = (n) => String(n).padStart(2, "0");
  dateInput.value = `${today.getFullYear()}-${pad(today.getMonth() + 1)}-${pad(today.getDate())}`;
  dateInput.max = dateInput.value;

  const saved = localStorage.getItem("la-theme");
  applyTheme(saved || currentTheme());

  dateInput.addEventListener("change", load);
  document.getElementById("refresh").addEventListener("click", load);
  document.getElementById("theme").addEventListener("click", () => {
    applyTheme(currentTheme() === "dark" ? "light" : "dark");
  });
  document.getElementById("genReport").addEventListener("click", generateReport);
  document.getElementById("toggleTable").addEventListener("click", toggleTable);
  document.getElementById("askForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = document.getElementById("askInput");
    const question = input.value.trim();
    if (question) ask(question);
  });

  let timer = null;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => { renderBand(); renderLines(); }, 150);
  });

  load();
  setInterval(() => { if (document.visibilityState === "visible") load(); }, 15000);
}

document.addEventListener("DOMContentLoaded", init);
