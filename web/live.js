/* Live recognition UI: webcam over WebSocket + uploaded-video jobs. */

const STUDENT = new URLSearchParams(window.location.search).get("student") || "";

const EXPRESSION_LABELS = [
  "neutral", "happiness", "sadness", "surprise",
  "fear", "disgust", "anger", "contempt",
];

const EXPRESSION_ZH = {
  neutral: "中性", happiness: "快乐", sadness: "悲伤", surprise: "惊讶",
  fear: "恐惧", disgust: "厌恶", anger: "愤怒", contempt: "轻蔑",
};


const STATE_ZH = {
  focused: "专注", normal: "正常", distracted: "分心",
  fatigued: "疲劳", absent: "离岗", uncertain: "不确定",
};

const STATE_COLOR = {
  focused: "var(--st-focused)", normal: "var(--st-normal)",
  distracted: "var(--st-distracted)", fatigued: "var(--st-fatigued)",
  absent: "var(--st-absent)", uncertain: "var(--st-uncertain)",
};

const STATUS_COLOR = {
  passed: "var(--st-focused)", deterministic: "var(--series-1)",
  fallback: "var(--st-fatigued)", error: "var(--st-absent)",
  retry: "var(--st-distracted)",
};

const app = {
  ws: null,
  stream: null,
  capture: null,
  captureCtx: null,
  canvas: null,
  ctx: null,
  timer: null,
  ticker: null,
  tickerTimer: null,
  keepAlive: false,
  wakeLock: null,
  inFlight: false,
  windows: [],
  analyses: [],
  file: null,
  colors: {},
};

const $ = (id) => document.getElementById(id);

/* ------------------------------------------------------------------ theme */
function readColors() {
  const style = getComputedStyle(document.documentElement);
  app.colors = {
    box: style.getPropertyValue("--series-1").trim() || "#257de0",
  };
}

function currentTheme() {
  return document.documentElement.dataset.theme
    || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme").textContent = theme === "dark" ? "浅色" : "深色";
  localStorage.setItem("la-theme", theme);
  readColors();
  if (app.windows.length) renderWindows();
}

/* ------------------------------------------------------------------ tabs */
function setupTabs() {
  document.querySelectorAll(".tabs button").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((b) => b.classList.remove("active"));
      button.classList.add("active");
      showTab(button.dataset.tab);
    });
  });
}

function showTab(tab) {
  const camera = $("tab-camera");
  const upload = $("tab-upload");
  upload.hidden = tab !== "upload";

  if (tab === "camera") {
    camera.hidden = false;
    camera.classList.remove("offscreen");
    return;
  }
  if (app.keepAlive && app.stream) {
    // Keep the section (and the <video>) in the render tree, just off-screen:
    // display:none can freeze frame delivery and make drawImage return nothing.
    camera.hidden = false;
    camera.classList.add("offscreen");
    return;
  }
  camera.classList.remove("offscreen");
  camera.hidden = true;
  stopCamera();
}

/* ---------------------------------------------------------------- camera */
async function startCamera() {
  if (app.stream) return;
  const hint = $("stageHint");
  try {
    app.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 360 }, facingMode: "user" },
      audio: false,
    });
  } catch (error) {
    hint.textContent = `无法访问摄像头：${error.name}。请在「系统设置 → 隐私与安全性 → 相机」中允许终端/浏览器访问。`;
    return;
  }

  const video = $("video");
  video.srcObject = app.stream;
  await video.play().catch(() => {});

  const settings = app.stream.getVideoTracks()[0].getSettings();
  const width = settings.width || 640;
  const height = settings.height || 360;
  app.canvas = $("overlay");
  app.canvas.width = width;
  app.canvas.height = height;
  app.ctx = app.canvas.getContext("2d");
  app.capture = document.createElement("canvas");
  app.capture.width = width;
  app.capture.height = height;
  app.captureCtx = app.capture.getContext("2d");
  readColors();

  app.keepAlive = Boolean($("keepAlive") && $("keepAlive").checked);
  hint.style.display = "none";
  $("startCam").disabled = true;
  $("stopCam").disabled = false;
  requestWakeLock();
  updateRecordingIndicators();
  connectSocket();
}

function stopCamera() {
  stopCapture();
  if (app.ws) {
    try { app.ws.close(); } catch (error) { /* ignore */ }
    app.ws = null;
  }
  if (app.stream) {
    app.stream.getTracks().forEach((track) => track.stop());
    app.stream = null;
  }
  $("video").srcObject = null;
  $("startCam").disabled = false;
  $("stopCam").disabled = true;
  $("connState").textContent = "未连接";
  $("stageHint").style.display = "flex";
  $("stageHint").textContent = "点击「开启摄像头」，浏览器会请求相机权限";
  if (app.ctx) app.ctx.clearRect(0, 0, app.canvas.width, app.canvas.height);
  releaseWakeLock();
  updateRecordingIndicators();

  const camera = $("tab-camera");
  const onCameraTab = document
    .querySelector('.tabs button[data-tab="camera"]')
    .classList.contains("active");
  camera.classList.remove("offscreen");
  camera.hidden = !onCameraTab;
}

function connectSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${protocol}://${location.host}/ws/live`);
  ws.binaryType = "arraybuffer";
  app.ws = ws;

  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: "start",
      window_seconds: Number($("windowLen").value),
      ...(STUDENT ? { student: STUDENT } : {}),
    }));
    $("connState").textContent = "已连接";
    startCapture();
  };
  ws.onmessage = (event) => {
    try { handleMessage(JSON.parse(event.data)); } catch (error) { console.error(error); }
  };
  ws.onclose = () => {
    if (app.ws !== ws) return;
    stopCamera();
    $("connState").textContent = "已断开";
    $("stageHint").textContent = ws.lastError || "连接中断，摄像头已停止。请检查服务和登录状态。";
  };
  ws.onerror = () => {
    $("connState").textContent = "连接错误";
  };
}

function captureTick() {
  const ws = app.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN || app.inFlight) return;
  const video = $("video");
  if (!video || !video.videoWidth) return;
  app.inFlight = true;
  app.captureCtx.drawImage(video, 0, 0, app.capture.width, app.capture.height);
  app.capture.toBlob(async (blob) => {
    try {
      if (blob && ws.readyState === WebSocket.OPEN) {
        ws.send(await blob.arrayBuffer());
      }
    } finally {
      app.inFlight = false;
    }
  }, "image/jpeg", 0.72);
}

function startCapture() {
  stopCapture();
  app.inFlight = false;
  const interval = Number($("captureInterval").value) || 1000;

  // A worker timer is throttled less aggressively than a hidden tab's
  // setInterval, which matters for background recording.
  try {
    const script =
      "let timer = null; onmessage = (event) => {" +
      "  if (typeof event.data === 'number') {" +
      "    clearInterval(timer); timer = setInterval(() => postMessage('tick'), event.data);" +
      "  } else if (event.data === 'stop') { clearInterval(timer); timer = null; }" +
      "};";
    const worker = new Worker(URL.createObjectURL(new Blob([script], { type: "text/javascript" })));
    worker.onmessage = () => captureTick();
    worker.postMessage(interval);
    app.ticker = worker;
  } catch (error) {
    app.tickerTimer = setInterval(captureTick, interval);
  }
  updateRecordingIndicators();
}

function stopCapture() {
  if (app.ticker) {
    try {
      app.ticker.postMessage("stop");
      app.ticker.terminate();
    } catch (error) { /* already gone */ }
    app.ticker = null;
  }
  if (app.tickerTimer) {
    clearInterval(app.tickerTimer);
    app.tickerTimer = null;
  }
  app.inFlight = false;
  updateRecordingIndicators();
}

/* -------------------------------------------------- background recording */
function updateRecordingIndicators() {
  const recording = Boolean(app.stream);
  const badge = $("recBadge");
  if (badge) {
    badge.hidden = !(recording && app.keepAlive);
  }
  document.title = recording
    ? `${document.hidden ? "🔴 后台录制中 · " : "● 录制中 · "}实时识别`
    : "实时识别 · 学习状态分析 Agent";
}

async function requestWakeLock() {
  if (!("wakeLock" in navigator) || document.hidden) return;
  try {
    app.wakeLock = await navigator.wakeLock.request("screen");
  } catch (error) {
    app.wakeLock = null;
  }
}

function releaseWakeLock() {
  if (app.wakeLock) {
    try { app.wakeLock.release(); } catch (error) { /* ignore */ }
    app.wakeLock = null;
  }
}

/* -------------------------------------------------------------- messages */
function handleMessage(message) {
  if (message.type === "error") {
    if (app.ws) app.ws.lastError = message.message;
    return;
  }
  if (message.type === "ready") {
    $("connState").textContent = `已连接 · ${message.window_seconds}s 窗口`;
    return;
  }
  if (message.type === "reset") {
    app.windows = [];
    app.analyses = [];
    renderWindows();
    renderAnalyses();
    return;
  }
  if (message.type === "analysis_pending") {
    mergeAnalysis({ window: message.window, status: "pending", pending: true }, true);
    return;
  }
  if (message.type === "analysis") {
    mergeAnalysis(message, true);
    return;
  }
  if (message.type !== "frame") return;

  drawOverlay(message);
  updateMetrics(message);
  if (message.completed) {
    app.windows.push(message.completed);
    renderWindows();
  }
}

/* ---------------------------------------------------------------- canvas */
function drawOverlay(message) {
  const ctx = app.ctx;
  if (!ctx) return;
  const W = app.canvas.width;
  const H = app.canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!message.present || !message.face) {
    drawLabel("未检测到人脸", 14, 24, "rgba(220,60,61,0.9)", "#fff");
    return;
  }

  const [x1, y1, x2, y2] = message.face.bbox;
  // Video is mirrored via CSS, canvas is not → mirror x here.
  const left = W - x2;
  ctx.strokeStyle = app.colors.box;
  ctx.lineWidth = 2;
  ctx.strokeRect(left, y1, x2 - x1, y2 - y1);

  const eye = message.eye || {};
  const pose = message.head_pose || {};
  const expression = message.expression || {};
  const lines = [
    `EAR ${eye.ear !== undefined ? eye.ear.toFixed(2) : "—"}${eye.closed ? " · 闭眼" : ""}`,
    `pitch ${pose.pitch ?? "—"}°  yaw ${pose.yaw ?? "—"}°`,
  ];
  if (expression.top1) {
    lines.push(`${EXPRESSION_ZH[expression.top1] || expression.top1} ${(expression.top1_confidence * 100).toFixed(0)}%`);
  }
  lines.forEach((text, index) => {
    drawLabel(text, left, y1 - 10 - index * 18, "rgba(11,11,11,0.62)", "#fff");
  });
}

function drawLabel(text, x, y, background, color) {
  const ctx = app.ctx;
  if (!ctx) return;
  ctx.font = "12px system-ui, -apple-system, sans-serif";
  const width = ctx.measureText(text).width + 10;
  ctx.fillStyle = background;
  ctx.fillRect(x, y - 13, width, 18);
  ctx.fillStyle = color;
  ctx.fillText(text, x + 5, y);
}

/* --------------------------------------------------------------- metrics */
function updateMetrics(message) {
  const stats = message.window_stats || {};
  const presence = message.present;
  const badge = $("mPresence");
  badge.textContent = presence ? "在岗" : "离岗";
  badge.style.background = presence ? "var(--st-focused)" : "var(--st-absent)";

  $("mScore").textContent = message.face ? message.face.score.toFixed(2) : "—";
  $("mEar").textContent = message.eye ? message.eye.ear.toFixed(3) : "—";
  $("mPose").textContent = message.head_pose
    ? `pitch ${message.head_pose.pitch}° · yaw ${message.head_pose.yaw}° · roll ${message.head_pose.roll}°`
    : "—";
  $("mExpr").textContent = message.expression
    ? `${EXPRESSION_ZH[message.expression.top1] || message.expression.top1} ${(message.expression.top1_confidence * 100).toFixed(0)}%`
    : "—";
  $("mWindowPresence").textContent = stats.presence_ratio !== undefined
    ? `${(stats.presence_ratio * 100).toFixed(0)}%`
    : "—";
  $("mStudy").textContent = stats.study_minutes !== undefined ? `${stats.study_minutes} 分钟` : "—";
  $("mLatency").textContent = message.latency_ms !== undefined ? `${message.latency_ms} ms` : "—";
  $("winProgress").style.width = `${(message.window_progress || 0) * 100}%`;

  renderExpressionBars(message.expression ? message.expression.distribution : null);
}

function renderExpressionBars(distribution) {
  const node = $("exprBars");
  if (!distribution) {
    node.innerHTML = "";
    return;
  }
  if (!node.children.length) {
    node.innerHTML = EXPRESSION_LABELS.map(
      (label) => `<div class="expr-row" data-label="${label}">
        <span>${EXPRESSION_ZH[label]}</span>
        <div class="expr-track"><div></div></div>
        <span class="expr-val">0%</span>
      </div>`
    ).join("");
  }
  EXPRESSION_LABELS.forEach((label) => {
    const row = node.querySelector(`[data-label="${label}"]`);
    if (!row) return;
    const value = distribution[label] || 0;
    row.querySelector(".expr-track > div").style.width = `${Math.min(100, value * 100)}%`;
    row.querySelector(".expr-val").textContent = `${(value * 100).toFixed(0)}%`;
  });
}

/* ---------------------------------------------------------------- tables */
function expressionDistribution(window) {
  return window.expression_distribution || (window.evidence || {}).expression_distribution || null;
}

function top3Text(distribution) {
  if (!distribution) return "—";
  const items = Object.entries(distribution)
    .filter(([, value]) => value > 0.005)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([label, value]) => `${EXPRESSION_ZH[label] || label} ${Math.round(value * 100)}%`);
  return items.length ? items.join(" · ") : "—";
}

function distributionBars(distribution) {
  return EXPRESSION_LABELS.map((label) => {
    const value = (distribution || {})[label] || 0;
    return `<div class="expr-row">
      <span>${EXPRESSION_ZH[label]}</span>
      <div class="expr-track"><div style="width:${Math.min(100, value * 100)}%"></div></div>
      <span class="expr-val">${Math.round(value * 100)}%</span>
    </div>`;
  }).join("");
}

function windowRow(window) {
  const distribution = expressionDistribution(window);
  return `<tr class="window-row">
    <td>${window.window ? window.window.start : window.window_start || ""}</td>
    <td>${percent(window.presence_ratio)}</td>
    <td>${percent(window.eye_closed_ratio)}</td>
    <td>${percent(window.head_down_ratio)}</td>
    <td>${window.avg_head_pitch !== undefined ? `${window.avg_head_pitch}°` : "—"}</td>
    <td class="dist-cell">${top3Text(distribution)}</td>
    <td>${window.quality || window.evidence_quality || "—"}</td>
  </tr>
  <tr class="detail-row" hidden><td colspan="7">
    <div class="dist-bars">${distributionBars(distribution)}</div>
  </td></tr>`;
}

function percent(value) {
  return value === undefined || value === null ? "—" : `${Math.round(value * 100)}%`;
}

function aggregateDistribution(windows) {
  const totals = {};
  let frames = 0;
  windows.forEach((window) => {
    const distribution = expressionDistribution(window);
    if (!distribution) return;
    const samples = Number(window.expression_frames || (window.evidence || {}).expression_frames || 1) || 1;
    frames += samples;
    EXPRESSION_LABELS.forEach((label) => {
      totals[label] = (totals[label] || 0) + (distribution[label] || 0) * samples;
    });
  });
  if (!frames) return null;
  const averaged = {};
  EXPRESSION_LABELS.forEach((label) => {
    averaged[label] = (totals[label] || 0) / frames;
  });
  return { distribution: averaged, frames, windows: windows.length };
}

function renderEmotionSummary(panelId, barsId, metaId, windows) {
  const panel = $(panelId);
  const bars = $(barsId);
  const meta = $(metaId);
  if (!panel || !bars) return;

  const summary = aggregateDistribution(windows || []);
  if (!summary) {
    panel.hidden = true;
    bars.innerHTML = "";
    return;
  }
  panel.hidden = false;
  bars.innerHTML = EXPRESSION_LABELS.map((label) => {
    const value = summary.distribution[label] || 0;
    return `<div class="expr-row">
      <span>${EXPRESSION_ZH[label]}</span>
      <div class="expr-track"><div style="width:${Math.min(100, value * 100)}%"></div></div>
      <span class="expr-val">${(value * 100).toFixed(1)}%</span>
    </div>`;
  }).join("");
  meta.textContent =
    `${summary.windows} 个窗口、${summary.frames} 个表情采样帧的平均概率；`
    + "由 HSEmotion 视觉模型逐帧输出，LLM 只做解释、不参与数值计算。";
}

function renderWindows() {
  const body = $("liveWindows").querySelector("tbody");
  body.innerHTML = app.windows.slice().reverse().map(windowRow).join("");
  $("liveWindowsEmpty").style.display = app.windows.length ? "none" : "block";
  renderEmotionSummary("liveEmotionPanel", "liveEmotionBars", "liveEmotionMeta", app.windows);
}

function analysisCard(item) {
  if (item.pending) {
    return `<div class="analysis">
      <h3>
        <span>窗口 ${item.window || "—"}</span>
        <span class="badge" style="background:var(--st-distracted)">分析中…</span>
      </h3>
      <div class="sugg"><span class="spinner"></span> Qwen3 正在分析该窗口，首次需加载模型，约 20–40 秒</div>
    </div>`;
  }
  const analysis = item.analysis || {};
  const state = analysis.learning_state || "uncertain";
  const status = item.status || "error";
  const color = STATUS_COLOR[status] || "var(--st-normal)";
  const evidence = (analysis.evidence || []).map((line) => `<li>${escapeHTML(line)}</li>`).join("");
  return `<div class="analysis">
    <h3>
      <span>窗口 ${item.window || "—"}${item.window_end ? "–" + item.window_end : ""}</span>
      <span class="badge" style="background:${color}">${status}</span>
      <span class="badge" style="background:${STATE_COLOR[state] || "var(--st-normal)"}">
        ${STATE_ZH[state] || state} ${analysis.learning_state_confidence !== undefined ? Math.round(analysis.learning_state_confidence * 100) + "%" : ""}
      </span>
    </h3>
    ${evidence ? `<ul>${evidence}</ul>` : ""}
    ${analysis.suggestion ? `<div class="sugg">建议：${escapeHTML(analysis.suggestion)}</div>` : ""}
    ${item.error ? `<div class="sugg" style="color:var(--danger)">${escapeHTML(item.error)}</div>` : ""}
    ${(item.errors && item.errors.length) || item.raw_output
      ? `<details class="diag"><summary>校验详情</summary>
          ${(item.errors || []).map((line) => `<div>${escapeHTML(line)}</div>`).join("")}
          ${item.raw_output ? `<pre>${escapeHTML(item.raw_output)}</pre>` : ""}
        </details>`
      : ""}
  </div>`;
}

function mergeAnalysis(item, rerender) {
  const key = item.window || "";
  const index = app.analyses.findIndex((existing) => (existing.window || "") === key);
  if (index >= 0) {
    const previous = app.analyses[index];
    if (
      previous.status === item.status
      && previous.finished_at === item.finished_at
      && Boolean(previous.pending) === Boolean(item.pending)
    ) {
      return false;
    }
    app.analyses[index] = { ...previous, ...item, pending: Boolean(item.pending) };
  } else {
    app.analyses.unshift({ ...item, pending: Boolean(item.pending) });
  }
  if (rerender) renderAnalyses();
  return true;
}

async function fetchRecentAnalyses() {
  try {
    const url = STUDENT
      ? `/api/live/recent?limit=10&student=${encodeURIComponent(STUDENT)}`
      : "/api/live/recent?limit=10";
    const response = await fetch(url);
    if (!response.ok) return;
    const data = await response.json();
    let changed = false;
    (data.analyses || []).forEach((item) => {
      if (mergeAnalysis(item, false)) changed = true;
    });
    if (changed) renderAnalyses();
  } catch (error) {
    /* server not up yet — the next tick retries */
  }
}

function renderAnalyses() {
  const node = $("liveAnalyses");
  node.innerHTML = app.analyses.length
    ? app.analyses.map(analysisCard).join("")
    : '<div class="empty">首窗完成后分析，随后按事件或周期触发</div>';
}

function escapeHTML(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/* ---------------------------------------------------------------- upload */
function setupUpload() {
  const drop = $("drop");
  const input = $("file");
  const button = $("uploadBtn");

  const choose = (file) => {
    if (!file) return;
    app.file = file;
    $("fileName").textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB`;
    button.disabled = false;
  };

  drop.addEventListener("click", () => input.click());
  input.addEventListener("change", () => choose(input.files[0]));
  ["dragover", "dragenter"].forEach((type) =>
    drop.addEventListener(type, (event) => {
      event.preventDefault();
      drop.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((type) =>
    drop.addEventListener(type, (event) => {
      event.preventDefault();
      drop.classList.remove("dragover");
    })
  );
  drop.addEventListener("drop", (event) => choose(event.dataTransfer.files[0]));
  button.addEventListener("click", submitJob);
}

async function submitJob() {
  if (!app.file) return;
  const button = $("uploadBtn");
  button.disabled = true;
  $("jobStatus").textContent = "上传中…";
  $("jobProgress").style.width = "2%";

  const form = new FormData();
  form.append("file", app.file);
  form.append("analyze", $("doAnalyze").checked ? "true" : "false");
  if (STUDENT) form.append("student", STUDENT);

  try {
    const response = await fetch("/api/jobs", { method: "POST", body: form });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || response.statusText);
    }
    const job = await response.json();
    $("jobStatus").textContent = "处理中…";
    pollJob(job.id);
  } catch (error) {
    $("jobStatus").textContent = `上传失败：${error.message}`;
    $("jobProgress").style.width = "0";
    button.disabled = false;
  }
}

function pollJob(jobId) {
  const timer = setInterval(async () => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`);
      if (!response.ok) throw new Error(response.statusText);
      const job = await response.json();
      renderJob(job);
      if (job.status === "done" || job.status === "error") {
        clearInterval(timer);
        $("uploadBtn").disabled = false;
      }
    } catch (error) {
      clearInterval(timer);
      $("jobStatus").textContent = `查询失败：${error.message}`;
      $("uploadBtn").disabled = false;
    }
  }, 1000);
}

function renderJob(job) {
  $("jobProgress").style.width = `${Math.round((job.progress || 0) * 100)}%`;
  $("jobStatus").textContent = job.error ? `失败：${job.error}` : job.message;

  const body = $("jobWindows").querySelector("tbody");
  body.innerHTML = (job.windows || []).slice().reverse().map(windowRow).join("");
  $("jobWindowsEmpty").style.display = job.windows && job.windows.length ? "none" : "block";
  renderEmotionSummary(
    "jobEmotionPanel", "jobEmotionBars", "jobEmotionMeta", job.windows || []
  );

  const analyses = (job.analyses || []).slice().reverse();
  $("jobAnalyses").innerHTML = analyses.length
    ? analyses.map(analysisCard).join("")
    : '<div class="empty">上传后按窗口自动生成</div>';
}

/* ------------------------------------------------------------------ init */
function init() {
  applyTheme(localStorage.getItem("la-theme") || currentTheme());
  setupTabs();
  setupUpload();

  $("theme").addEventListener("click", () => {
    applyTheme(currentTheme() === "dark" ? "light" : "dark");
    if (app.analyses.length) renderAnalyses();
  });
  $("startCam").addEventListener("click", startCamera);
  $("stopCam").addEventListener("click", stopCamera);
  const keepAliveBox = $("keepAlive");
  if (keepAliveBox) {
    keepAliveBox.checked = localStorage.getItem("la-keep-alive") === "1";
    app.keepAlive = keepAliveBox.checked;
    keepAliveBox.addEventListener("change", () => {
      app.keepAlive = keepAliveBox.checked;
      localStorage.setItem("la-keep-alive", app.keepAlive ? "1" : "0");
      updateRecordingIndicators();
      const onCameraTab = document
        .querySelector('.tabs button[data-tab="camera"]')
        .classList.contains("active");
      if (!app.keepAlive && !onCameraTab && app.stream) stopCamera();
      if (app.keepAlive && app.stream) requestWakeLock();
    });
  }
  document.addEventListener("visibilitychange", () => {
    updateRecordingIndicators();
    if (!document.hidden && app.stream) requestWakeLock();
  });
  $("captureInterval").addEventListener("change", () => {
    // Apply a new cadence without restarting the camera/WebSocket.
    if (app.ws && app.ws.readyState === WebSocket.OPEN) startCapture();
  });
  ["liveWindows", "jobWindows"].forEach((id) => {
    $(id).addEventListener("click", (event) => {
      const row = event.target.closest("tr.window-row");
      if (!row) return;
      const detail = row.nextElementSibling;
      if (detail && detail.classList.contains("detail-row")) {
        detail.hidden = !detail.hidden;
      }
    });
  });
  window.addEventListener("beforeunload", stopCamera);
  fetchRecentAnalyses();
  setInterval(fetchRecentAnalyses, 3000);
}

document.addEventListener("DOMContentLoaded", init);
