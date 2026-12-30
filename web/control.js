"use strict";

const RANGE_LABELS = {
  all: "Semua waktu",
  "5m": "5 menit terakhir",
  "15m": "15 menit terakhir",
  "1h": "1 jam terakhir",
  "6h": "6 jam terakhir",
  "24h": "24 jam terakhir",
  "7d": "7 hari terakhir",
};

const CLASS_LABELS = {
  car: "Mobil",
  motorcycle: "Motor",
  bus: "Bus",
  truck: "Truk",
};

const state = {
  cameraId: "",
  cameras: [],
  range: "all",
  activeTab: "violations",
  isPlaying: false,
  busy: false,
  apiKey: localStorage.getItem("traffic_api_key") || "",
  chart: null,
  ws: null,
  refreshTimer: null,
};

const el = (id) => document.getElementById(id);

function withAuthUrl(path) {
  if (!state.apiKey) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}api_key=${encodeURIComponent(state.apiKey)}`;
}

async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.apiKey) headers["X-API-Key"] = state.apiKey;
  const res = await fetch(path, { ...options, headers });
  if (res.status === 401) {
    showGlobalError("Akses ditolak (401). Buka tombol API Key untuk mengisi X-API-Key server.");
    throw new Error("Unauthorized");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  clearGlobalError();
  return res.json();
}

function showGlobalError(msg) {
  const box = el("global-error");
  box.textContent = msg;
  box.hidden = false;
}

function clearGlobalError() {
  const box = el("global-error");
  box.hidden = true;
  box.textContent = "";
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("traffic_theme", theme);
  const btn = el("theme-toggle");
  const isDark = theme === "dark";
  btn.textContent = isDark ? "Mode Terang" : "Mode Gelap";
  btn.setAttribute("aria-pressed", String(isDark));
  if (state.chart) {
    updateChartTheme();
    state.chart.update("none");
  }
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function updateChartTheme() {
  if (!state.chart) return;
  const ink = getCssVar("--ink");
  const border = getCssVar("--border");
  const accent = getCssVar("--accent");
  state.chart.data.datasets[0].backgroundColor = accent;
  state.chart.options.scales.x.ticks.color = ink;
  state.chart.options.scales.y.ticks.color = ink;
  state.chart.options.scales.x.grid.color = border;
}

function renderChart(byClass) {
  const entries = Object.entries(byClass || {}).sort((a, b) => b[1] - a[1]);
  const summary = el("class-summary");
  summary.innerHTML = "";

  const canvas = el("class-chart");
  const emptyBox = el("chart-empty");

  if (entries.length === 0) {
    canvas.hidden = true;
    emptyBox.hidden = false;
    if (state.chart) {
      state.chart.destroy();
      state.chart = null;
    }
    return;
  }

  canvas.hidden = false;
  emptyBox.hidden = true;

  for (const [cls, count] of entries) {
    const li = document.createElement("li");
    const nameSpan = document.createElement("span");
    nameSpan.textContent = `${CLASS_LABELS[cls] || cls} (${cls})`;
    const valSpan = document.createElement("strong");
    valSpan.textContent = String(count);
    li.append(nameSpan, valSpan);
    summary.appendChild(li);
  }

  if (typeof window.Chart === "undefined") {
    canvas.hidden = true;
    return;
  }

  const labels = entries.map(([cls]) => CLASS_LABELS[cls] || cls);
  const values = entries.map(([, count]) => count);

  if (!state.chart) {
    state.chart = new window.Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [{
          label: "Jumlah Perlintasan",
          data: values,
          backgroundColor: getCssVar("--accent"),
          borderRadius: 4,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: { display: false },
        },
        scales: {
          x: {
            beginAtZero: true,
            ticks: { precision: 0, color: getCssVar("--ink") },
            grid: { color: getCssVar("--border") },
          },
          y: {
            ticks: { color: getCssVar("--ink") },
            grid: { display: false },
          },
        },
      },
    });
  } else {
    state.chart.data.labels = labels;
    state.chart.data.datasets[0].data = values;
    updateChartTheme();
    state.chart.update("none");
  }
}

function updateControlsUI() {
  const playBtn = el("play-btn");
  const stopBtn = el("stop-btn");
  const badge = el("video-state-badge");

  if (!state.cameraId) {
    playBtn.disabled = true;
    stopBtn.disabled = true;
    badge.textContent = "STOP";
    badge.className = "video-badge stopped";
    return;
  }

  playBtn.disabled = state.busy || state.isPlaying;
  stopBtn.disabled = state.busy || !state.isPlaying;
  badge.textContent = state.isPlaying ? "PLAY" : "STOP";
  badge.className = state.isPlaying ? "video-badge playing" : "video-badge stopped";
}

function updateStreamUI() {
  const img = el("mjpeg-stream");
  const placeholder = el("stream-placeholder");
  const title = el("stream-title");

  updateControlsUI();

  if (!state.cameraId) {
    img.hidden = true;
    img.removeAttribute("src");
    placeholder.hidden = false;
    placeholder.textContent = "Tidak ada kamera aktif ditemukan di config/cameras.yaml.";
    return;
  }

  title.textContent = `Stream Kamera: ${state.cameraId}`;

  if (!state.isPlaying) {
    img.hidden = true;
    img.removeAttribute("src");
    placeholder.hidden = false;
    placeholder.textContent = "Video dalam keadaan stop. Tekan tombol Play untuk memulai.";
    return;
  }

  placeholder.hidden = true;
  img.hidden = false;
  img.onerror = () => {
    if (!state.isPlaying) return;
    img.hidden = true;
    placeholder.hidden = false;
    placeholder.textContent = "Stream belum tersedia atau gagal dimuat. Periksa server dan API Key.";
  };
  const sep = state.apiKey ? "&" : "?";
  const base = withAuthUrl(`/api/stream/${encodeURIComponent(state.cameraId)}`);
  img.src = `${base}${sep}t=${Date.now()}`;
}

async function playCamera() {
  if (!state.cameraId || state.busy) return;
  state.busy = true;
  updateControlsUI();
  try {
    await apiFetch(`/api/cameras/${encodeURIComponent(state.cameraId)}/start`, {
      method: "POST",
    });
    state.isPlaying = true;
  } catch (err) {
    showGlobalError(`Gagal memulai video: ${err.message}`);
  } finally {
    state.busy = false;
    updateStreamUI();
  }
}

async function stopCamera() {
  if (!state.cameraId || state.busy) return;
  state.busy = true;
  // Tutup koneksi MJPEG dulu agar stream langsung berhenti
  state.isPlaying = false;
  updateStreamUI();
  try {
    await apiFetch(`/api/cameras/${encodeURIComponent(state.cameraId)}/stop`, {
      method: "POST",
    });
  } catch (err) {
    showGlobalError(`Gagal menghentikan video: ${err.message}`);
  } finally {
    state.busy = false;
    updateStreamUI();
  }
}

async function loadCameras() {
  const select = el("camera-select");
  try {
    const data = await apiFetch("/api/cameras");
    const cams = data.cameras || [];
    state.cameras = cams;
    select.innerHTML = "";

    if (cams.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Kosong";
      select.appendChild(opt);
      state.cameraId = "";
      state.isPlaying = false;
      updateStreamUI();
      return;
    }

    for (const cam of cams) {
      const opt = document.createElement("option");
      opt.value = cam.id;
      opt.textContent = `${cam.id}: ${cam.name}`;
      select.appendChild(opt);
    }

    if (!state.cameraId || !cams.some((c) => c.id === state.cameraId)) {
      state.cameraId = cams[0].id;
    }
    select.value = state.cameraId;
    const selected = cams.find((c) => c.id === state.cameraId);
    state.isPlaying = Boolean(selected && selected.running);
    updateStreamUI();
  } catch (err) {
    select.innerHTML = `<option value="">Gagal memuat</option>`;
    state.cameraId = "";
    state.isPlaying = false;
    updateStreamUI();
    showGlobalError(`Gagal memuat daftar kamera: ${err.message}`);
  }
}

async function loadStats() {
  const params = new URLSearchParams({ range: state.range });
  if (state.cameraId) params.set("camera_id", state.cameraId);
  el("chart-range-label").textContent = RANGE_LABELS[state.range] || state.range;

  try {
    const data = await apiFetch(`/api/stats?${params.toString()}`);
    el("metric-passages").textContent = String(data.total_passages ?? 0);
    el("metric-speed").textContent = `${Number(data.avg_speed_kmh ?? 0).toFixed(1)} km/jam`;
    el("metric-violations").textContent = String(data.total_violations ?? 0);
    renderChart(data.passages_by_class);
  } catch (err) {
    el("metric-passages").textContent = "N/A";
    el("metric-speed").textContent = "N/A";
    el("metric-violations").textContent = "N/A";
    showGlobalError(`Gagal memuat statistik: ${err.message}`);
  }
}

async function loadViolations() {
  const box = el("violations-state");
  const wrap = el("violations-table-wrap");
  const tbody = el("violations-tbody");

  const params = new URLSearchParams({ range: state.range, limit: "50" });
  if (state.cameraId) params.set("camera_id", state.cameraId);
  const vType = el("violation-type-filter").value;
  if (vType) params.set("violation_type", vType);

  try {
    const data = await apiFetch(`/api/violations?${params.toString()}`);
    const items = data.items || [];
    tbody.innerHTML = "";

    if (items.length === 0) {
      wrap.hidden = true;
      box.hidden = false;
      box.textContent = "Belum ada pelanggaran yang cocok dengan filter ini.";
      return;
    }

    for (const item of items) {
      const tr = document.createElement("tr");
      const snapBtn = item.snapshot_path
        ? `<button type="button" class="btn btn-secondary" data-snap="${item.snapshot_path}" data-meta="${item.violation_type.toUpperCase()} | #${item.track_id} ${item.class_name} | ${item.speed_kmh.toFixed(1)} km/jam | t=${item.video_timestamp_s.toFixed(2)}s">Lihat Bukti</button>`
        : `<span class="muted">Tidak ada</span>`;

      tr.innerHTML = `
        <td>#${item.track_id}</td>
        <td><span class="tag tag-danger">${item.violation_type}</span></td>
        <td>${CLASS_LABELS[item.class_name] || item.class_name}</td>
        <td>${Number(item.speed_kmh).toFixed(1)} km/jam</td>
        <td>${Number(item.speed_limit_kmh).toFixed(0)} km/jam</td>
        <td>${Number(item.video_timestamp_s).toFixed(2)} dtk</td>
        <td>${snapBtn}</td>
      `;
      tbody.appendChild(tr);
    }

    for (const btn of tbody.querySelectorAll("[data-snap]")) {
      btn.addEventListener("click", () => {
        el("snapshot-img").src = withAuthUrl(btn.getAttribute("data-snap"));
        el("snapshot-meta").textContent = btn.getAttribute("data-meta");
        el("snapshot-dialog").showModal();
      });
    }

    box.hidden = true;
    wrap.hidden = false;
  } catch (err) {
    wrap.hidden = true;
    box.hidden = false;
    box.textContent = `Gagal memuat pelanggaran: ${err.message}`;
  }
}

async function loadPassages() {
  const box = el("passages-state");
  const wrap = el("passages-table-wrap");
  const tbody = el("passages-tbody");

  const params = new URLSearchParams({ range: state.range, limit: "50" });
  if (state.cameraId) params.set("camera_id", state.cameraId);
  const cls = el("class-name-filter").value;
  if (cls) params.set("class_name", cls);

  try {
    const data = await apiFetch(`/api/passages?${params.toString()}`);
    const items = data.items || [];
    tbody.innerHTML = "";

    if (items.length === 0) {
      wrap.hidden = true;
      box.hidden = false;
      box.textContent = "Belum ada perlintasan kendaraan yang cocok dengan filter ini.";
      return;
    }

    for (const item of items) {
      const tr = document.createElement("tr");
      const dirClass = item.direction === "wrong_way" ? "tag-danger" : "tag-ok";
      const timeStr = new Date(item.created_at).toLocaleTimeString("id-ID");

      tr.innerHTML = `
        <td>#${item.track_id}</td>
        <td>${CLASS_LABELS[item.class_name] || item.class_name}</td>
        <td><span class="tag ${dirClass}">${item.direction}</span></td>
        <td>${Number(item.speed_kmh).toFixed(1)} km/jam</td>
        <td>${Number(item.video_timestamp_s).toFixed(2)} dtk</td>
        <td>${timeStr}</td>
      `;
      tbody.appendChild(tr);
    }

    box.hidden = true;
    wrap.hidden = false;
  } catch (err) {
    wrap.hidden = true;
    box.hidden = false;
    box.textContent = `Gagal memuat perlintasan: ${err.message}`;
  }
}

async function refreshAll() {
  await loadStats();
  if (state.activeTab === "violations") {
    await loadViolations();
  } else {
    await loadPassages();
  }
}

function scheduleRefresh() {
  if (state.refreshTimer) return;
  state.refreshTimer = window.setTimeout(async () => {
    state.refreshTimer = null;
    await refreshAll();
  }, 400);
}

function setWsStatus(mode, text) {
  const dot = el("ws-dot");
  dot.className = "status-dot" + (mode ? ` ${mode}` : "");
  el("ws-label").textContent = text;
}

function connectWebSocket() {
  if (state.ws) {
    state.ws.onclose = null;
    state.ws.close();
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const url = withAuthUrl(`${proto}//${location.host}/ws/events`);
  const ws = new WebSocket(url);
  state.ws = ws;

  ws.onopen = () => setWsStatus("connected", "Terhubung langsung");
  ws.onmessage = () => scheduleRefresh();
  ws.onerror = () => setWsStatus("error", "Koneksi bermasalah");
  ws.onclose = () => {
    setWsStatus("error", "Terputus, mencoba ulang...");
    window.setTimeout(connectWebSocket, 3000);
  };
}

function switchTab(tab) {
  state.activeTab = tab;
  const isViol = tab === "violations";
  el("tab-violations").classList.toggle("active", isViol);
  el("tab-violations").setAttribute("aria-selected", String(isViol));
  el("tab-passages").classList.toggle("active", !isViol);
  el("tab-passages").setAttribute("aria-selected", String(!isViol));

  el("panel-violations").hidden = !isViol;
  el("panel-passages").hidden = isViol;
  el("violation-filter-wrap").hidden = !isViol;
  el("class-filter-wrap").hidden = isViol;

  if (isViol) loadViolations();
  else loadPassages();
}

function init() {
  const savedTheme = localStorage.getItem("traffic_theme") || "light";
  setTheme(savedTheme);

  el("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    setTheme(next);
  });

  el("camera-select").addEventListener("change", (e) => {
    state.cameraId = e.target.value;
    const selected = state.cameras.find((c) => c.id === state.cameraId);
    state.isPlaying = Boolean(selected && selected.running);
    updateStreamUI();
    refreshAll();
  });

  el("range-select").addEventListener("change", (e) => {
    state.range = e.target.value;
    refreshAll();
  });

  el("play-btn").addEventListener("click", playCamera);
  el("stop-btn").addEventListener("click", stopCamera);

  el("tab-violations").addEventListener("click", () => switchTab("violations"));
  el("tab-passages").addEventListener("click", () => switchTab("passages"));
  el("violation-type-filter").addEventListener("change", loadViolations);
  el("class-name-filter").addEventListener("change", loadPassages);
  el("refresh-btn").addEventListener("click", refreshAll);

  for (const closeBtn of document.querySelectorAll("[data-close]")) {
    closeBtn.addEventListener("click", () => {
      el(closeBtn.getAttribute("data-close")).close();
    });
  }

  el("api-key-btn").addEventListener("click", () => {
    el("api-key-input").value = state.apiKey;
    el("api-key-dialog").showModal();
  });

  el("api-key-clear").addEventListener("click", async () => {
    state.apiKey = "";
    localStorage.removeItem("traffic_api_key");
    el("api-key-input").value = "";
    el("api-key-dialog").close();
    await loadCameras();
    await refreshAll();
    connectWebSocket();
  });

  el("api-key-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    state.apiKey = el("api-key-input").value.trim();
    if (state.apiKey) localStorage.setItem("traffic_api_key", state.apiKey);
    else localStorage.removeItem("traffic_api_key");
    el("api-key-dialog").close();
    await loadCameras();
    await refreshAll();
    connectWebSocket();
  });

  loadCameras().then(() => {
    refreshAll();
    connectWebSocket();
  });
}

document.addEventListener("DOMContentLoaded", init);
