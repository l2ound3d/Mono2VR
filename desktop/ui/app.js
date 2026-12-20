/* Studio window. Talks to the Python converter through the Tauri bridge. */

const CAPS = { "1080p": 1080, "720p": 720, Native: 0 };
const LAYOUT_LABEL = {
  full_sbs: "Full SBS",
  half_sbs: "Half SBS",
  full_tb: "Full top-bottom",
  half_tb: "Half top-bottom",
};
const CODEC_LABEL = {
  hevc_nvenc: "HEVC NVENC",
  libx265: "HEVC",
  libx264: "H.264",
  h264_nvenc: "H.264 NVENC",
};
const CODEC_SHORT = { hevc_nvenc: "HEVC", libx265: "HEVC", libx264: "H.264", h264_nvenc: "H.264" };
const TENSORRT_LABEL = { auto: "Auto", on: "On", off: "Off" };
const CONTAINER_LABEL = { auto: "Auto (MP4 / MKV)", mp4: "MP4", mkv: "MKV" };
const TRACKS_LABEL = {
  all: "All audio & subs",
  all_no_subs: "All audio (no subs)",
  default: "Default tracks",
  none: "Video only",
};
const METHOD_LABEL = {
  forward_inpaint: "AI Inpaint",
  row_flow_v3: "Row flow",
  mlbw_l2: "MLBW",
  forward_fill: "Forward fill",
};
const PLAY_PATH = "M1 1.2v11.6c0 .5.5.8.9.5l9.3-5.8c.4-.2.4-.8 0-1.1L1.9.6C1.5.4 1 .7 1 1.2z";
const PAUSE_PATH = "M1.2 1h3.2c.4 0 .6.2.6.6v10.8c0 .4-.2.6-.6.6H1.2c-.4 0-.6-.2-.6-.6V1.6c0-.4.2-.6.6-.6zm6.4 0h3.2c.4 0 .6.2.6.6v10.8c0 .4-.2.6-.6.6H7.6c-.4 0-.6-.2-.6-.6V1.6c0-.4.2-.6.6-.6z";

const state = {
  items: [],
  selected: null,
  seq: 1,
  outputDir: "",
  backend: "DP2_S",
  method: "forward_inpaint",
  codec: "hevc_nvenc",
  pixFmt: "yuv420p",
  layout: "full_sbs",
  depthCap: "1080p",
  strength: 1,
  convergence: "auto",
  dilation: 2,
  feather: 2,
  tensorrt: "auto",
  tensorrtModes: ["auto", "on", "off"],
  tensorrtAvailable: false,
  container: "auto",
  containers: ["auto", "mp4", "mkv"],
  tracksMode: "all",
  tracksModes: ["all", "all_no_subs", "default", "none"],
  view: "original",
  gpuName: null,
  backends: [
    { id: "VDA_S", label: "Video Depth Anything S (relative)", metric: false, license_note: "" },
    { id: "DP2_S", label: "Depth Pro 2 S (metric, estimates focal length)", metric: true, license_note: "Depth Pro 2 weights are licensed for non-commercial research. Personal use is fine. Do not redistribute the weights." },
    { id: "DP2_H", label: "Depth Pro 2 H+ (metric, estimates focal length)", metric: true, license_note: "Depth Pro 2 weights are licensed for non-commercial research. Personal use is fine. Do not redistribute the weights." },
  ],
  methods: ["forward_inpaint", "row_flow_v3", "mlbw_l2", "forward_fill"],
  codecs: ["hevc_nvenc", "libx264", "libx265"],
  pixFmts: ["yuv420p", "yuv420p10le"],
  layouts: ["full_sbs", "half_sbs", "full_tb", "half_tb"],
  qualities: { Fast: "VDA_S", Balanced: "DP2_S", Max: "DP2_H" },
  metricIds: new Set(["DP2_S", "DP2_B", "DP2_L", "DP2_H"]),
  running: false,
  advanced: false,
  license: "",
};

let activeItem = null;
let activeStartedMs = 0;
let elapsedTimer = 0;
let anaTimer = 0;
const $ = (id) => document.getElementById(id);

function selected() {
  return state.items.find((item) => item.id === state.selected) || null;
}

function clock(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return "0:00";
  const total = Math.max(0, Math.round(Number(seconds)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours) return hours + ":" + String(minutes).padStart(2, "0") + ":" + String(secs).padStart(2, "0");
  return minutes + ":" + String(secs).padStart(2, "0");
}

function resolutionLabel(width, height) {
  if (!width || !height) return "";
  if (Math.min(width, height) >= 2000 || Math.max(width, height) >= 3800) return "4K";
  for (const [nominal, label] of [[1440, "1440p"], [1080, "1080p"], [720, "720p"], [480, "480p"]]) {
    if (Math.abs(height - nominal) <= nominal * 0.08) return label;
  }
  return width + "×" + height;
}

function outputSize(item) {
  if (!item || !item.width || !item.height) return "";
  let width = item.width;
  let height = item.height;
  if ($("upscale").checked) {
    const [maxW, maxH] = width >= height ? [3840, 2160] : [2160, 3840];
    const scale = Math.min(maxW / width, maxH / height);
    if (scale > 1) {
      width = Math.max(2, Math.round(width * scale / 2) * 2);
      height = Math.max(2, Math.round(height * scale / 2) * 2);
    }
  }
  if (state.layout === "full_sbs") width *= 2;
  if (state.layout === "full_tb") height *= 2;
  return width + " × " + height;
}

function boostText() {
  const number = Number(state.strength);
  let text = number.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  if (!text.includes(".")) text += ".0";
  const metric = state.metricIds.has(state.backend);
  return metric ? text + "×<small>" + +(65 * number).toFixed(1) + " mm</small>" : text + "%";
}

function summaryText() {
  const bit = String(state.pixFmt).includes("10") ? "10-bit" : "8-bit";
  const cap = state.depthCap === "Native" ? "native depth" : state.depthCap + " cap";
  const parts = [
    CODEC_LABEL[state.codec] || state.codec,
    bit,
    cap,
    LAYOUT_LABEL[state.layout] || state.layout,
    METHOD_LABEL[state.method] || state.method,
  ];
  if (state.tensorrt === "on" || (state.tensorrt === "auto" && state.tensorrtAvailable)) {
    parts.push("TensorRT");
  }
  if (state.container && state.container !== "auto") {
    parts.push(state.container.toUpperCase());
  }
  return parts.join(" · ");
}

function headline() {
  const items = state.items;
  const count = (status) => items.filter((item) => item.status === status).length;
  const videos = items.length;
  const parts = [videos === 1 ? "1 video" : videos + " videos"];
  for (const key of ["converting", "done", "queued"]) {
    const n = count(key);
    if (n) parts.push(n + " " + key);
  }
  const errors = count("error");
  if (errors) parts.push(errors === 1 ? "1 error" : errors + " errors");
  const canceled = count("canceled");
  if (canceled) parts.push(canceled + " canceled");
  return "· " + parts.join(" · ");
}

function detail(item) {
  const label = resolutionLabel(item.width, item.height) || "Video";
  const target = label + " → " + (LAYOUT_LABEL[state.layout] || state.layout) + " " + (CODEC_SHORT[state.codec] || "");
  if (item.busy || item.status === "converting") {
    const compiling = item.stage && /compil/i.test(item.stage) && (!item.done || item.progress == null);
    if (compiling) {
      const parts = [item.stage];
      if (item.elapsed != null) parts.push(clock(item.elapsed) + " elapsed");
      return parts.join(" · ");
    }
    const extras = [];
    if (item.done != null && item.total) {
      extras.push(item.done + "/" + item.total + " frames");
    }
    if (item.rate) extras.push(Number(item.rate).toFixed(1) + " fps");
    if (item.elapsed != null) extras.push(clock(item.elapsed) + " elapsed");
    if (item.eta != null) extras.push(clock(item.eta) + " left");
    return [target.trim(), ...extras].join(" · ");
  }
  if (item.cadence && item.status !== "error") return item.cadence;
  const base = item.tracksSummary ? target.trim() + " · " + item.tracksSummary : target.trim();
  if (item.status === "done") return base;
  if (item.status === "error") return item.error || "Something went wrong";
  if (item.status === "canceled") return "Canceled";
  return base + " · Waiting";
}

function toast(text) {
  const node = $("toast");
  node.textContent = text;
  node.classList.remove("hidden");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => node.classList.add("hidden"), 5000);
}

function fillSelect(node, values, current, label) {
  node.innerHTML = "";
  for (const value of values) {
    const option = document.createElement("option");
    option.value = typeof value === "string" ? value : value.id;
    option.textContent = label(value);
    node.appendChild(option);
  }
  node.value = current;
}

function renderControls() {
  const queued = state.items.filter((item) => item.status === "queued").length;
  const hasSelection = selected() != null;
  const empty = state.items.length === 0;
  $("drop").classList.toggle("hidden", !empty);
  $("stage").classList.toggle("hidden", empty);
  $("queue").classList.toggle("hidden", empty);
  document.querySelectorAll("aside select, aside input, #quality button, #change-output").forEach((field) => field.disabled = state.running);
  if (empty) $("preview-label").textContent = "Preview 5s";
  $("preview").disabled = !hasSelection || state.running;
  $("preview").className = "btn " + ($("preview").disabled ? "dim-s" : "secondary");
  const convert = $("convert");
  convert.disabled = state.running ? false : queued === 0;
  convert.className = "btn " + (convert.disabled ? "dim-p" : "primary");
  $("convert-label").textContent = state.running ? "Cancel" : queued ? "Convert Queue (" + queued + ")" : "Convert to VR";
  const metric = state.metricIds.has(state.backend);
  $("boost-label").textContent = metric ? "Depth boost" : "Divergence";
  $("boost").setAttribute("aria-label", $("boost-label").textContent);
  $("boost").value = state.strength;
  document.querySelectorAll(".ticks span").forEach((tick) => {
    tick.textContent = tick.textContent.slice(0, -1) + (metric ? "×" : "%");
  });
  $("model").textContent = $("backend").selectedOptions[0]?.textContent.split(" (")[0] + (metric ? " · Metric depth" : " · Relative depth");
  $("adv-toggle").setAttribute("aria-expanded", String(state.advanced));
  $("size-row").classList.toggle("hidden", empty);
  $("boost-val").innerHTML = boostText();
  const percent = ((state.strength - 0.25) / (3 - 0.25)) * 100;
  $("boost").style.setProperty("--p", percent + "%");
  $("summary").textContent = summaryText();
  $("output-path").textContent = state.outputDir;
  $("output-path").title = state.outputDir;
  $("gpu-text").textContent = state.gpuName
    ? state.gpuName + " · " + (state.running ? "Converting" : "Ready")
    : state.running
      ? "CPU fallback · Converting"
      : "CPU fallback";
  $("gpu-dot").className = "dot" + (state.running ? " busy" : state.gpuName ? "" : " cpu");
  document.querySelectorAll("#quality button").forEach((button) => {
    button.classList.toggle("on", state.qualities[button.dataset.q] === state.backend);
  });
  document.querySelectorAll("#switcher button").forEach((button) => {
    button.disabled = state.running && (button.dataset.view === "depth" || (!rendered(selected()) && button.dataset.view !== "original"));
    button.classList.toggle("on", button.dataset.view === state.view);
  });
  $("advanced").classList.toggle("open", state.advanced);
  state.license = licenseFor(state.backend);
  $("license").textContent = state.license;
  const item = selected();
  if (item && !empty) {
    $("meta-name").textContent = item.name;
    const rest = [resolutionLabel(item.width, item.height), item.fps ? formatFps(item.fps) : "", item.duration ? clock(item.duration) : ""]
      .filter(Boolean)
      .join(" · ");
    $("meta-rest").textContent = rest;
    $("chip").textContent = outputSize(item);
  }
  $("gpu").setAttribute("aria-label", $("gpu-text").textContent);
  $("clear-done").classList.toggle("hidden", !state.items.some((i) => i.status === "done"));
  $("queue-summary").textContent = empty ? "" : headline();
}

function formatFps(fps) {
  const text = Number(fps).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  return text + " fps";
}

// Progress is frequent. Keep the thumbnail, buttons and keyboard focus intact.
function updateProgress(item) {
  const row = $("rows").querySelector(`[data-id="${item.id}"]`);
  const bar = row?.querySelector(".bar");
  if (!bar) return;
  const progress = item.progress == null ? null : Math.max(0, Math.min(100, item.progress));
  bar.classList.toggle("indeterminate", progress == null);
  bar.firstElementChild.style.width = progress == null ? "" : progress + "%";
  row.querySelector(".pct").textContent = progress == null ? "" : Math.round(progress) + "%";
  const compiling = item.stage && /compil/i.test(item.stage) && (!item.done || progress == null);
  row.querySelector(".st").textContent = compiling ? "Compiling TRT" : item.status === "converting" ? "Converting" : "Previewing";
  if (/^(Repairing|Checking|Interpolating|Preparing|Cadence)/.test(item.stage || "")) {
    row.querySelector(".m").textContent = item.stage;
    row.title = item.stage;
    return;
  }
  const stats = [
    item.rate ? Number(item.rate).toFixed(1) + " fps" : "",
    item.elapsed != null ? clock(item.elapsed) + " elapsed" : "",
    item.eta != null ? clock(item.eta) + " left" : "",
  ].filter(Boolean);
  row.querySelector(".m").textContent = compiling ? detail(item) : stats.join(" · ") || detail(item);
  row.title = item.name + " · " + detail(item);
}

function renderQueue() {
  const rows = $("rows");
  const scroll = rows.scrollLeft;
  rows.innerHTML = "";
  for (const item of state.items) {
    const row = document.createElement("div");
    row.className = "item" + (item.id === state.selected ? " sel" : "");
    row.dataset.id = String(item.id);
    row.title = item.name + " · " + detail(item);
    row.tabIndex = 0;
    row.addEventListener("keydown", (e) => {
      if (e.target === row && e.key === "Enter") selectItem(item.id);
    });
    row.addEventListener("click", () => selectItem(item.id));
    const thumb = document.createElement("div");
    thumb.className = "thumb" + (item.status === "queued" ? " dim" : "");
    if (item.thumbUrl) {
      const img = document.createElement("img");
      img.src = item.thumbUrl;
      img.alt = "";
      thumb.appendChild(img);
    }
    if (item.duration) {
      const dur = document.createElement("span");
      dur.className = "dur";
      dur.textContent = clock(item.duration);
      thumb.appendChild(dur);
    }
    const info = document.createElement("div");
    info.className = "info";
    const name = document.createElement("div");
    name.className = "n";
    const nameText = document.createElement("span");
    nameText.className = "name";
    nameText.textContent = item.name;
    name.appendChild(nameText);
    const meta = document.createElement("div");
    meta.className = "m";
    meta.textContent = detail(item);
    info.appendChild(name);
    info.appendChild(meta);
    if (item.busy || item.status === "converting") {
      const prog = document.createElement("div");
      prog.className = "prog";
      const bar = document.createElement("div");
      bar.className = "bar" + (item.progress == null ? " indeterminate" : "");
      const fill = document.createElement("i");
      if (item.progress != null) fill.style.width = Math.max(0, Math.min(100, item.progress)) + "%";
      bar.appendChild(fill);
      const pct = document.createElement("div");
      pct.className = "pct";
      pct.textContent = item.progress == null ? "" : Math.round(item.progress) + "%";
      prog.appendChild(bar);
      prog.appendChild(pct);
      info.appendChild(prog);
    }
    const status = document.createElement("div");
    status.className = "state";
    status.appendChild(statusNode(item));
    if (item.status === "done" && (item.output || item.preview)) {
      const show = document.createElement("button");
      show.type = "button";
      show.className = "smallbtn";
      show.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="#64b5ff"><path d="M3 6.5A2.5 2.5 0 0 1 5.5 4H9l2 2h7.5A2.5 2.5 0 0 1 21 8.5v9a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"/></svg>Show in Folder';
      show.addEventListener("click", (event) => {
        event.stopPropagation();
        invoke("show_in_folder", { path: item.output || item.preview }).catch((err) => toast(err.message));
      });
      status.insertBefore(show, status.firstChild);
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "x";
    remove.textContent = "×";
    remove.disabled = item.busy || item.status === "converting";
    remove.setAttribute("aria-label", "Remove");
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      removeItem(item.id);
    });
    status.appendChild(remove);
    row.appendChild(thumb);
    row.appendChild(info);
    row.appendChild(status);
    rows.appendChild(row);
  }
  rows.scrollLeft = scroll;
}

function statusNode(item) {
  const wrap = document.createDocumentFragment();
  const label = document.createElement("div");
  if (item.busy || item.status === "converting") {
    const spin = document.createElement("div");
    spin.className = "spin";
    wrap.appendChild(spin);
    label.className = "st blue";
    label.textContent = item.stage && /compil/i.test(item.stage) && (!item.done || item.progress == null)
      ? "Compiling TRT"
      : item.status === "converting" ? "Converting" : "Previewing";
  } else if (item.status === "done") {
    const check = document.createElement("div");
    check.className = "gcheck";
    check.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';
    wrap.appendChild(check);
    label.className = "st green";
    label.textContent = "Done";
  } else if (item.status === "error") {
    label.className = "st red";
    label.textContent = "Error";
  } else if (item.status === "canceled") {
    label.className = "st gray";
    label.textContent = "Canceled";
  } else {
    const dot = document.createElement("div");
    dot.className = "qdot";
    wrap.appendChild(dot);
    label.className = "st gray";
    label.textContent = "Queued";
  }
  wrap.appendChild(label);
  return wrap;
}

function render() {
  renderControls();
  renderQueue();
  updateViewChrome();
}

function selectItem(id) {
  if (id !== state.selected) state.view = "original";
  state.selected = id;
  render();
  loadPlayer();
}

function removeItem(id) {
  state.items = state.items.filter((item) => item.id !== id);
  if (state.selected === id) state.view = "original";
  if (state.selected === id) state.selected = state.items[0] ? state.items[0].id : null;
  render();
  loadPlayer();
}

let imports = Promise.resolve();
function addPaths(paths) {
  if (!Array.isArray(paths) || !paths.length) return;
  imports = imports.then(async () => {
    const status = $("import-status");
    status.classList.remove("hidden");
    try {
      await importPaths(paths, status);
    } finally {
      status.classList.add("hidden");
    }
  }).catch((err) => toast(err.message));
  return imports;
}

async function importPaths(paths, status) {
  status.textContent = "Looking for videos…";
  let scanned;
  try {
    scanned = await bridge({ cmd: "scan", paths });
  } catch (err) {
    toast(err.message);
    return;
  }
  const files = (scanned.files || []).filter((file) => !state.items.some((item) => item.path === file));
  if (!files.length) {
    toast(scanned.files?.length ? "Already in the queue." : "No supported videos found.");
    return;
  }
  for (const [index, file] of files.entries()) {
    status.textContent = "Reading video " + (index + 1) + " of " + files.length + "…";
    let info;
    try {
      info = await bridge({ cmd: "probe", path: file });
    } catch (err) {
      toast(err.message);
      continue;
    }
    const item = {
      id: state.seq++,
      path: info.path,
      name: info.name,
      width: info.width,
      height: info.height,
      fps: info.fps,
      duration: info.duration_s,
      tracksSummary: info.tracks_summary || "",
      thumb: info.thumb,
      thumbUrl: "",
      status: "queued",
      progress: null,
      rate: null,
      eta: null,
      elapsed: null,
      done: null,
      total: null,
      stage: "",
      output: null,
      preview: null,
      error: "",
      busy: false,
    };
    if (info.thumb) {
      try {
        item.thumbUrl = await invoke("media_url", { path: info.thumb });
      } catch (err) {
        item.thumbUrl = "";
      }
    }
    state.items.push(item);
    if (state.selected == null) state.selected = item.id;
    render();
  }
  loadPlayer();
}

function jobPayload(item, cmd) {
  return {
    cmd,
    path: item.path,
    output_dir: state.outputDir,
    backend: state.backend,
    method: state.method,
    layout: state.layout,
    codec: state.codec,
    pix_fmt: state.pixFmt,
    depth_max_height: CAPS[state.depthCap] ?? 1080,
    strength: state.strength,
    convergence: state.convergence || "auto",
    inpaint_mask_dilation: Number(state.dilation) || 0,
    inpaint_mask_feather: Number(state.feather) || 0,
    protect_borders: $("borders").value !== "off",
    upscale_4k: $("upscale").checked,
    interpolate_60: $("motion").value === "60",
    tensorrt: state.tensorrt,
    container: state.container,
    passthrough_tracks: state.tracksMode === "all_no_subs" ? "all" : state.tracksMode,
    keep_subtitles: state.tracksMode !== "all_no_subs" && state.tracksMode !== "none",
  };
}

async function bridge(request) {
  const result = await invoke("bridge_call", { request });
  if (!result || result.ok === false) {
    const error = new Error((result && result.error) || "Request failed");
    error.canceled = Boolean(result && result.canceled);
    throw error;
  }
  return result;
}

function startElapsedTicker(item) {
  stopElapsedTicker();
  activeStartedMs = Date.now();
  item.elapsed = 0;
  elapsedTimer = setInterval(() => {
    if (!activeItem) return;
    activeItem.elapsed = (Date.now() - activeStartedMs) / 1000;
    updateProgress(activeItem);
  }, 1000);
}

function stopElapsedTicker() {
  if (elapsedTimer) clearInterval(elapsedTimer);
  elapsedTimer = 0;
}

async function runPreview() {
  const item = selected();
  if (!item || state.running) return;
  if (draftMode(selected())) {
    state.view = "original";
    loadPlayer();
  }
  state.running = true;
  item.busy = true;
  item.progress = null;
  item.rate = null;
  item.eta = null;
  item.done = 0;
  item.total = null;
  item.stage = "";
  activeItem = item;
  startElapsedTicker(item);
  render();
  try {
    const start = previewStart(item);
    const result = await bridge({ ...jobPayload(item, "preview"), start_time: start });
    item.previewStart = start;
    item.previewLayout = state.layout;
    item.preview = result.output_path;
    item.draftOnly = false;
    item.useSample = true;
    if (item === selected()) {
      state.view = "sbs";
      await loadPlayer(true);
    }
  } catch (err) {
    if (!err.canceled) {
      item.status = "error";
      item.error = err.message;
      toast(err.message);
    }
  }
  stopElapsedTicker();
  item.busy = false;
  item.progress = null;
  activeItem = null;
  state.running = false;
  render();
}

async function runQueue() {
  if (state.running) {
    try {
      await invoke("bridge_call", { request: { cmd: "cancel" } });
    } catch (err) {
      toast(err.message);
    }
    return;
  }
  const pending = state.items.some((item) => item.status === "queued");
  if (!pending) return;
  if (draftMode(selected())) {
    state.view = "original";
    loadPlayer();
  }
  state.running = true;
  render();
  for (const item of state.items) {
    if (item.status !== "queued") continue;
    item.status = "converting";
    item.busy = true;
    item.progress = null;
    item.rate = null;
    item.eta = null;
    item.done = 0;
    item.total = null;
    item.stage = "";
    item.error = "";
    activeItem = item;
    startElapsedTicker(item);
    render();
    try {
      const result = await bridge(jobPayload(item, "convert"));
      item.status = "done";
      item.draftOnly = false;
      item.output = result.output_path;
      item.outputLayout = state.layout;
      item.useSample = false;
      item.progress = 100;
      if (item.id === state.selected) {
        state.view = "sbs";
        await loadPlayer();
      }
    } catch (err) {
      item.status = err.canceled ? "canceled" : "error";
      item.error = err.message || "";
      stopElapsedTicker();
      item.busy = false;
      activeItem = null;
      render();
      if (err.canceled) {
        state.running = false;
        render();
        return;
      }
      continue;
    }
    stopElapsedTicker();
    item.busy = false;
  }
  activeItem = null;
  state.running = false;
  render();
}

let frameGeneration = 0;
let frameTimer;
let frameBusy = false;
let pendingFrame = null;
let playerGeneration = 0;

function rendered(item) {
  if (item?.draftOnly) return null;
  return item?.useSample ? item.preview : item?.output || item?.preview;
}

function sourceTime(item) {
  const video = $("player");
  const offset = item.preview && video.dataset.path === item.preview ? item.previewStart || 0 : 0;
  return offset + (video.currentTime || 0);
}

function previewStart(item) {
  const time = sourceTime(item);
  if (!item.duration || time < item.duration) return time;
  return Math.max(0, item.duration - 1 / (item.fps || 30));
}

function draftMode(item) {
  return item && (state.view === "depth" || (state.view !== "original" && !rendered(item)));
}

// Keep only the latest pending input. A continuous drag must not starve the displayed frame.
function requestDraft(dragging = false) {
  clearTimeout(frameTimer);
  const item = selected();
  if (!draftMode(item) || !tauriReady() || state.running) return;
  const video = $("player");
  video.pause();
  const generation = dragging ? frameGeneration : ++frameGeneration;
  const view = state.view;
  pendingFrame = null;
  if ($("still").classList.contains("hidden")) {
    $("draft").textContent = "Preparing frame…";
    $("draft").classList.remove("hidden");
  }
  const run = async () => {
    if (generation !== frameGeneration || item !== selected() || view !== state.view) return;
    if (frameBusy) {
      pendingFrame = run;
      return;
    }
    frameBusy = true;
    try {
      const scale = window.devicePixelRatio || 1;
      const result = await bridge({
        ...jobPayload(item, "preview_frame"), tensorrt: "off", view, seconds: sourceTime(item), dragging,
        display_width: Math.round(video.clientWidth * scale),
        display_height: Math.round(video.clientHeight * scale),
      });
      if (generation !== frameGeneration) return;
      const url = await invoke("media_url", { path: result.image_path });
      if (generation !== frameGeneration) return;
      $("still").src = url;
      $("still").classList.remove("hidden");
      $("draft").textContent = (dragging ? "Adjusting" : "Draft frame") + " · " + clock(result.seconds);
    } catch (err) {
      if (generation !== frameGeneration) return;
      toast(err.message);
      state.view = "original";
      renderControls();
      loadPlayer();
    } finally {
      frameBusy = false;
      const next = pendingFrame;
      pendingFrame = null;
      if (next) next();
    }
  };
  if (dragging) run();
  else frameTimer = setTimeout(run, 95);
}

async function loadPlayer(force = false) {
  const version = ++playerGeneration;
  const video = $("player");
  const item = selected();
  frameGeneration++;
  pendingFrame = null;
  clearTimeout(frameTimer);
  $("still").classList.add("hidden");
  $("draft").classList.add("hidden");
  if (!item) {
    stopAnaglyph();
    video.removeAttribute("src");
    video.dataset.path = "";
    return;
  }
  // Keep the source timeline when inspecting a depth map of the original.
  const path = state.view === "original" || (state.view === "depth" && video.dataset.path === item.path)
    ? item.path : rendered(item) || item.path;
  if (force || video.dataset.path !== path) {
    try {
      const url = tauriReady() ? await invoke("media_url", { path }) : null;
      if (version !== playerGeneration) return;
      const returning = video.dataset.path === item.preview || video.dataset.path === item.output;
      const time = returning ? sourceTime(item) : 0;
      video.dataset.path = path;
      video.poster = item.thumbUrl || "";
      if (url) {
        video.src = url;
        if (time && path === item.path) video.currentTime = time;
      }
    } catch (err) {
      toast(err.message);
      return;
    }
  }
  updateViewChrome();
  if (draftMode(item)) requestDraft();
}

function viewLayout() {
  const item = selected();
  return (rendered(item) === item?.preview ? item?.previewLayout : item?.outputLayout) || state.layout;
}

function updateViewChrome() {
  const draft = draftMode(selected());
  const sbs = state.view === "sbs" && !draft && viewLayout().endsWith("sbs");
  const ana = state.view === "anaglyph" && !draft;
  $("play").disabled = !!draft;
  for (const id of ["seam", "eye-l", "eye-r"]) $(id).classList.toggle("hidden", !sbs);
  $("ana").classList.toggle("hidden", !ana);
  $("player").style.visibility = ana ? "hidden" : "visible";
  if (ana && !anaTimer) startAnaglyph();
  if (!ana) stopAnaglyph();
}

function startAnaglyph() {
  stopAnaglyph();
  const video = $("player");
  const canvas = $("ana");
  const ctx = canvas.getContext("2d", { alpha: false });
  const paint = () => {
    if (state.view !== "anaglyph") return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width && height && video.readyState >= 2) {
      const ratio = window.devicePixelRatio || 1;
      const cw = Math.round(width * ratio);
      const ch = Math.round(height * ratio);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      ctx.fillStyle = "#0c0c0e";
      ctx.fillRect(0, 0, cw, ch);
      const layout = viewLayout();
      const horizontal = layout.endsWith("sbs");
      const sw = horizontal ? vw / 2 : vw;
      const sh = horizontal ? vh : vh / 2;
      const aspect = layout.startsWith("half") ? vw / vh : sw / sh;
      const w = Math.min(cw, ch * aspect);
      const h = w / aspect;
      const dest = [(cw - w) / 2, (ch - h) / 2, w, h];
      ctx.filter = "url(#redOnly)";
      ctx.drawImage(video, 0, 0, sw, sh, ...dest);
      ctx.globalCompositeOperation = "lighter";
      ctx.filter = "url(#cyanOnly)";
      ctx.drawImage(video, vw - sw, vh - sh, sw, sh, ...dest);
      ctx.globalCompositeOperation = "source-over";
      ctx.filter = "none";
    }
    anaTimer = requestAnimationFrame(paint);
  };
  anaTimer = requestAnimationFrame(paint);
}

function stopAnaglyph() {
  if (anaTimer) cancelAnimationFrame(anaTimer);
  anaTimer = 0;
}

function syncScrub() {
  const video = $("player");
  if (!video.duration || state.dragging) return;
  const item = selected();
  if (item) {
    const start = previewStart(item);
    const length = item.duration ? Math.min(5, item.duration - start) : 5;
    const stamp = clock(Math.floor(start)) + (start % 1 ? "." + String(Math.floor((start % 1) * 100)).padStart(2, "0") : "");
    $("preview-label").textContent = "Preview " + Math.max(0.1, Math.round(length * 10) / 10) + "s at " + stamp;
  }
  $("scrub").max = Math.ceil(video.duration * (item?.fps || 30));
  const ratio = video.currentTime / video.duration;
  $("scrub").value = String(Math.round(ratio * $("scrub").max));
  $("scrub").style.setProperty("--p", ratio * 100 + "%");
  $("time").textContent = clock(video.currentTime) + " / " + clock(video.duration);
}

function setPlaying(playing) {
  $("play-icon").innerHTML = '<path d="' + (playing ? PAUSE_PATH : PLAY_PATH) + '"/>';
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
}

function licenseFor(id) {
  const chosen = state.backends.find((item) => item.id === id);
  return chosen && chosen.license_note ? chosen.license_note : "";
}

function paintFields() {
  fillSelect($("backend"), state.backends, state.backend, (item) => item.label || item.id);
  fillSelect($("method"), state.methods, state.method, (item) => METHOD_LABEL[item] || item);
  fillSelect($("codec"), state.codecs, state.codec, (item) => CODEC_LABEL[item] || item);
  fillSelect($("pix"), state.pixFmts, state.pixFmt, (item) => (String(item).includes("10") ? "10-bit" : "8-bit"));
  fillSelect($("cap"), ["1080p", "720p", "Native"], state.depthCap, (item) => item);
  fillSelect($("layout"), state.layouts, state.layout, (item) => LAYOUT_LABEL[item] || item);
  fillSelect($("tensorrt"), state.tensorrtModes, state.tensorrt, (item) => TENSORRT_LABEL[item] || item);
  fillSelect($("container"), state.containers, state.container, (item) => CONTAINER_LABEL[item] || item);
  fillSelect($("tracks"), state.tracksModes, state.tracksMode, (item) => TRACKS_LABEL[item] || item);
}

function applyDefaults(data) {
  state.outputDir = data.output_dir || state.outputDir;
  state.backend = data.backend || state.backend;
  state.method = data.method || state.method;
  state.codec = data.codec || state.codec;
  state.pixFmt = data.pix_fmt || state.pixFmt;
  state.layout = data.layout || state.layout;
  state.strength = data.strength == null ? 1 : Number(data.strength);
  state.convergence = data.convergence || "auto";
  state.dilation = data.inpaint_mask_dilation == null ? 2 : data.inpaint_mask_dilation;
  state.feather = data.inpaint_mask_feather == null ? 2 : data.inpaint_mask_feather;
  state.tensorrt = data.tensorrt || state.tensorrt;
  if (data.tensorrt_modes) state.tensorrtModes = data.tensorrt_modes;
  state.tensorrtAvailable = Boolean(data.tensorrt_available);
  state.container = data.container || state.container;
  if (data.containers) state.containers = data.containers;
  if (data.passthrough_tracks === "none") state.tracksMode = "none";
  else if (data.passthrough_tracks === "default") state.tracksMode = "default";
  else if (data.keep_subtitles === false) state.tracksMode = "all_no_subs";
  else state.tracksMode = "all";
  state.gpuName = data.gpu_name || null;
  if (data.backends) {
    state.backends = data.backends;
    state.metricIds = new Set(data.backends.filter((item) => item.metric).map((item) => item.id));
  }
  if (data.methods) state.methods = data.methods;
  if (data.codecs) state.codecs = data.codecs;
  if (data.pix_fmts) state.pixFmts = data.pix_fmts;
  if (data.layouts) state.layouts = data.layouts;
  if (data.qualities) state.qualities = data.qualities;
  const depth = Number(data.depth_max_height);
  state.depthCap = depth === 720 ? "720p" : depth === 0 ? "Native" : "1080p";
  state.license = licenseFor(state.backend);
  paintFields();
  $("convergence").value = state.convergence;
  $("dilation").value = state.dilation;
  $("feather").value = state.feather;
  $("boost").value = String(state.strength);
  render();
}

function wire() {
  $("win-close").addEventListener("click", () => windowCommand("close").catch(() => window.close()));
  $("win-min").addEventListener("click", () => windowCommand("minimize").catch(() => {}));
  $("win-max").addEventListener("click", () => windowCommand("toggle_maximize").catch(() => {}));
  $("adv-toggle").addEventListener("click", () => {
    state.advanced = !state.advanced;
    renderControls();
    if (state.advanced) $("adv-toggle").scrollIntoView({ block: "start" });
  });
  $("add-videos").addEventListener("click", () => invoke("pick_videos").then(addPaths).catch((err) => toast(err.message)));
  $("add-folder").addEventListener("click", () =>
    invoke("pick_folder")
      .then((path) => path && addPaths([path]))
      .catch((err) => toast(err.message))
  );
  $("add-more").addEventListener("click", () => invoke("pick_videos").then(addPaths).catch((err) => toast(err.message)));
  $("clear-done").addEventListener("click", () => {
    state.items = state.items.filter((item) => item.status !== "done");
    if (!selected()) state.view = "original";
    if (!selected()) state.selected = state.items[0] ? state.items[0].id : null;
    render();
    loadPlayer();
  });
  $("change-output").addEventListener("click", () =>
    invoke("pick_folder")
      .then((path) => {
        if (!path) return;
        state.outputDir = path;
        render();
      })
      .catch((err) => toast(err.message))
  );
  $("preview").addEventListener("click", runPreview);
  $("convert").addEventListener("click", runQueue);
  $("boost").addEventListener("input", () => {
    state.strength = Number($("boost").value);
    $("boost-val").innerHTML = boostText();
    $("boost").style.setProperty("--p", (state.strength - 0.25) / 2.75 * 100 + "%");
    const item = selected();
    if (!item || state.running || !tauriReady()) return;
    if (rendered(item)) item.draftOnly = true;
    if (state.view === "depth") return;
    if (state.view === "original") state.view = "anaglyph";
    if (!$("play").disabled) {
      renderControls();
      updateViewChrome();
    }
    requestDraft(true);
  });
  $("quality").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    state.backend = state.qualities[button.dataset.q];
    $("backend").value = state.backend;
    renderControls();
  });
  $("switcher").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    state.view = button.dataset.view;
    if (state.view === "original" && selected()?.output) selected().useSample = false;
    renderControls();
    loadPlayer();
  });
  $("backend").addEventListener("change", () => {
    state.backend = $("backend").value;
    state.license = licenseFor(state.backend);
    renderControls();
  });
  $("method").addEventListener("change", () => {
    state.method = $("method").value;
    renderControls();
  });
  $("codec").addEventListener("change", () => {
    state.codec = $("codec").value;
    renderControls();
  });
  $("pix").addEventListener("change", () => {
    state.pixFmt = $("pix").value;
    renderControls();
  });
  $("cap").addEventListener("change", () => {
    state.depthCap = $("cap").value;
    renderControls();
  });
  $("layout").addEventListener("change", () => {
    state.layout = $("layout").value;
    render();
  });
  $("convergence").addEventListener("change", () => {
    state.convergence = $("convergence").value.trim() || "auto";
  });
  $("dilation").addEventListener("change", () => {
    state.dilation = Math.max(0, Number($("dilation").value) || 0);
  });
  $("feather").addEventListener("change", () => {
    state.feather = Math.max(0, Number($("feather").value) || 0);
  });
  $("tensorrt").addEventListener("change", () => {
    state.tensorrt = $("tensorrt").value;
    renderControls();
  });
  $("container").addEventListener("change", () => {
    state.container = $("container").value;
    renderControls();
  });
  $("tracks").addEventListener("change", () => {
    state.tracksMode = $("tracks").value;
    renderControls();
  });
  $("upscale").addEventListener("change", () => { $("chip").textContent = outputSize(selected()); });
  $("motion").addEventListener("change", () => {
    $("motion-note").classList.toggle("hidden", $("motion").value !== "60");
  });
  $("play").addEventListener("click", () => {
    const video = $("player");
    if (!video.src) return;
    if (video.paused) video.play();
    else video.pause();
  });
  const video = $("player");
  video.addEventListener("play", () => setPlaying(true));
  video.addEventListener("pause", () => setPlaying(false));
  video.addEventListener("timeupdate", syncScrub);
  video.addEventListener("loadedmetadata", syncScrub);
  video.addEventListener("seeked", () => {
    if (!state.dragging && draftMode(selected())) requestDraft();
  });
  function refreshDraft() {
    const item = selected();
    if (!item || state.running) return;
    if (rendered(item)) item.draftOnly = true;
    if (draftMode(item)) {
      updateViewChrome();
      requestDraft();
    }
  }
  document.querySelector("aside").addEventListener("change", (event) => {
    if (["boost", "convergence", "backend", "cap", "method", "borders"].includes(event.target.id)) refreshDraft();
  });
  $("quality").addEventListener("click", refreshDraft);
  window.addEventListener("resize", () => {
    if (draftMode(selected())) requestDraft();
  });
  $("scrub").addEventListener("pointercancel", () => { state.dragging = false; syncScrub(); });
  $("scrub").addEventListener("pointerdown", () => {
    state.dragging = true;
  });
  $("scrub").addEventListener("input", () => {
    const videoEl = $("player");
    if (!videoEl.duration) return;
    const ratio = Number($("scrub").value) / $("scrub").max;
    if (draftMode(selected())) {
      frameGeneration++;
      clearTimeout(frameTimer);
      pendingFrame = null;
    }
    videoEl.currentTime = ratio * videoEl.duration;
    $("scrub").style.setProperty("--p", ratio * 100 + "%");
    $("time").textContent = clock(videoEl.currentTime) + " / " + clock(videoEl.duration);
  });
  $("scrub").addEventListener("pointerup", () => { state.dragging = false; });
  $("scrub").addEventListener("change", () => {
    state.dragging = false;
    syncScrub();
    if (draftMode(selected())) requestDraft();
  });
  listen("bridge-progress", (event) => {
    const data = event.payload || {};
    if (!activeItem) return;
    activeItem.progress = data.percent;
    activeItem.rate = data.fps;
    activeItem.eta = data.eta_s;
    if (data.elapsed_s != null) activeItem.elapsed = data.elapsed_s;
    if (data.done != null) activeItem.done = data.done;
    if (data.total !== undefined) activeItem.total = data.total;
    if (data.stage != null) activeItem.stage = data.stage;
    if (data.stage?.startsWith("Cadence ")) {
      activeItem.cadence = data.stage;
      if (data.stage.startsWith("Cadence warning")) toast(data.stage);
    }
    updateProgress(activeItem);
  }).catch(() => {});
  listen("files-dropped", (event) => {
    $("drop").classList.remove("hot");
    const paths = event.payload || [];
    addPaths(paths);
  }).catch((err) => toast("Drag and drop unavailable: " + err));
  listen("drag-hover", (event) => {
    $("drop").classList.toggle("hot", Boolean(event.payload));
    document.body.classList.toggle("hot", Boolean(event.payload));
  }).catch(() => {});
}

function demo() {
  const thumb = (color) => {
    const canvas = document.createElement("canvas");
    canvas.width = 168;
    canvas.height = 96;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = color;
    ctx.fillRect(0, 0, 168, 96);
    return canvas.toDataURL("image/jpeg");
  };
  state.outputDir = "output";
  state.gpuName = "RTX 5090";
  state.items = [
    { id: 1, path: "vacation_kyoto_4k.mp4", name: "vacation_kyoto_4k.mp4", width: 3840, height: 2160, fps: 24, duration: 168, thumbUrl: thumb("#245"), status: "converting", progress: 64, rate: 14.2, eta: 42, output: null, preview: null, error: "", busy: true },
    { id: 2, path: "tos_cut_16s.mp4", name: "tos_cut_16s.mp4", width: 1920, height: 1080, fps: 24, duration: 16, thumbUrl: thumb("#456"), status: "done", progress: 100, rate: null, eta: null, output: "out.mp4", preview: null, error: "", busy: false },
    { id: 3, path: "concert_clip_4k.mov", name: "concert_clip_4k.mov", width: 3840, height: 2160, fps: 30, duration: 245, thumbUrl: thumb("#654"), status: "queued", progress: null, rate: null, eta: null, output: null, preview: null, error: "", busy: false },
  ];
  state.selected = 2;
  state.seq = 4;
  render();
}

wire();
paintFields();
render();
if (new URLSearchParams(location.search).has("demo")) {
  demo();
} else if (tauriReady()) {
  bridge({ cmd: "defaults" })
    .then(applyDefaults)
    .catch((err) => toast(err.message));
}

