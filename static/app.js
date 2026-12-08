// Copyright (c) 2026 Prashant Sharma. All rights reserved.
// Licensed under Evaluation License — see LICENSE file.
// This code may not be used, copied, or incorporated into any product
// without written permission from the author.

const transcriptEl = document.querySelector("#transcript");
const booksListEl = document.querySelector("#booksList");
const nonBookListEl = document.querySelector("#nonBookList");
const teamFeedEl = document.querySelector("#teamFeed");
const bookCountEl = document.querySelector("#bookCount");
const totalValueEl = document.querySelector("#totalValue");
const pricingBreakdownEl = document.querySelector("#pricingBreakdown");
const nonBookCountEl = document.querySelector("#nonBookCount");
const roomFloorEl = document.querySelector("#roomFloor");
const pricedCountLabelEl = document.querySelector("#pricedCountLabel");
const libraryValueSummaryEl = document.querySelector("#libraryValueSummary");
const summaryTotalValEl = document.querySelector("#summaryTotalVal");
const summaryCountsEl = document.querySelector("#summaryCounts");
const summaryTopBookEl = document.querySelector("#summaryTopBook");
const scaleStatusEl = document.querySelector("#scaleStatus");
const roomSummaryEl = document.querySelector("#roomSummary");
const scanStatusEl = document.querySelector("#scanStatus");
const callStatusEl = document.querySelector("#callStatus");
const sweepBadgeEl = document.querySelector("#sweepBadge");
const sweepBtn = document.querySelector("#sweepBtn");
const sweepBtnText = document.querySelector("#sweepBtnText");
const taskModeToolbar = document.querySelector("#taskModeToolbar");
const modeBooksBtn = document.querySelector("#modeBooksBtn");
const modeRoomBtn = document.querySelector("#modeRoomBtn");
const sweepDotEl = document.querySelector("#sweepDot");
const sweepPhaseLabelEl = document.querySelector("#sweepPhaseLabel");
const sweepTimerEl = document.querySelector("#sweepTimer");
const hudStatsBadgeEl = document.querySelector("#hudStatsBadge");
const overlayBookCountEl = document.querySelector("#overlayBookCount");
const overlayTotalValueEl = document.querySelector("#overlayTotalValue");
const toastRegionEl = document.querySelector("#toastRegion");
const inventorySidebarEl = document.querySelector("#inventorySidebar");
const mobileInventoryBtn = document.querySelector("#mobileInventoryBtn");
const mobileBookCountEl = document.querySelector("#mobileBookCount");
const closeMobileInventoryBtn = document.querySelector("#closeMobileInventoryBtn");
const sweepCompleteCardEl = document.querySelector("#sweepCompleteCard");
const completeValidationPillEl = document.querySelector("#completeValidationPill");
const completeBookCountEl = document.querySelector("#completeBookCount");
const completeTotalValueEl = document.querySelector("#completeTotalValue");
const completeFloorAreaEl = document.querySelector("#completeFloorArea");
const completeMetaTextEl = document.querySelector("#completeMetaText");
const completeVoiceSummaryEl = document.querySelector("#completeVoiceSummary");
const summaryDownloadBtn = document.querySelector("#summaryDownloadBtn");
const modelLabelEl = document.querySelector("#modelLabel");
const processingIndicatorEl = document.querySelector("#processingIndicator");
const micButton = document.querySelector("#micButton");
const muteButton = document.querySelector("#muteButton");
const cameraButton = document.querySelector("#cameraButton");
const newSweepButton = document.querySelector("#newSweepButton");
const downloadPacketBtn = document.querySelector("#downloadPacketBtn");
const cameraPreview = document.querySelector("#cameraPreview");
const cameraPlaceholder = document.querySelector("#cameraPlaceholder");
const cameraTag = document.querySelector("#cameraTag");
const frameCanvas = document.querySelector("#frameCanvas");
const textForm = document.querySelector("#textForm");
const textInput = document.querySelector("#textInput");
const openSetupBtn = document.querySelector("#openSetupBtn");
const setupDialog = document.querySelector("#setupDialog");
const closeSetupBtn = document.querySelector("#closeSetupBtn");
const apiKeyProbeForm = document.querySelector("#apiKeyProbeForm");
const apiKeyInput = document.querySelector("#apiKeyInput");
const toggleApiKeyBtn = document.querySelector("#toggleApiKeyBtn");
const probeModelsBtn = document.querySelector("#probeModelsBtn");
const probeStatusText = document.querySelector("#probeStatusText");
const liveProbeListEl = document.querySelector("#liveProbeList");
const flashProbeListEl = document.querySelector("#flashProbeList");
const modelOverrideForm = document.querySelector("#modelOverrideForm");
const liveModelSelect = document.querySelector("#liveModelSelect");
const flashModelSelect = document.querySelector("#flashModelSelect");
const workflowModelSelect = document.querySelector("#workflowModelSelect");
const applyModelsBtn = document.querySelector("#applyModelsBtn");
const overrideStatusText = document.querySelector("#overrideStatusText");

const DEFAULT_API_ORIGIN = "http://127.0.0.1:4177";
const API_ORIGIN = window.location.protocol === "file:" ? DEFAULT_API_ORIGIN : window.location.origin;
const WS_ORIGIN = API_ORIGIN.replace(/^http/, "ws");
const FRAME_INTERVAL_MS = 500;
const FRAME_WIDTH = 640;

let liveSocket = null;
let connectionPromise = null;
let generation = 0;
let micPending = false;
let cameraPending = false;
let resetting = false;
let isRecording = false;
let isMuted = false;

let audioContext = null;
let inputProcessor = null;
let inputSource = null;
let audioStream = null;
let cameraStream = null;
let frameTimer = null;
let sweepTimerInterval = null;
let sweepStartedAtMs = null;
let lastSweepPhase = "idle";
let nextPlaybackTime = 0;
const playbackSources = new Set();
const seenBookKeys = new Set();

let sessionId = null;
let state = {
  book_count: 0,
  non_book_count: 0,
  priced_count: 0,
  total_value: 0,
  books: [],
  non_book_items: [],
  room_measurements: {},
  calibration: null,
  sweep_active: false,
  sweep_mode: "bookshelf_sweep",
  sweep_stats: { phase: "idle", sweep_mode: "bookshelf_sweep", elapsed_seconds: 0 },
  sweep_complete_data: null,
  latest_packet: null,
  packet_ready: false,
  live_model: "gemini-3.8-live",
  flash_model: "gemini-3.8-flash",
  workflow_model: "gemini-3.8-flash",
  has_api_key: false,
  available_models: { flash_models: [], live_models: [] },
  model_probe_results: {},
  transcript: [],
  tool_activity: [],
};

const toolLabels = {
  set_sweep_task: "Task mode",
  detect_books_in_frame: "Spine detector",
  calibrate_scale: "Calibration",
  price_library: "Pricing",
  measure_room: "Measurement",
  log_non_book_item: "Item logger",
  generate_claim_packet: "Packet builder",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatMoney(value) {
  const num = Number(value || 0);
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
  }).format(Number.isFinite(num) ? num : 0);
}

function showToast(text) {
  if (!toastRegionEl || setupDialog?.open) return;
  const toast = document.createElement("div");
  toast.className = "toast-pill";
  toast.textContent = text;
  toastRegionEl.appendChild(toast);
  while (toastRegionEl.children.length > 3) {
    toastRegionEl.firstElementChild?.remove();
  }
  window.setTimeout(() => {
    toast.classList.add("toast-leaving");
    window.setTimeout(() => toast.remove(), 220);
  }, 2800);
}

function formatTimer(seconds) {
  const safe = Math.max(0, Math.floor(Number(seconds || 0)));
  const mins = String(Math.floor(safe / 60)).padStart(2, "0");
  const secs = String(safe % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function updateSweepTimerDisplay() {
  if (!sweepTimerEl) return;
  if (sweepStartedAtMs != null) {
    const secs = (Date.now() - sweepStartedAtMs) / 1000;
    sweepTimerEl.textContent = formatTimer(secs);
  } else if (state.sweep_stats?.elapsed_seconds) {
    sweepTimerEl.textContent = formatTimer(state.sweep_stats.elapsed_seconds);
  } else {
    sweepTimerEl.textContent = "00:00";
  }
}

function startLocalSweepTimer(elapsedSeconds = 0) {
  sweepStartedAtMs = Date.now() - Math.max(0, Number(elapsedSeconds || 0)) * 1000;
  updateSweepTimerDisplay();
  if (!sweepTimerInterval) {
    sweepTimerInterval = window.setInterval(updateSweepTimerDisplay, 500);
  }
}

function stopLocalSweepTimer(finalElapsed = null) {
  if (sweepTimerInterval) {
    window.clearInterval(sweepTimerInterval);
    sweepTimerInterval = null;
  }
  sweepStartedAtMs = null;
  if (finalElapsed != null && sweepTimerEl) {
    sweepTimerEl.textContent = formatTimer(finalElapsed);
  } else {
    updateSweepTimerDisplay();
  }
}

function setMobileInventoryOpen(open) {
  if (!inventorySidebarEl) return;
  inventorySidebarEl.classList.toggle("mobile-open", open);
  mobileInventoryBtn?.setAttribute("aria-expanded", String(open));
}

function setStatus(text, tone = "") {
  callStatusEl.textContent = text;
  callStatusEl.className = `status-pill ${tone}`.trim();
}

function setProcessing(active) {
  processingIndicatorEl.hidden = !active;
}

function setState(patch) {
  state = { ...state, ...patch };
  render();
}

function render() {
  renderMetrics();
  renderBooks();
  renderNonBooks();
  renderTranscript();
  renderTeam();
  renderModelSummary();
  renderSetupPanel();
  renderSweepControls();
  downloadPacketBtn.disabled = !state.packet_ready || !sessionId;
  const scanning = Boolean(state.sweep_active);
  sweepBadgeEl.textContent = scanning ? "Scanning..." : (state.sweep_stats?.phase === "complete" ? "Complete" : "Ready");
  sweepBadgeEl.className = `status-pill ${scanning ? "info" : "neutral"}`.trim();
  if (scanStatusEl) {
    scanStatusEl.textContent = scanning ? "Scanning..." : "Ready";
    scanStatusEl.className = `status-pill ${scanning ? "info" : "neutral"}`.trim();
  }
}

function renderSweepControls() {
  const stats = state.sweep_stats || {};
  const phase = stats.phase || (state.sweep_active ? "sweeping" : "idle");
  lastSweepPhase = phase;

  const bookCount = state.book_count ?? (state.books || []).length;
  const totalVal = Number(state.total_value || 0);

  if (mobileBookCountEl) {
    mobileBookCountEl.textContent = String(bookCount);
  }
  if (overlayBookCountEl) {
    overlayBookCountEl.textContent = String(bookCount);
  }
  if (hudStatsBadgeEl) {
    hudStatsBadgeEl.hidden = !cameraStream && bookCount === 0 && totalVal <= 0;
  }
  if (overlayTotalValueEl) {
    overlayTotalValueEl.hidden = totalVal <= 0;
    overlayTotalValueEl.textContent = formatMoney(totalVal);
  }

  const activeMode = stats.sweep_mode || state.sweep_mode || "bookshelf_sweep";
  const isRoomMode = activeMode === "room_measurement";
  if (modeBooksBtn) modeBooksBtn.setAttribute("aria-pressed", String(!isRoomMode));
  if (modeRoomBtn) modeRoomBtn.setAttribute("aria-pressed", String(isRoomMode));

  if (sweepDotEl) {
    sweepDotEl.className = `sweep-dot ${phase}`;
  }
  if (sweepPhaseLabelEl) {
    const modeTag = isRoomMode ? "Room" : "Bookshelf";
    const labels = {
      idle: `Ready · ${modeTag}`,
      greeting: "Greeting",
      calibrating: "Calibrating",
      sweeping: isRoomMode ? "Measuring Room" : "Sweeping Books",
      processing: isRoomMode ? "Calculating Room" : "Pricing & Measuring",
      complete: "Complete",
      error: "Attention",
    };
    sweepPhaseLabelEl.textContent = labels[phase] || `Ready · ${modeTag}`;
  }

  if (phase === "sweeping") {
    if (sweepStartedAtMs == null) {
      startLocalSweepTimer(stats.elapsed_seconds || 0);
    }
  } else {
    stopLocalSweepTimer(stats.elapsed_seconds);
  }

  if (sweepBtn && sweepBtnText) {
    if (phase === "sweeping") {
      sweepBtn.disabled = false;
      sweepBtn.className = "sweep-action-btn sweep-active";
      sweepBtnText.textContent = "Stop Sweep";
    } else if (phase === "processing") {
      sweepBtn.disabled = true;
      sweepBtn.className = "sweep-action-btn sweep-processing";
      sweepBtnText.textContent = "Processing...";
    } else if (phase === "complete") {
      sweepBtn.disabled = false;
      sweepBtn.className = "sweep-action-btn sweep-idle";
      sweepBtnText.textContent = isRoomMode ? "Resume Room Scan" : "Resume Sweep";
    } else {
      sweepBtn.disabled = false;
      sweepBtn.className = "sweep-action-btn sweep-idle";
      sweepBtnText.textContent = isRoomMode ? "Begin Room Scan" : "Begin Shelf Sweep";
    }
  }

  const completeData = state.sweep_complete_data;
  if (sweepCompleteCardEl) {
    if (completeData && phase === "complete") {
      sweepCompleteCardEl.hidden = false;
      if (completeBookCountEl) completeBookCountEl.textContent = String(completeData.total_books ?? bookCount);
      if (completeTotalValueEl) completeTotalValueEl.textContent = formatMoney(completeData.total_value ?? totalVal);
      if (completeFloorAreaEl) {
        completeFloorAreaEl.textContent =
          completeData.floor_area_m2 != null ? `${Number(completeData.floor_area_m2).toFixed(1)} m²` : "—";
      }
      if (completeMetaTextEl) {
        const parts = [];
        if (completeData.books_api_priced || completeData.books_estimated) {
          parts.push(`${completeData.books_api_priced || 0} API priced · ${completeData.books_estimated || 0} estimated`);
        }
        if (completeData.total_non_book_items > 0) {
          parts.push(`${completeData.total_non_book_items} non-book (${formatMoney(completeData.total_non_book_value_usd || 0)})`);
        }
        if (completeData.most_expensive?.title) {
          parts.push(`Top: ${completeData.most_expensive.title} (${formatMoney(completeData.most_expensive.price)})`);
        }
        completeMetaTextEl.textContent = parts.join(" · ");
      }
      if (completeValidationPillEl) {
        const errs = Number(completeData.validation_errors || 0);
        const warns = Number(completeData.validation_warnings || 0);
        if (errs > 0) {
          completeValidationPillEl.textContent = `${errs} error${errs > 1 ? "s" : ""}`;
          completeValidationPillEl.className = "status-pill danger";
        } else if (warns > 0) {
          completeValidationPillEl.textContent = `${warns} note${warns > 1 ? "s" : ""}`;
          completeValidationPillEl.className = "status-pill warning";
        } else {
          completeValidationPillEl.textContent = "Validated";
          completeValidationPillEl.className = "status-pill";
        }
      }
      if (completeVoiceSummaryEl) {
        if (completeData.voice_summary) {
          completeVoiceSummaryEl.hidden = false;
          completeVoiceSummaryEl.textContent = completeData.voice_summary;
        } else {
          completeVoiceSummaryEl.hidden = true;
        }
      }
      if (summaryDownloadBtn) {
        summaryDownloadBtn.hidden = !state.packet_ready && !state.latest_packet;
      }
    } else {
      sweepCompleteCardEl.hidden = true;
    }
  }
}

function renderModelSummary() {
  const live = state.live_model || "gemini-3.8-live";
  const flash = state.flash_model || "gemini-3.8-flash";
  modelLabelEl.textContent = `Live: ${live} · Vision: ${flash}`;
}

function populateSelect(selectEl, options, selectedValue) {
  if (!selectEl) return;
  const list = [...new Set([...(options || []), selectedValue].filter(Boolean))];
  const existingValues = [...selectEl.options].map((o) => o.value).join("|");
  const nextValues = list.join("|");
  if (existingValues !== nextValues) {
    selectEl.innerHTML = list
      .map((modelId) => `<option value="${escapeHtml(modelId)}">${escapeHtml(modelId)}</option>`)
      .join("");
  }
  if (selectedValue && selectEl.value !== selectedValue) {
    selectEl.value = selectedValue;
  }
}

function renderProbeList(listEl, results, activeModel) {
  if (!listEl) return;
  if (!results || !results.length) {
    listEl.innerHTML = '<li class="empty-item">Not tested yet.</li>';
    return;
  }
  listEl.innerHTML = results
    .map((entry) => {
      const ok = Boolean(entry.ok);
      const isSelected = entry.model === activeModel;
      const badgeText = ok ? `OK · ${entry.latency_ms}ms` : "Unavailable";
      const titleAttr = entry.error ? ` title="${escapeHtml(entry.error)}"` : "";
      return `
        <li class="probe-row"${titleAttr}>
          <span class="probe-model-name">${escapeHtml(entry.model)}${isSelected ? " (active)" : ""}</span>
          <span class="probe-badge ${ok ? "ok" : "fail"}">${escapeHtml(badgeText)}</span>
        </li>`;
    })
    .join("");
}

function renderSetupPanel() {
  const available = state.available_models || {};
  populateSelect(liveModelSelect, available.live_models, state.live_model);
  populateSelect(flashModelSelect, available.flash_models, state.flash_model);
  populateSelect(workflowModelSelect, available.flash_models, state.workflow_model);

  const probe = state.model_probe_results || {};
  renderProbeList(liveProbeListEl, probe.live, state.live_model);
  renderProbeList(flashProbeListEl, probe.flash, state.flash_model);
}

function renderMetrics() {
  bookCountEl.textContent = String(state.book_count ?? (state.books || []).length);
  nonBookCountEl.textContent = String(state.non_book_count ?? (state.non_book_items || []).length);
  totalValueEl.textContent = formatMoney(state.total_value);
  const books = state.books || [];
  const pricedBooks = books.filter((b) => b.replacement_value != null);
  const priced = state.priced_count ?? pricedBooks.length;
  pricedCountLabelEl.textContent = `${priced} priced`;

  const summary = state.pricing_summary || {};
  const apiCount = summary.books_api_priced ?? pricedBooks.filter((b) => b.price_source === "google_books" || b.price_source === "open_library").length;
  const estCount = summary.books_estimated ?? pricedBooks.filter((b) => b.price_source === "estimated").length;
  if (pricingBreakdownEl) {
    if (priced > 0) {
      pricingBreakdownEl.textContent = `${priced} books · ${apiCount} API · ${estCount} est.`;
    } else if (books.length > 0) {
      pricingBreakdownEl.textContent = `${books.length} pending pricing`;
    } else {
      pricingBreakdownEl.textContent = "Pending pricing";
    }
  }

  if (libraryValueSummaryEl) {
    if (priced > 0) {
      libraryValueSummaryEl.hidden = false;
      const booksTotal = summary.books_total_value ?? pricedBooks.reduce((acc, b) => acc + Number(b.replacement_value || 0), 0);
      if (summaryTotalValEl) summaryTotalValEl.textContent = formatMoney(booksTotal);
      if (summaryCountsEl) summaryCountsEl.textContent = `${priced} priced (${apiCount} DB · ${estCount} est.)`;
      const top = summary.most_expensive || pricedBooks.reduce((best, b) => (!best || Number(b.replacement_value || 0) > Number(best.price || 0) ? { title: b.title, price: b.replacement_value } : best), null);
      if (summaryTopBookEl) {
        summaryTopBookEl.textContent = top && top.title ? `Highest: ${top.title} (${formatMoney(top.price)})` : "";
      }
    } else {
      libraryValueSummaryEl.hidden = true;
    }
  }

  const room = state.room_measurements || {};
  const floor = room.floor_area_m2;
  const wall = room.wall_area_m2;
  roomFloorEl.textContent = floor != null ? `${Number(floor).toFixed(1)} m²` : "—";

  if (roomSummaryEl) {
    if (floor != null && wall != null) {
      roomSummaryEl.textContent = `Room: ~${Number(floor).toFixed(1)} m² floor, ~${Number(wall).toFixed(1)} m² walls`;
    } else if (floor != null) {
      roomSummaryEl.textContent = `Room: ~${Number(floor).toFixed(1)} m² floor`;
    } else {
      roomSummaryEl.textContent = "Room: pending sweep measurement";
    }
  }

  if (scaleStatusEl) {
    const cal = state.calibration;
    const method = cal?.method || room.calibration_method;
    if (method) {
      const label = String(method).replaceAll("_", " ");
      scaleStatusEl.textContent = `Scale: calibrated via ${label} ✓`;
      scaleStatusEl.className = "status-pill";
    } else {
      scaleStatusEl.textContent = "Scale: not yet calibrated";
      scaleStatusEl.className = "status-pill neutral";
    }
  }
}

function renderBooks() {
  const books = state.books || [];
  if (!books.length) {
    booksListEl.innerHTML =
      '<li class="empty-item">No books detected yet. Pan slowly across your shelves with the camera on.</li>';
    return;
  }
  booksListEl.innerHTML = books
    .map((book, idx) => {
      const key = book.book_id || `${book.title || ""}::${book.author || ""}::${idx}`;
      const isNew = !seenBookKeys.has(key);
      seenBookKeys.add(key);
      const author = book.author ? `by ${escapeHtml(book.author)}` : "Author unknown";
      const dims =
        book.spine_height_cm != null && book.spine_width_cm != null
          ? `${Number(book.spine_height_cm).toFixed(1)} × ${Number(book.spine_width_cm).toFixed(1)} cm`
          : "Dimensions pending";
      const timesSeen = Number(book.times_seen || 1);
      const seenLabel = `${timesSeen}× seen`;
      let priceBadge = '<span class="item-price pending">Pricing...</span>';
      if (book.replacement_value != null) {
        const src = book.price_source || "unknown";
        const isEst = src === "estimated";
        const srcLabel = src.replaceAll("_", " ");
        const tooltip = `Source: ${srcLabel}${book.isbn ? ` | ISBN: ${book.isbn}` : ""}`;
        const priceClass = isEst ? "item-price estimated" : "item-price api";
        const prefix = isEst ? "~" : "";
        priceBadge = `<span class="${priceClass}" title="${escapeHtml(tooltip)}">${prefix}${escapeHtml(formatMoney(book.replacement_value))}</span>`;
      }
      return `
        <li class="inventory-item ${isNew ? "book-new" : ""}">
          <div class="item-main">
            <span class="item-title">${escapeHtml(book.title || "Untitled book")}</span>
            <span class="item-sub">${author} · <span class="dims-text">${escapeHtml(dims)}</span></span>
          </div>
          <div class="item-badges">
            <span class="seen-badge">${escapeHtml(seenLabel)}</span>
            ${priceBadge}
          </div>
        </li>`;
    })
    .join("");
}

function renderNonBooks() {
  const items = state.non_book_items || [];
  if (!items.length) {
    nonBookListEl.innerHTML = '<li class="empty-item">No non-book items logged yet.</li>';
    return;
  }
  nonBookListEl.innerHTML = items
    .map((item) => {
      const est = item.estimated_value != null ? formatMoney(item.estimated_value) : "Est. pending";
      const loc = item.location_description ? ` · ${escapeHtml(item.location_description)}` : "";
      const sub = item.sub_type && item.sub_type !== "default" ? ` (${escapeHtml(item.sub_type.replaceAll("_", " "))})` : "";
      return `
        <li class="inventory-item">
          <div class="item-main">
            <span class="item-title">${escapeHtml(item.description || item.category)}</span>
            <span class="item-sub"><span class="nonbook-category-badge">${escapeHtml(item.category || "decorative")}${sub}</span> · ${escapeHtml(item.source || "verbal")}${loc}</span>
          </div>
          <span class="item-price">${escapeHtml(est)}</span>
        </li>`;
    })
    .join("");
}

function renderTranscript() {
  const turns = state.transcript || [];
  transcriptEl.innerHTML = turns
    .map((turn) => {
      const isAgent = turn.speaker === "Agent";
      const isSystem = turn.speaker === "System";
      const cls = isAgent ? "agent" : isSystem ? "system" : "user";
      const who = isAgent ? "AI" : isSystem ? "!" : "You";
      return `<article class="turn ${cls}"><span class="who">${who}</span><p>${escapeHtml(turn.text)}</p></article>`;
    })
    .join("");
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
}

function renderTeam() {
  const activity = [...(state.tool_activity || [])].slice(-6).reverse();
  if (!activity.length) {
    teamFeedEl.innerHTML =
      '<li class="empty-item">Spine detection, pricing, and measurement calls appear here.</li>';
    return;
  }
  teamFeedEl.innerHTML = activity
    .map((item) => {
      const phase = item.phase || "running";
      const label = toolLabels[item.name] || item.name;
      const meta =
        phase === "running"
          ? "running"
          : item.duration_ms != null
          ? `${item.duration_ms} ms`
          : phase;
      return `
        <li>
          <span class="team-left">
            <span class="team-dot ${escapeHtml(phase)}"></span>
            <span><span class="team-name">${escapeHtml(label)}</span> · ${escapeHtml(item.headline || "")}</span>
          </span>
          <span class="team-meta">${escapeHtml(meta)}</span>
        </li>`;
    })
    .join("");
}

function appendSystem(text) {
  setState({
    transcript: [...(state.transcript || []), { id: crypto.randomUUID(), speaker: "System", text }],
  });
}

function upsertStreamingTurn(speaker, text, final = false, id = crypto.randomUUID()) {
  if (!String(text || "").trim()) return;
  const transcript = [...(state.transcript || [])];
  const index = transcript.findIndex((turn) => turn.id === id);
  const turn = { id, speaker, text, streaming: !final };
  if (index >= 0) transcript[index] = turn;
  else transcript.push(turn);
  setState({ transcript });
}

function applyToolEvent(message) {
  const { type: _type, ...entry } = message;
  const others = (state.tool_activity || []).filter((item) => item.id !== entry.id);
  setState({ tool_activity: [...others, entry] });
}

function handleInventoryUpdate(message) {
  const data = message.data || {};
  const books = message.books ?? data.books ?? [];
  const bookCount = message.book_count ?? data.total_count ?? books.length;
  const totalValue = message.total_value ?? data.total_value ?? 0;
  const newTitles = message.new_titles ?? data.new_titles ?? [];
  if (Array.isArray(newTitles) && newTitles.length) {
    showToast(`Spotted: ${newTitles[newTitles.length - 1]}`);
  }
  setState({
    book_count: bookCount,
    non_book_count: message.non_book_count ?? (state.non_book_items || []).length,
    priced_count: message.priced_count ?? 0,
    total_value: totalValue,
    pricing_summary: message.pricing_summary ?? data.pricing_summary ?? state.pricing_summary,
    books,
    non_book_items: message.non_book_items ?? state.non_book_items ?? [],
    room_measurements: message.room_measurements ?? state.room_measurements ?? {},
    calibration: message.calibration !== undefined ? message.calibration : state.calibration,
    sweep_active: message.sweep_active !== undefined ? Boolean(message.sweep_active) : state.sweep_active,
    sweep_stats: message.sweep_stats ?? state.sweep_stats,
    packet_ready: message.packet_ready !== undefined ? Boolean(message.packet_ready) : state.packet_ready,
  });
}

async function api(path, options = {}) {
  const response = await fetch(`${API_ORIGIN}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Request failed with status ${response.status}`);
  }
  return payload;
}

function stopPlayback() {
  for (const source of playbackSources) {
    try {
      source.stop();
    } catch (_) {}
  }
  playbackSources.clear();
  nextPlaybackTime = audioContext?.currentTime || 0;
}

function disconnectLive() {
  generation += 1;
  const socket = liveSocket;
  liveSocket = null;
  connectionPromise = null;
  stopLiveVoice(false);
  stopCamera();
  stopPlayback();
  if (socket) socket.close();
  setProcessing(false);
}

async function createSession(resume = false) {
  if (resetting) return;
  resetting = true;
  newSweepButton.disabled = true;
  const previous = sessionId || sessionStorage.getItem("librarySessionId");
  disconnectLive();
  const epoch = generation;
  seenBookKeys.clear();
  setStatus("Connecting", "neutral");
  sessionId = null;

  try {
    let payload;
    if (resume && previous) {
      try {
        payload = await api(`/api/sessions/${previous}`);
      } catch (_) {
        sessionStorage.removeItem("librarySessionId");
      }
    } else if (previous) {
      await api(`/api/sessions/${previous}`, { method: "DELETE" }).catch(() => {});
    }
    payload = payload || (await api("/api/sessions", { method: "POST" }));
    if (epoch !== generation) return;
    sessionId = payload.session_id;
    sessionStorage.setItem("librarySessionId", sessionId);
    setState(payload.state || {});
    setStatus(
      payload.has_api_key ? "Ready" : "API key required",
      payload.has_api_key ? "" : "danger"
    );
    if (!payload.has_api_key) {
      probeStatusText.textContent = "Enter your Gemini API key to test and enable models.";
      if (typeof setupDialog?.showModal === "function" && !setupDialog.open) {
        setupDialog.showModal();
      }
    } else if (!payload.state?.model_probe_results?.tested_at) {
      runModelProbe("", { silent: true });
    }
  } catch (error) {
    setStatus("Backend unavailable", "danger");
    appendSystem(error.message);
  } finally {
    resetting = false;
    newSweepButton.disabled = false;
  }
}

function connectLive() {
  if (connectionPromise) return connectionPromise;
  if (!sessionId || resetting) {
    return Promise.reject(new Error("Wait for the session to initialize."));
  }
  const epoch = generation;
  const socket = new WebSocket(`${WS_ORIGIN}/ws/live?session_id=${encodeURIComponent(sessionId)}`);
  liveSocket = socket;

  connectionPromise = new Promise((resolve, reject) => {
    let ready = false;
    const timeout = setTimeout(() => {
      reject(new Error("Live connection timed out."));
      socket.close();
    }, 20000);
    const current = () => epoch === generation && liveSocket === socket;

    socket.onmessage = (event) => {
      if (!current()) return;
      const message = JSON.parse(event.data);
      if (message.session_id !== sessionId) return;

      if (message.type === "ready") {
        ready = true;
        clearTimeout(timeout);
        setStatus("Connected", "");
        resolve();
      } else if (message.type === "session") {
        setState({
          live_model: message.model || state.live_model,
          flash_model: message.flash_model || state.flash_model,
          workflow_model: message.workflow_model || state.workflow_model,
        });
      } else if (message.type === "processing") {
        setProcessing(Boolean(message.active));
      } else if (message.type === "transcript") {
        upsertStreamingTurn(message.speaker, message.text, message.final, message.id);
      } else if (message.type === "tool") {
        applyToolEvent(message);
      } else if (message.type === "inventory_update") {
        handleInventoryUpdate(message);
      } else if (message.type === "sweep_mode") {
        const nextMode = message.mode || "bookshelf_sweep";
        setState({
          sweep_mode: nextMode,
          sweep_stats: { ...(state.sweep_stats || {}), sweep_mode: nextMode },
        });
      } else if (message.type === "sweep_stats") {
        const stats = message.data || {};
        setState({
          sweep_mode: stats.sweep_mode || state.sweep_mode,
          sweep_stats: stats,
          sweep_active: stats.phase === "sweeping",
          book_count: stats.unique_books ?? state.book_count,
          total_value: stats.total_value > 0 ? stats.total_value : state.total_value,
        });
      } else if (message.type === "sweep_complete") {
        const data = message.data || {};
        showToast(`Sweep complete: ${data.total_books || 0} books (${formatMoney(data.total_value || 0)})`);
        setState({
          sweep_active: false,
          sweep_stats: data.stats || { ...(state.sweep_stats || {}), phase: "complete" },
          sweep_complete_data: data,
          packet_ready: data.packet_ready !== undefined ? Boolean(data.packet_ready) : state.packet_ready,
          total_value: data.total_value ?? state.total_value,
        });
      } else if (message.type === "claim_packet_ready") {
        const data = message.data || {};
        const packet = data.packet || state.latest_packet;
        showToast("Claim packet ready to download");
        setState({
          latest_packet: packet || null,
          claim_packet: packet || state.claim_packet,
          packet_ready: true,
          sweep_complete_data: state.sweep_complete_data
            ? {
                ...state.sweep_complete_data,
                voice_summary: data.voice_summary || state.sweep_complete_data.voice_summary,
                packet_ready: true,
              }
            : state.sweep_complete_data,
        });
      } else if (message.type === "pricing_update") {
        const data = message.data || {};
        const priceEntries = Array.isArray(data.prices) ? data.prices : [];
        const byId = new Map(priceEntries.map((p) => [p.book_id, p]));
        const mergedBooks = (state.books || []).map((book) => {
          const p = byId.get(book.book_id);
          if (!p) return book;
          return {
            ...book,
            replacement_value: p.price,
            currency: p.currency || "USD",
            price_source: p.source,
            price_source_url: p.source_url,
            isbn: p.isbn || book.isbn,
            price_retrieved_at: p.retrieved_at,
            price_confidence: p.confidence,
          };
        });
        setState({
          total_value: data.total_value ?? state.total_value,
          priced_count: data.books_priced ?? state.priced_count,
          pricing_summary: {
            total_value: data.total_value ?? 0,
            books_total_value: data.books_total_value ?? data.total_value ?? 0,
            books_priced: data.books_priced ?? 0,
            books_api_priced: data.books_api_priced ?? 0,
            books_estimated: data.books_estimated ?? 0,
            avg_price: data.avg_price ?? 0,
            most_expensive: data.most_expensive || null,
            least_expensive: data.least_expensive || null,
          },
          books: mergedBooks,
        });
      } else if (message.type === "measurement_update") {
        const data = message.data || {};
        const nextRoom = data.room
          ? {
              ...(state.room_measurements || {}),
              ...data.room,
              calibration_method: data.calibration?.method || state.room_measurements?.calibration_method,
            }
          : state.room_measurements;
        const nextComplete =
          state.sweep_complete_data && data.room?.floor_area_m2 != null
            ? {
                ...state.sweep_complete_data,
                floor_area_m2: data.room.floor_area_m2,
                wall_area_m2: data.room.wall_area_m2 ?? state.sweep_complete_data.wall_area_m2,
              }
            : state.sweep_complete_data;
        setState({
          calibration: data.calibration !== undefined ? data.calibration : state.calibration,
          room_measurements: nextRoom,
          sweep_complete_data: nextComplete,
        });
      } else if (message.type === "state") {
        setState(message.state || {});
      } else if (message.type === "audio") {
        playPcm24(message.data);
      } else if (message.type === "interrupted") {
        stopPlayback();
      } else if (message.type === "error") {
        setProcessing(false);
        appendSystem(message.message);
        if (!ready) {
          reject(new Error(message.message));
          socket.close();
        }
      }
    };

    socket.onerror = () => {
      clearTimeout(timeout);
      reject(new Error("Live WebSocket connection failed."));
      socket.close();
    };

    socket.onclose = () => {
      clearTimeout(timeout);
      if (!ready) reject(new Error("Live connection ended before it was ready."));
      if (!current()) return;
      liveSocket = null;
      connectionPromise = null;
      stopLiveVoice(false);
      stopCamera();
      stopPlayback();
      setProcessing(false);
      setStatus("Disconnected", "warning");
    };
  });
  return connectionPromise;
}

async function unlockAudio() {
  if (window.AudioContext) {
    audioContext = audioContext || new AudioContext();
    await audioContext.resume();
  }
}

async function sendTextTurn(text) {
  const epoch = generation;
  try {
    stopPlayback();
    await unlockAudio();
    await connectLive();
    if (epoch !== generation) return;
    const id = crypto.randomUUID();
    liveSocket.send(JSON.stringify({ type: "text", text, id }));
    upsertStreamingTurn("Policyholder", text, true, id);
  } catch (error) {
    if (epoch !== generation) return;
    textInput.value = text;
    appendSystem(`${error.message} Try sending again.`);
  }
}

async function startLiveVoice() {
  if (micPending || isRecording) return;
  const epoch = generation;
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
    appendSystem("Microphone audio is unavailable in this browser. Use text input below.");
    return;
  }
  try {
    micPending = true;
    await unlockAudio();
    await connectLive();
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    if (epoch !== generation || !liveSocket || liveSocket.readyState !== WebSocket.OPEN) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    audioStream = stream;
    audioContext = audioContext || new AudioContext();
    await audioContext.resume();
    inputSource = audioContext.createMediaStreamSource(audioStream);
    inputProcessor = audioContext.createScriptProcessor(4096, 1, 1);
    inputProcessor.onaudioprocess = (event) => {
      event.outputBuffer.getChannelData(0).fill(0);
      if (isMuted || !liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
      const pcm16 = resampleToPcm16(
        event.inputBuffer.getChannelData(0),
        audioContext.sampleRate,
        16000
      );
      liveSocket.send(JSON.stringify({ type: "audio", data: arrayBufferToBase64(pcm16.buffer) }));
    };
    inputSource.connect(inputProcessor);
    inputProcessor.connect(audioContext.destination);
    isRecording = true;
    isMuted = false;
    micButton.classList.add("active");
    micButton.setAttribute("aria-pressed", "true");
    micButton.querySelector(".control-label").textContent = "Listening";
    muteButton.disabled = false;
    muteButton.classList.remove("muted");
    muteButton.setAttribute("aria-pressed", "false");
    muteButton.querySelector(".control-label").textContent = "Mute";
    setStatus("Listening", "");
  } catch (error) {
    appendSystem(`Voice failed: ${error.message}`);
    stopLiveVoice(false);
  } finally {
    micPending = false;
  }
}

function stopLiveVoice(closeSocket = true) {
  isRecording = false;
  isMuted = false;
  micButton.classList.remove("active");
  micButton.setAttribute("aria-pressed", "false");
  micButton.querySelector(".control-label").textContent = "Talk";
  muteButton.disabled = true;
  muteButton.classList.remove("muted");
  muteButton.setAttribute("aria-pressed", "false");
  muteButton.querySelector(".control-label").textContent = "Mute";
  inputProcessor?.disconnect();
  inputSource?.disconnect();
  audioStream?.getTracks().forEach((track) => track.stop());
  inputProcessor = null;
  inputSource = null;
  audioStream = null;
  if (closeSocket) {
    disconnectLive();
    setStatus("Paused", "neutral");
  }
}

function toggleMute() {
  if (!isRecording) return;
  isMuted = !isMuted;
  muteButton.classList.toggle("muted", isMuted);
  muteButton.setAttribute("aria-pressed", String(isMuted));
  muteButton.querySelector(".control-label").textContent = isMuted ? "Unmute" : "Mute";
  setStatus(isMuted ? "Muted" : "Listening", isMuted ? "warning" : "");
}

async function startCamera() {
  if (cameraPending || cameraStream) return;
  const epoch = generation;
  if (!navigator.mediaDevices?.getUserMedia) {
    appendSystem("Camera access is unavailable in this browser.");
    return;
  }
  try {
    cameraPending = true;
    await unlockAudio();
    await connectLive();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
    });
    if (epoch !== generation || !liveSocket || liveSocket.readyState !== WebSocket.OPEN) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    cameraStream = stream;
    stream.getVideoTracks().forEach((track) =>
      track.addEventListener("ended", stopCamera, { once: true })
    );
    liveSocket.send(JSON.stringify({ type: "camera_state", enabled: true }));
    cameraPreview.srcObject = cameraStream;
    cameraPlaceholder.hidden = true;
    cameraTag.hidden = false;
    cameraButton.classList.add("active");
    cameraButton.setAttribute("aria-pressed", "true");
    cameraButton.querySelector(".control-label").textContent = "Stop cam";
    frameTimer = window.setInterval(sendFrame, FRAME_INTERVAL_MS);
    if (!isRecording) setStatus("Camera active", "");
  } catch (error) {
    appendSystem(`Camera failed: ${error.message}`);
    stopCamera();
  } finally {
    cameraPending = false;
  }
}

function stopCamera() {
  const wasOn = Boolean(cameraStream);
  if (frameTimer) window.clearInterval(frameTimer);
  frameTimer = null;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  cameraPreview.srcObject = null;
  cameraPlaceholder.hidden = false;
  cameraTag.hidden = true;
  cameraButton.classList.remove("active");
  cameraButton.setAttribute("aria-pressed", "false");
  cameraButton.querySelector(".control-label").textContent = "Camera";
  if (wasOn && liveSocket?.readyState === WebSocket.OPEN) {
    liveSocket.send(JSON.stringify({ type: "camera_state", enabled: false }));
  }
}

function sendFrame() {
  if (!cameraStream || !liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
  if (!cameraPreview.videoWidth) return;
  const scale = FRAME_WIDTH / cameraPreview.videoWidth;
  frameCanvas.width = FRAME_WIDTH;
  frameCanvas.height = Math.round(cameraPreview.videoHeight * scale);
  const ctx = frameCanvas.getContext("2d");
  ctx.drawImage(cameraPreview, 0, 0, frameCanvas.width, frameCanvas.height);
  const dataUrl = frameCanvas.toDataURL("image/jpeg", 0.65);
  liveSocket.send(JSON.stringify({ type: "video", data: dataUrl.split(",")[1] }));
}

function resampleToPcm16(input, inputRate, outputRate) {
  const ratio = inputRate / outputRate;
  const outputLength = Math.floor(input.length / ratio);
  const pcm = new Int16Array(outputLength);
  for (let i = 0; i < outputLength; i += 1) {
    const index = i * ratio;
    const before = Math.floor(index);
    const after = Math.min(before + 1, input.length - 1);
    const weight = index - before;
    const sample = Math.max(
      -1,
      Math.min(1, input[before] * (1 - weight) + input[after] * weight)
    );
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  return pcm;
}

function arrayBufferToBase64(buffer) {
  let binary = "";
  const bytes = new Uint8Array(buffer);
  for (let i = 0; i < bytes.byteLength; i += 1) binary += String.fromCharCode(bytes[i]);
  return btoa(binary);
}

function playPcm24(base64) {
  audioContext = audioContext || new AudioContext();
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  const pcm = new Int16Array(bytes.buffer);
  const audioBuffer = audioContext.createBuffer(1, pcm.length, 24000);
  const channel = audioBuffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;
  const source = audioContext.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(audioContext.destination);
  const startAt = Math.max(audioContext.currentTime, nextPlaybackTime);
  playbackSources.add(source);
  source.onended = () => playbackSources.delete(source);
  source.start(startAt);
  nextPlaybackTime = startAt + audioBuffer.duration;
}

async function runModelProbe(apiKeyValue = "", { silent = false } = {}) {
  if (!sessionId) {
    await createSession(false);
    if (!sessionId) return;
  }
  probeModelsBtn.disabled = true;
  if (!silent) {
    probeStatusText.textContent = "Testing Live and Flash models...";
  }
  try {
    let payload;
    try {
      payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}/probe`, {
        method: "POST",
        body: JSON.stringify({
          api_key: apiKeyValue.trim() || null,
          probe_flash: true,
          probe_live: true,
        }),
      });
    } catch (firstError) {
      if (/not found|expired|404|410/i.test(firstError.message || "")) {
        await createSession(false);
        if (!sessionId) throw firstError;
        payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}/probe`, {
          method: "POST",
          body: JSON.stringify({
            api_key: apiKeyValue.trim() || null,
            probe_flash: true,
            probe_live: true,
          }),
        });
      } else {
        throw firstError;
      }
    }
    setState(payload.state || {});
    setStatus(payload.has_api_key ? "Ready" : "API key required", payload.has_api_key ? "" : "danger");
    const workingFlash = payload.probe?.working_flash?.length || 0;
    const workingLive = payload.probe?.working_live?.length || 0;
    probeStatusText.textContent =
      `Tested models: ${workingLive} Live OK, ${workingFlash} Vision/OCR OK. ` +
      `Active: ${payload.selected.live_model} / ${payload.selected.flash_model}`;
    if (apiKeyValue.trim()) {
      apiKeyInput.value = "";
    }
  } catch (error) {
    probeStatusText.textContent = error.message;
    if (!silent) {
      appendSystem(`Model test failed: ${error.message}`);
    }
  } finally {
    probeModelsBtn.disabled = false;
  }
}

async function applyManualModelOverride() {
  if (!sessionId) return;
  applyModelsBtn.disabled = true;
  overrideStatusText.textContent = "Applying selection...";
  try {
    const payload = await api(`/api/sessions/${encodeURIComponent(sessionId)}/models`, {
      method: "POST",
      body: JSON.stringify({
        api_key: apiKeyInput.value.trim() || null,
        live_model: liveModelSelect.value || null,
        flash_model: flashModelSelect.value || null,
        workflow_model: workflowModelSelect.value || null,
      }),
    });
    setState(payload.state || {});
    setStatus(payload.has_api_key ? "Ready" : "API key required", payload.has_api_key ? "" : "danger");
    overrideStatusText.textContent = payload.reconnect_needed
      ? `Updated. Reconnect live call to use ${payload.selected.live_model}.`
      : `Active models updated for this session.`;
    if (apiKeyInput.value.trim()) {
      apiKeyInput.value = "";
    }
  } catch (error) {
    overrideStatusText.textContent = error.message;
  } finally {
    applyModelsBtn.disabled = false;
  }
}

async function toggleSweep() {
  try {
    await unlockAudio();
    await connectLive();
    const isSweeping = (state.sweep_stats?.phase === "sweeping") || Boolean(state.sweep_active);
    if (!isSweeping) {
      if (!cameraStream && navigator.mediaDevices?.getUserMedia) {
        await startCamera();
      }
      if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
      const mode = state.sweep_mode || "bookshelf_sweep";
      liveSocket.send(JSON.stringify({ type: "control", action: "start_sweep", mode }));
      startLocalSweepTimer(0);
      setState({
        sweep_active: true,
        sweep_mode: mode,
        sweep_complete_data: null,
        sweep_stats: { ...(state.sweep_stats || {}), phase: "sweeping", sweep_mode: mode, elapsed_seconds: 0 },
      });
    } else {
      if (!liveSocket || liveSocket.readyState !== WebSocket.OPEN) return;
      liveSocket.send(JSON.stringify({ type: "control", action: "stop_sweep" }));
      stopLocalSweepTimer();
      setState({
        sweep_active: false,
        sweep_stats: { ...(state.sweep_stats || {}), phase: "processing" },
      });
    }
  } catch (error) {
    appendSystem(`Sweep action failed: ${error.message}`);
  }
}

async function selectSweepMode(mode) {
  const nextMode = mode === "room_measurement" ? "room_measurement" : "bookshelf_sweep";
  setState({
    sweep_mode: nextMode,
    sweep_stats: { ...(state.sweep_stats || {}), sweep_mode: nextMode },
  });
  if (liveSocket && liveSocket.readyState === WebSocket.OPEN) {
    liveSocket.send(JSON.stringify({ type: "control", action: "set_mode", mode: nextMode }));
  }
}

modeBooksBtn?.addEventListener("click", () => selectSweepMode("bookshelf_sweep"));
modeRoomBtn?.addEventListener("click", () => selectSweepMode("room_measurement"));

if (taskModeToolbar && !("focusGroup" in HTMLElement.prototype)) {
  const toolbarButtons = [modeBooksBtn, modeRoomBtn].filter(Boolean);
  toolbarButtons.forEach((btn, idx) => (btn.tabIndex = idx === 0 ? 0 : -1));
  taskModeToolbar.addEventListener("focusin", ({ target }) => {
    if (toolbarButtons.includes(target)) {
      toolbarButtons.forEach((btn) => (btn.tabIndex = btn === target ? 0 : -1));
    }
  });
  taskModeToolbar.addEventListener("keydown", (event) => {
    const idx = toolbarButtons.indexOf(document.activeElement);
    if (idx === -1) return;
    const rtl = getComputedStyle(taskModeToolbar).direction === "rtl";
    let nextIdx = null;
    if (event.key === "ArrowRight") nextIdx = (idx + (rtl ? -1 : 1) + toolbarButtons.length) % toolbarButtons.length;
    else if (event.key === "ArrowLeft") nextIdx = (idx + (rtl ? 1 : -1) + toolbarButtons.length) % toolbarButtons.length;
    else if (event.key === "Home") nextIdx = 0;
    else if (event.key === "End") nextIdx = toolbarButtons.length - 1;
    if (nextIdx !== null) {
      event.preventDefault();
      toolbarButtons[nextIdx].focus();
    }
  });
}

micButton.addEventListener("click", () => (isRecording ? stopLiveVoice() : startLiveVoice()));
muteButton.addEventListener("click", toggleMute);
cameraButton.addEventListener("click", () => (cameraStream ? stopCamera() : startCamera()));
sweepBtn?.addEventListener("click", toggleSweep);
mobileInventoryBtn?.addEventListener("click", () => {
  const isOpen = inventorySidebarEl?.classList.contains("mobile-open");
  setMobileInventoryOpen(!isOpen);
});
closeMobileInventoryBtn?.addEventListener("click", () => setMobileInventoryOpen(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && inventorySidebarEl?.classList.contains("mobile-open")) {
    setMobileInventoryOpen(false);
  }
});
newSweepButton.addEventListener("click", () => {
  stopLocalSweepTimer(0);
  setMobileInventoryOpen(false);
  state.sweep_complete_data = null;
  state.latest_packet = null;
  state.sweep_stats = { phase: "idle", elapsed_seconds: 0 };
  createSession(false);
});
openSetupBtn?.addEventListener("click", () => {
  overrideStatusText.textContent = "";
  setupDialog?.showModal();
});
closeSetupBtn?.addEventListener("click", () => setupDialog?.close());
toggleApiKeyBtn?.addEventListener("click", () => {
  const hidden = apiKeyInput.type === "password";
  apiKeyInput.type = hidden ? "text" : "password";
  toggleApiKeyBtn.setAttribute("aria-pressed", String(hidden));
  toggleApiKeyBtn.textContent = hidden ? "Hide" : "Show";
  toggleApiKeyBtn.setAttribute("aria-label", hidden ? "Hide API key" : "Show API key");
});
apiKeyProbeForm?.addEventListener("submit", (event) => {
  event.preventDefault();
  runModelProbe(apiKeyInput.value);
});
modelOverrideForm?.addEventListener("submit", (event) => {
  event.preventDefault();
  applyManualModelOverride();
});
function triggerPacketDownload() {
  const pkt = state.latest_packet || (state.claim_packet?.claim_id ? state.claim_packet : null);
  if (pkt) {
    const blob = new Blob([JSON.stringify(pkt, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const cid = String(pkt.claim_id || sessionId || "packet").slice(0, 8);
    a.download = `claim_packet_${cid}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    return;
  }
  if (!sessionId) return;
  window.location.assign(`${API_ORIGIN}/api/claim-packet/${encodeURIComponent(sessionId)}`);
}

downloadPacketBtn.addEventListener("click", triggerPacketDownload);
summaryDownloadBtn?.addEventListener("click", triggerPacketDownload);
window.addEventListener("pagehide", disconnectLive);

textForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const value = textInput.value.trim();
  if (!value) return;
  textInput.value = "";
  sendTextTurn(value);
});

createSession(true);
