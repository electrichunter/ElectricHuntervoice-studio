import { api } from "./api.js";
import { formatDuration, getLang, t } from "./i18n.js";
import { createPlayer } from "./waveform.js";

function formatShortDate(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return d.toLocaleString(getLang(), {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export function initStudio({ onToast }) {
  const voiceSelect = document.getElementById("studio-voice");
  const presetsGrid = document.getElementById("studio-presets-grid");
  const presetsModelEl = document.getElementById("studio-presets-model");
  const langBtns = document.querySelectorAll("#studio-lang button");
  const speedInput = document.getElementById("studio-speed");
  const speedVal = document.getElementById("studio-speed-val");
  const tempInput = document.getElementById("studio-temp");
  const tempVal = document.getElementById("studio-temp-val");
  const pauseSec = document.getElementById("studio-pause-sec");
  const pauseAdd = document.getElementById("studio-pause-add");
  const textArea = document.getElementById("studio-text");
  const charsEl = document.getElementById("studio-chars");
  const progressEl = document.getElementById("studio-progress");
  const genBtn = document.getElementById("studio-generate-btn");
  const resultCard = document.getElementById("studio-result-card");
  const downloadBtn = document.getElementById("studio-download-btn");
  const outputMeta = document.getElementById("studio-output-meta");
  const player = createPlayer(document.getElementById("studio-player"));

  const storagePathEl = document.getElementById("storage-path");
  const storageCopyBtn = document.getElementById("storage-copy-btn");
  const storageOpenBtn = document.getElementById("storage-open-btn");
  const storageHumanEl = document.getElementById("storage-human");
  const storageCountEl = document.getElementById("storage-count");
  const storageClearBtn = document.getElementById("storage-clear-btn");
  const storageListEl = document.getElementById("storage-list");
  const pipelineStripEl = document.getElementById("studio-pipeline-strip");

  let speechLang = getLang();
  let lastStorage = null;
  let lastFlags = {
    feature_text_norm: true,
    feature_post_dsp: true,
    feature_post_neural_enhance: false,
  };

  function renderPipelineStrip() {
    if (!pipelineStripEl) return;
    pipelineStripEl.innerHTML = "";
    const items = [
      ["workflow.pipe_text_norm", lastFlags.feature_text_norm !== false],
      ["workflow.pipe_post_dsp", lastFlags.feature_post_dsp !== false],
      ["workflow.pipe_neural", Boolean(lastFlags.feature_post_neural_enhance)],
    ];
    for (const [k, on] of items) {
      const b = document.createElement("span");
      b.className = on ? "badge-ok" : "badge";
      b.textContent = `${t(k)}: ${on ? t("features.on") : t("features.off")}`;
      pipelineStripEl.appendChild(b);
    }
  }

  function setFeatureFlags(flags) {
    if (flags && typeof flags === "object") {
      lastFlags = { ...lastFlags, ...flags };
    }
    renderPipelineStrip();
  }
  let currentFile = null;
  let pollTimer = null;
  let active = false;
  let presets = [];
  let userVoices = [];

  function setSpeechLang(lang) {
    speechLang = lang;
    langBtns.forEach((b) => b.classList.toggle("active", b.dataset.slang === speechLang));
  }

  function updateChars() {
    charsEl.textContent = `${textArea.value.length} ${t("studio.chars")}`;
  }

  function syncPresetChips() {
    if (!presetsGrid) return;
    const cur = voiceSelect.value;
    presetsGrid.querySelectorAll(".preset-chip").forEach((el) => {
      el.classList.toggle("active", el.dataset.presetId === cur);
    });
  }

  function renderPresetGrid() {
    if (!presetsGrid) return;
    presetsGrid.innerHTML = "";
    for (const v of userVoices) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.dataset.presetId = v.id;
      const nm = document.createElement("span");
      nm.className = "preset-name";
      nm.textContent = v.name;
      const st = document.createElement("span");
      st.className = "preset-style";
      if (v.source_type === "trained_model") {
        st.textContent = t("lab.trained_badge");
      } else {
        const gLabel = t(v.gender === "female" ? "lab.female" : "lab.male");
        const langLbl = (v.language || "tr").toUpperCase();
        const verLbl = v.version_str ? `v${v.version_str}` : `v${v.version || 1}`;
        st.textContent = `${gLabel} · ${langLbl} · ${verLbl}`;
      }
      btn.append(nm, st);
      btn.addEventListener("click", () => {
        voiceSelect.value = v.id;
        syncPresetChips();
      });
      presetsGrid.appendChild(btn);
    }
    for (const p of presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-chip";
      btn.dataset.presetId = p.id;
      const nm = document.createElement("span");
      nm.className = "preset-name";
      nm.textContent = p.style_key === "auto" ? t("presets.auto") : p.name;
      const st = document.createElement("span");
      st.className = "preset-style";
      st.textContent = t(`presets.styles.${p.style_key}`);
      btn.append(nm, st);
      btn.addEventListener("click", () => {
        voiceSelect.value = p.id;
        syncPresetChips();
      });
      presetsGrid.appendChild(btn);
    }
    syncPresetChips();
  }

  function rebuildVoiceSelect() {
    const prev = voiceSelect.value;
    voiceSelect.innerHTML = "";
    voiceSelect.disabled = false;

    if (userVoices.length) {
      const grpV = document.createElement("optgroup");
      grpV.label = t("studio.group_voices");
      for (const v of userVoices) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.name;
        grpV.appendChild(opt);
      }
      voiceSelect.appendChild(grpV);
    }

    if (presets.length) {
      const grpP = document.createElement("optgroup");
      grpP.label = t("studio.group_presets");
      for (const p of presets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.style_key === "auto" ? t("presets.auto") : p.name;
        grpP.appendChild(opt);
      }
      voiceSelect.appendChild(grpP);
    }

    if (!presets.length && !userVoices.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = t("studio.no_voice");
      voiceSelect.appendChild(opt);
      voiceSelect.disabled = true;
      return;
    }

    const allIds = new Set([
      ...userVoices.map((v) => v.id),
      ...presets.map((p) => p.id),
    ]);
    if (prev && allIds.has(prev)) {
      voiceSelect.value = prev;
    } else if (userVoices.length) {
      voiceSelect.value = userVoices[0].id;
    } else if (presets.length) {
      voiceSelect.value = presets[0].id;
    }
    syncPresetChips();
  }

  async function loadPresets() {
    try {
      const res = await api("GET", "/api/presets");
      presets = res.presets || [];
      if (presetsModelEl) {
        presetsModelEl.textContent = res.active_model_name || t("studio.presets_hint");
      }
    } catch {
      presets = [];
    }
    renderPresetGrid();
    rebuildVoiceSelect();
  }

  function setVoices(voices) {
    userVoices = voices || [];
    renderPresetGrid();
    rebuildVoiceSelect();
  }

  function renderStorage(st) {
    lastStorage = st;
    if (!st) return;
    storagePathEl.textContent = st.path || "-";
    storageHumanEl.textContent = st.human || "0 MB";
    storageCountEl.textContent = ` · ${st.count || 0} ${t("studio.files")}`;
    storageClearBtn.disabled = !st.count;

    storageListEl.innerHTML = "";
    if (!st.files || !st.files.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = t("studio.empty");
      storageListEl.appendChild(empty);
      return;
    }

    for (const f of st.files) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";

      const title = document.createElement("div");
      title.className = "list-title value-mono";
      title.textContent = f.name;

      const sub = document.createElement("div");
      sub.className = "list-sub";
      sub.textContent = `${f.human} · ${formatShortDate(f.created)}`;

      meta.append(title, sub);

      const actions = document.createElement("div");
      actions.className = "btn-row";

      const playBtn = document.createElement("button");
      playBtn.type = "button";
      playBtn.className = "btn";
      playBtn.textContent = t("studio.play");
      playBtn.addEventListener("click", () => {
        currentFile = f.name;
        resultCard.classList.remove("hidden");
        downloadBtn.href = f.download_url;
        downloadBtn.setAttribute("download", f.name);
        outputMeta.textContent = `${f.name} · ${f.human}`;
        player.load(f.url, true);
      });

      const dl = document.createElement("a");
      dl.className = "btn";
      dl.href = f.download_url;
      dl.setAttribute("download", f.name);
      dl.textContent = t("studio.download");

      const del = document.createElement("button");
      del.type = "button";
      del.className = "btn btn-danger";
      del.textContent = t("studio.delete");
      del.addEventListener("click", async () => {
        if (!window.confirm(t("studio.confirm_delete"))) return;
        try {
          const next = await api("DELETE", `/api/outputs/${encodeURIComponent(f.name)}`);
          if (currentFile === f.name) {
            currentFile = null;
            player.reset();
            resultCard.classList.add("hidden");
          }
          renderStorage(next);
        } catch (err) {
          onToast(t(`errors.${err.code || "network"}`), "error");
        }
      });

      actions.append(playBtn, dl, del);
      row.append(meta, actions);
      storageListEl.appendChild(row);
    }
  }

  async function refreshStorage() {
    try {
      const st = await api("GET", "/api/storage");
      renderStorage(st);
    } catch {
      // silent during background poll
    }
  }

  function setActive(isActive) {
    active = isActive;
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (active) {
      refreshStorage();
      pollTimer = setInterval(() => {
        if (active && !document.hidden) refreshStorage();
      }, 8000);
    }
  }

  langBtns.forEach((b) => {
    b.addEventListener("click", () => setSpeechLang(b.dataset.slang));
  });

  speedInput.addEventListener("input", () => {
    speedVal.textContent = Number(speedInput.value).toFixed(2);
  });

  tempInput.addEventListener("input", () => {
    tempVal.textContent = Number(tempInput.value).toFixed(1);
  });

  textArea.addEventListener("input", updateChars);

  pauseAdd.addEventListener("click", () => {
    const tagWord = getLang() === "tr" ? "bekle" : "pause";
    const sec = pauseSec.value;
    const tag = ` [${tagWord}: ${sec}s] `;
    const start = textArea.selectionStart ?? textArea.value.length;
    const end = textArea.selectionEnd ?? start;
    const before = textArea.value.slice(0, start);
    const after = textArea.value.slice(end);
    textArea.value = `${before}${tag}${after}`;
    const caret = start + tag.length;
    textArea.focus();
    textArea.setSelectionRange(caret, caret);
    updateChars();
  });

  genBtn.addEventListener("click", async () => {
    const text = textArea.value.trim();
    const voiceId = voiceSelect.value;
    if (!voiceId) {
      onToast(t("errors.voice_not_found"), "error");
      return;
    }
    if (!text) {
      onToast(t("errors.text_required"), "error");
      return;
    }

    player.reset();
    progressEl.classList.remove("hidden");
    genBtn.disabled = true;
    try {
      const res = await api("POST", "/api/generate", {
        text,
        voice_id: voiceId,
        language: speechLang,
        speed: Number(speedInput.value),
        temperature: Number(tempInput.value),
      });
      currentFile = res.file;
      resultCard.classList.remove("hidden");
      downloadBtn.href = res.download_url;
      downloadBtn.setAttribute("download", res.file);
      outputMeta.textContent = `${res.file} · ${formatDuration(res.duration)}`;
      player.load(res.url, true);
      if (res.warning === "mp3_unavailable") {
        onToast(t("studio.mp3_fallback"), "error");
      }
      if (res.storage) renderStorage(res.storage);
    } catch (err) {
      onToast(t(`errors.${err.code || "engine_error"}`), "error");
    } finally {
      progressEl.classList.add("hidden");
      genBtn.disabled = false;
    }
  });

  storageCopyBtn.addEventListener("click", async () => {
    if (!lastStorage || !lastStorage.path) return;
    try {
      await navigator.clipboard.writeText(lastStorage.path);
      onToast(t("studio.copied"), "ok");
    } catch {
      onToast(lastStorage.path, "ok");
    }
  });

  storageOpenBtn.addEventListener("click", async () => {
    try {
      await api("POST", "/api/storage/open");
    } catch {
      // ignore
    }
  });

  storageClearBtn.addEventListener("click", async () => {
    if (!window.confirm(t("studio.confirm_delete_all"))) return;
    try {
      const st = await api("DELETE", "/api/outputs");
      currentFile = null;
      player.reset();
      resultCard.classList.add("hidden");
      renderStorage(st);
    } catch (err) {
      onToast(t(`errors.${err.code || "network"}`), "error");
    }
  });

  function refreshLabels() {
    updateChars();
    player.refreshLabels();
    renderPresetGrid();
    rebuildVoiceSelect();
    renderPipelineStrip();
    if (lastStorage) renderStorage(lastStorage);
  }

  function selectVoice(voiceId) {
    if (!voiceId) return;
    if (Array.from(voiceSelect.options).some((o) => o.value === voiceId)) {
      voiceSelect.value = voiceId;
      syncPresetChips();
    }
  }

  function setText(text) {
    if (!textArea) return;
    textArea.value = String(text || "");
    updateChars();
  }

  voiceSelect.addEventListener("change", syncPresetChips);
  setSpeechLang(getLang());
  updateChars();
  renderPipelineStrip();
  loadPresets();

  return { setVoices, refreshStorage, setActive, refreshLabels, setSpeechLang, loadPresets, selectVoice, setText, setFeatureFlags };
}
