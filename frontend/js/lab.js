import { api } from "./api.js";
import { formatDuration, getLang, t } from "./i18n.js";
import { createRecorder } from "./recorder.js";
import { createPlayer } from "./waveform.js";

function makeQualityBadge(quality) {
  const label = (quality && quality.label) || "fair";
  const count = label === "good" ? 3 : label === "fair" ? 2 : 1;

  const badge = document.createElement("span");
  badge.className = "quality-badge";

  const bars = document.createElement("span");
  bars.className = "quality-bars";
  for (let i = 1; i <= 3; i++) {
    const b = document.createElement("span");
    if (i <= count) b.className = "on";
    bars.appendChild(b);
  }

  const txt = document.createElement("span");
  txt.textContent = t(`quality.${label}`);

  badge.append(bars, txt);
  return badge;
}

export function initLab({ onToast, onVoicesChanged, onGoStudio }) {
  const modeBtns = document.querySelectorAll("#lab-mode button");
  const newFields = document.getElementById("lab-new-fields");
  const enhanceFields = document.getElementById("lab-enhance-fields");
  const trainedFields = document.getElementById("lab-trained-fields");
  const audioFields = document.getElementById("lab-audio-fields");
  const nameInput = document.getElementById("lab-name");
  const genderBtns = document.querySelectorAll("#lab-gender button");
  const langBtns = document.querySelectorAll("#lab-lang button");
  const profileSelect = document.getElementById("lab-profile-select");
  const enhanceSummary = document.getElementById("lab-enhance-summary");
  const trainedLocalList = document.getElementById("lab-trained-local-list");
  const modelPathInput = document.getElementById("lab-model-path");
  const modelNameInput = document.getElementById("lab-model-name");
  const dropzone = document.getElementById("lab-dropzone");
  const fileInput = document.getElementById("lab-file-input");
  const recordBtn = document.getElementById("lab-record-btn");
  const recordTimer = document.getElementById("lab-record-timer");
  const pendingEl = document.getElementById("lab-pending");
  const asrPanel = document.getElementById("lab-asr-panel");
  const asrModelBadge = document.getElementById("lab-asr-model-badge");
  const asrStatusBadge = document.getElementById("lab-asr-status-badge");
  const transcribeBtn = document.getElementById("lab-transcribe-btn");
  const asrSegmentsEl = document.getElementById("lab-asr-segments");
  const transcriptArea = document.getElementById("lab-transcript");
  const confirmWrap = document.getElementById("lab-confirm-wrap");
  const confirmCheckbox = document.getElementById("lab-transcript-confirm");
  const goStudioBtn = document.getElementById("lab-go-studio-btn");
  const stepperItems = document.querySelectorAll("#lab-stepper .stepper-item");
  const progressEl = document.getElementById("lab-progress");
  const resultEl = document.getElementById("lab-result");
  const submitBtn = document.getElementById("lab-submit-btn");
  const profilesList = document.getElementById("lab-profiles-list");
  const profilesCount = document.getElementById("lab-profiles-count");
  const refPlayerWrap = document.getElementById("lab-ref-player");
  const refPlayer = createPlayer(refPlayerWrap);

  let featureFlags = {
    feature_asr_enabled: true,
    feature_asr_alignment: true,
  };
  let activeAsrName = "-";
  let stepDone = { 1: false, 2: false, 3: false };
  let lastDraftFromAsr = false;

  function updateStepper(currentStep) {
    stepperItems.forEach((el) => {
      const s = Number(el.dataset.step || 1);
      el.classList.toggle("active", s === currentStep);
      el.classList.toggle("done", Boolean(stepDone[s]) && s !== currentStep);
    });
  }

  function syncAsrPanel() {
    if (!asrPanel) return;
    const validPending = pending.filter((x) => !x.error && !x.analyzing);
    const asrOn = featureFlags.feature_asr_enabled !== false;
    const alignOn = featureFlags.feature_asr_alignment !== false;
    const show = mode !== "trained" && validPending.length > 0 && asrOn;
    asrPanel.classList.toggle("hidden", !show);
    if (asrModelBadge) asrModelBadge.textContent = activeAsrName || "-";
    if (confirmWrap) confirmWrap.classList.toggle("hidden", !show || !alignOn);
    stepDone[1] = validPending.length > 0;
    if (show && !stepDone[2]) updateStepper(2);
    else if (stepDone[3]) updateStepper(3);
    else updateStepper(1);
  }

  function setFeatureFlags(flags, asrName) {
    if (flags && typeof flags === "object") {
      featureFlags = { ...featureFlags, ...flags };
    }
    if (asrName) activeAsrName = asrName;
    syncAsrPanel();
  }

  function renderAsrSegments(segments, flaggedCount, vramReleased) {
    if (!asrSegmentsEl) return;
    asrSegmentsEl.innerHTML = "";
    const list = segments || [];
    if (asrStatusBadge) {
      asrStatusBadge.classList.remove("hidden");
      asrStatusBadge.className = flaggedCount > 0 ? "badge-warn" : "badge-ok";
      const baseTxt = flaggedCount > 0
        ? t("workflow.flagged_badge", { count: flaggedCount })
        : t("workflow.all_clean_badge");
      asrStatusBadge.textContent = vramReleased ? `${baseTxt} · ${t("workflow.vram_freed")}` : baseTxt;
    }
    if (!list.length) {
      asrSegmentsEl.classList.add("hidden");
      return;
    }
    for (const seg of list) {
      const row = document.createElement("div");
      row.className = `segment-item${seg.flagged ? " flagged" : ""}`;
      const head = document.createElement("div");
      head.className = "field-row";
      const ts = document.createElement("span");
      ts.className = "value-mono muted";
      ts.textContent = `${Number(seg.start || 0).toFixed(1)}s – ${Number(seg.end || 0).toFixed(1)}s · SNR ${seg.snr_db ?? "-"} dB`;
      head.appendChild(ts);
      if (seg.flagged && Array.isArray(seg.flag_reasons) && seg.flag_reasons.length) {
        const fb = document.createElement("span");
        fb.className = "badge-warn";
        fb.textContent = seg.flag_reasons.map((r) => t(`workflow.flag_${r}`)).join(", ");
        head.appendChild(fb);
      }
      const txt = document.createElement("div");
      txt.textContent = seg.text || "-";
      row.append(head, txt);
      asrSegmentsEl.appendChild(row);
    }
    asrSegmentsEl.classList.remove("hidden");
  }

  let mode = "new";
  let selectedGender = "male";
  let selectedLang = getLang();
  let langTouched = false;
  let voices = [];
  let localModels = [];
  let pending = []; // { id, file, quality, analyzing, error, autoSplit, estimatedChunks, chunkSeconds }
  let seq = 0;

  function setGender(gen) {
    selectedGender = gen === "female" ? "female" : "male";
    genderBtns.forEach((b) => b.classList.toggle("active", b.dataset.gender === selectedGender));
  }

  function setProfileLang(lang) {
    selectedLang = ["tr", "en", "de"].includes(lang) ? lang : "tr";
    langBtns.forEach((b) => b.classList.toggle("active", b.dataset.llang === selectedLang));
  }

  genderBtns.forEach((b) => {
    b.addEventListener("click", () => setGender(b.dataset.gender));
  });
  langBtns.forEach((b) => {
    b.addEventListener("click", () => {
      langTouched = true;
      setProfileLang(b.dataset.llang);
    });
  });
  setGender("male");
  setProfileLang(getLang());

  const recorder = createRecorder({
    onTick: (txt) => {
      recordTimer.textContent = txt;
    },
    onError: (err) => onToast(t(`errors.${err.code || "mic_denied"}`), "error"),
  });

  function updateSubmitLabel() {
    if (mode === "new") submitBtn.textContent = t("lab.save");
    else if (mode === "enhance") submitBtn.textContent = t("lab.update");
    else submitBtn.textContent = t("lab.add_to_profile");
  }

  function setMode(nextMode, selectId = null) {
    mode = nextMode;
    modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    newFields.classList.toggle("hidden", mode !== "new");
    enhanceFields.classList.toggle("hidden", mode !== "enhance");
    trainedFields.classList.toggle("hidden", mode !== "trained");
    audioFields.classList.toggle("hidden", mode === "trained");
    if (mode === "trained") {
      pendingEl.classList.add("hidden");
    } else {
      renderPending();
    }
    syncAsrPanel();
    updateSubmitLabel();
    resultEl.classList.add("hidden");
    if (selectId && mode === "enhance") {
      profileSelect.value = selectId;
    }
    if (mode === "trained") {
      renderTrainedLocalList();
    }
    renderEnhanceSummary();
  }

  function setLocalModels(detectedLocal) {
    localModels = (detectedLocal || []).filter((m) => m.source === "local_dir");
    renderTrainedLocalList();
  }

  async function addTrainedModelToProfiles(pathStr, nameStr) {
    progressEl.classList.remove("hidden");
    resultEl.classList.add("hidden");
    try {
      await api("POST", "/api/voices/from-model", {
        model_path: pathStr,
        name: nameStr || undefined,
      });
      if (modelPathInput) modelPathInput.value = "";
      if (modelNameInput) modelNameInput.value = "";
      resultEl.textContent = t("lab.saved");
      resultEl.classList.remove("hidden");
      onToast(t("lab.saved"), "ok");
      await refresh();
    } catch (err) {
      onToast(t(`errors.${err.code || "invalid_model_dir"}`), "error");
    } finally {
      progressEl.classList.add("hidden");
    }
  }

  function renderTrainedLocalList() {
    if (!trainedLocalList) return;
    trainedLocalList.innerHTML = "";
    if (!localModels.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = t("models.detected_empty");
      trainedLocalList.appendChild(empty);
      return;
    }
    for (const m of localModels) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";
      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = m.name;
      const sub = document.createElement("div");
      sub.className = "list-sub";
      const b = document.createElement("span");
      b.className = "badge";
      b.textContent = t("models.source_local");
      const sz = document.createElement("span");
      sz.className = "value-mono";
      sz.textContent = m.size_human;
      sub.append(b, sz);
      meta.append(title, sub);

      const addBtn = document.createElement("button");
      addBtn.type = "button";
      addBtn.className = "btn";
      addBtn.textContent = t("lab.add_to_profile");
      addBtn.addEventListener("click", () => addTrainedModelToProfiles(m.path, m.name));

      row.append(meta, addBtn);
      trainedLocalList.appendChild(row);
    }
  }

  function renderEnhanceSummary() {
    if (mode !== "enhance") {
      enhanceSummary.classList.add("hidden");
      return;
    }
    const v = voices.find((x) => x.id === profileSelect.value);
    if (!v) {
      enhanceSummary.classList.add("hidden");
      return;
    }
    enhanceSummary.classList.remove("hidden");
    enhanceSummary.innerHTML = "";
    const row = document.createElement("div");
    row.className = "list-sub";
    row.appendChild(makeQualityBadge(v.quality));
    if (v.source_type === "trained_model") {
      const tb = document.createElement("span");
      tb.className = "badge";
      tb.textContent = t("lab.trained_badge");
      row.appendChild(tb);
    }
    const info = document.createElement("span");
    info.textContent = `${v.sample_count} ${t("lab.samples")} · ${formatDuration(v.reference_duration || 0)}`;
    row.appendChild(info);
    enhanceSummary.appendChild(row);
  }

  function renderPending() {
    pendingEl.innerHTML = "";
    if (mode === "trained" || !pending.length) {
      pendingEl.classList.add("hidden");
      return;
    }
    pendingEl.classList.remove("hidden");
    for (const item of pending) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";

      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = item.file.name;

      const sub = document.createElement("div");
      sub.className = "list-sub";
      if (item.analyzing) {
        sub.textContent = t("status.loading");
      } else if (item.error) {
        sub.textContent = t(`errors.${item.error}`);
      } else if (item.quality) {
        sub.appendChild(makeQualityBadge(item.quality));
        const dur = document.createElement("span");
        dur.textContent = formatDuration(item.originalDuration || item.quality.duration);
        sub.appendChild(dur);
        if (item.autoSplit) {
          const splitBadge = document.createElement("span");
          splitBadge.className = "badge";
          splitBadge.textContent = t("lab.auto_split_hint", {
            sec: item.chunkSeconds || 10,
            count: item.estimatedChunks || 2,
          });
          sub.appendChild(splitBadge);
        }
      }

      meta.append(title, sub);

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "btn";
      rm.textContent = "×";
      rm.setAttribute("aria-label", t("lab.remove"));
      rm.addEventListener("click", () => {
        pending = pending.filter((x) => x.id !== item.id);
        renderPending();
      });

      row.append(meta, rm);
      pendingEl.appendChild(row);
    }
    syncAsrPanel();
  }

  async function addFiles(fileList) {
    const files = Array.from(fileList || []);
    for (const file of files) {
      const item = {
        id: ++seq,
        file,
        quality: null,
        analyzing: true,
        error: null,
        autoSplit: false,
        estimatedChunks: 1,
        chunkSeconds: 10,
        originalDuration: 0,
      };
      pending.push(item);
      renderPending();

      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await api("POST", "/api/analyze", fd);
        item.quality = res.quality;
        item.autoSplit = Boolean(res.auto_split);
        item.estimatedChunks = res.estimated_chunks || 1;
        item.chunkSeconds = res.chunk_seconds || 10;
        item.originalDuration = res.original_duration || (res.quality && res.quality.duration) || 0;
      } catch (err) {
        item.error = err.code || "audio_unreadable";
      } finally {
        item.analyzing = false;
        renderPending();
      }
    }
  }

  function renderProfiles() {
    profileSelect.innerHTML = "";
    profilesList.innerHTML = "";
    if (profilesCount) profilesCount.textContent = String(voices.length);

    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = v.name;
      profileSelect.appendChild(opt);
    }

    if (!voices.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = t("lab.no_profiles");
      profilesList.appendChild(empty);
      renderEnhanceSummary();
      return;
    }

    for (const v of voices) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";

      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = v.name;

      const sub = document.createElement("div");
      sub.className = "list-sub";
      sub.appendChild(makeQualityBadge(v.quality));
      if (v.source_type === "trained_model") {
        const tb = document.createElement("span");
        tb.className = "badge";
        tb.textContent = t("lab.trained_badge");
        sub.appendChild(tb);
      }

      const mt = v.metrics || {};
      const autoScore = mt.score !== undefined ? mt.score : (v.quality && v.quality.score);
      if (autoScore !== undefined && autoScore !== null) {
        const sb = document.createElement("span");
        sb.className = "delta-badge";
        sb.textContent = `${t("lab.score")}: ${autoScore}/100`;
        sub.appendChild(sb);
      }
      if (mt.total_gain && mt.total_gain > 0) {
        const gb = document.createElement("span");
        gb.className = "delta-badge";
        gb.textContent = `+${mt.total_gain} ${t("lab.quality_gain")}`;
        sub.appendChild(gb);
      } else if (mt.training_report && mt.training_report.loss_gain_pct > 0) {
        const lb = document.createElement("span");
        lb.className = "delta-badge";
        lb.textContent = `+${mt.training_report.loss_gain_pct}% Loss`;
        sub.appendChild(lb);
      }

      const info = document.createElement("span");
      const verLabel = v.version_str ? `v${v.version_str}` : `v${v.version || 1}`;
      info.textContent = `${v.sample_count} ${t("lab.samples")} · ${formatDuration(v.reference_duration || 0)} · ${verLabel}`;
      sub.appendChild(info);

      if (v.gender) {
        const gBadge = document.createElement("span");
        gBadge.className = "badge";
        gBadge.textContent = `${t(v.gender === "female" ? "lab.female" : "lab.male")} · ${(v.language || "tr").toUpperCase()}`;
        sub.appendChild(gBadge);
      }

      meta.append(title, sub);

      const techParts = [];
      if (v.isolated_dir) techParts.push(v.isolated_dir);
      if (mt.snr_db > 0) techParts.push(`SNR ${mt.snr_db} dB`);
      if (mt.rms_db !== undefined && mt.rms_db !== 0) techParts.push(`RMS ${mt.rms_db} dBFS`);
      if (mt.clip_pct !== undefined && mt.snr_db > 0) techParts.push(`Clip ${mt.clip_pct}%`);
      if (mt.sample_rate) techParts.push(`${Math.round(mt.sample_rate / 1000)} kHz`);
      if (mt.training_report) {
        const tr = mt.training_report;
        if (tr.eval_loss_base && tr.eval_loss_best) {
          techParts.push(`Eval Loss ${tr.eval_loss_base}→${tr.eval_loss_best}`);
        }
        if (tr.epochs) techParts.push(`${tr.epochs} epoch`);
        if (tr.total_params_m) techParts.push(`${tr.total_params_m}M param`);
        if (tr.trainable_params_m) techParts.push(`LoRA ${tr.trainable_params_m}M`);
        if (tr.peak_vram_mb) techParts.push(`VRAM ${tr.peak_vram_mb} MB`);
      }
      if (techParts.length) {
        const tech = document.createElement("div");
        tech.className = "tech-strip";
        tech.textContent = techParts.join(" · ");
        meta.appendChild(tech);
      }

      const actions = document.createElement("div");
      actions.className = "btn-row";

      if (v.has_reference) {
        const playBtn = document.createElement("button");
        playBtn.type = "button";
        playBtn.className = "btn";
        playBtn.textContent = t("lab.listen");
        playBtn.addEventListener("click", () => {
          refPlayerWrap.classList.remove("hidden");
          refPlayer.load(`${v.reference_url}?t=${Date.now()}`, true);
        });
        actions.appendChild(playBtn);
      }

      const enhBtn = document.createElement("button");
      enhBtn.type = "button";
      enhBtn.className = "btn";
      enhBtn.textContent = t("lab.enhance");
      enhBtn.addEventListener("click", () => {
        setMode("enhance", v.id);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger";
      delBtn.textContent = t("lab.delete");
      delBtn.addEventListener("click", async () => {
        if (!window.confirm(t("lab.confirm_delete"))) return;
        try {
          await api("DELETE", `/api/voices/${encodeURIComponent(v.id)}`);
          if (refPlayer.getUrl() && refPlayer.getUrl().includes(`/api/voices/${v.id}/`)) {
            refPlayer.reset();
            refPlayerWrap.classList.add("hidden");
          }
          await refresh();
        } catch (err) {
          onToast(t(`errors.${err.code || "network"}`), "error");
        }
      });

      actions.append(enhBtn, delBtn);
      row.append(meta, actions);
      profilesList.appendChild(row);
    }

    renderEnhanceSummary();
  }

  async function refresh() {
    try {
      voices = await api("GET", "/api/voices");
      renderProfiles();
      if (onVoicesChanged) onVoicesChanged(voices);
    } catch (err) {
      onToast(t(`errors.${err.code || "network"}`), "error");
    }
  }

  modeBtns.forEach((b) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
  });

  profileSelect.addEventListener("change", () => renderEnhanceSummary());

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("dragover");
    if (ev.dataTransfer && ev.dataTransfer.files) addFiles(ev.dataTransfer.files);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length) {
      addFiles(fileInput.files);
      fileInput.value = "";
    }
  });

  recordBtn.addEventListener("click", async () => {
    if (recorder.isRecording()) {
      const file = await recorder.stop();
      recordBtn.textContent = t("lab.record");
      recordTimer.classList.add("hidden");
      if (file) addFiles([file]);
    } else {
      try {
        await recorder.start();
        recordBtn.textContent = t("lab.stop");
        recordTimer.classList.remove("hidden");
      } catch {
        // handled in onError
      }
    }
  });

  submitBtn.addEventListener("click", async () => {
    if (mode === "trained") {
      const pathStr = (modelPathInput && modelPathInput.value.trim()) || "";
      const nameStr = (modelNameInput && modelNameInput.value.trim()) || "";
      if (!pathStr) {
        onToast(t("errors.invalid_model_dir"), "error");
        return;
      }
      submitBtn.disabled = true;
      await addTrainedModelToProfiles(pathStr, nameStr);
      submitBtn.disabled = false;
      return;
    }

    const valid = pending.filter((x) => !x.error);
    if (!valid.length) {
      onToast(t("errors.no_audio"), "error");
      return;
    }

    const alignRequired = featureFlags.feature_asr_enabled !== false
      && featureFlags.feature_asr_alignment !== false
      && lastDraftFromAsr;
    if (alignRequired && confirmCheckbox && !confirmCheckbox.checked) {
      onToast(t("errors.transcript_confirmation_required"), "error");
      return;
    }

    const fd = new FormData();
    valid.forEach((item) => fd.append("files", item.file));
    const draftTxt = (transcriptArea && transcriptArea.value.trim()) || "";
    if (draftTxt) fd.append("ref_text", draftTxt);
    if (confirmCheckbox && confirmCheckbox.checked) {
      fd.append("transcript_confirmed", "true");
    } else if (alignRequired) {
      fd.append("transcript_confirmed", "false");
    }

    progressEl.classList.remove("hidden");
    resultEl.classList.add("hidden");
    submitBtn.disabled = true;

    try {
      if (mode === "new") {
        const name = nameInput.value.trim();
        if (!name) {
          onToast(t("errors.name_required"), "error");
          return;
        }
        fd.append("name", name);
        fd.append("gender", selectedGender);
        fd.append("language", selectedLang);
        const created = await api("POST", "/api/voices", fd);
        pending = [];
        lastDraftFromAsr = false;
        if (transcriptArea) transcriptArea.value = "";
        if (confirmCheckbox) confirmCheckbox.checked = false;
        if (asrSegmentsEl) { asrSegmentsEl.innerHTML = ""; asrSegmentsEl.classList.add("hidden"); }
        if (asrStatusBadge) asrStatusBadge.classList.add("hidden");
        stepDone[2] = true;
        stepDone[3] = true;
        if (goStudioBtn) goStudioBtn.classList.remove("hidden");
        nameInput.value = "";
        renderPending();
        updateStepper(3);
        resultEl.innerHTML = "";
        const row = document.createElement("div");
        row.className = "list-sub";
        const msg = document.createElement("span");
        msg.textContent = t("lab.saved");
        row.append(msg, makeQualityBadge(created.quality));
        if (created.split_info && created.split_info.auto_split) {
          const sp = document.createElement("span");
          sp.className = "badge";
          sp.textContent = t("lab.auto_split_done", {
            count: created.split_info.chunks_created,
            sec: created.split_info.chunk_seconds,
          });
          row.appendChild(sp);
        }
        resultEl.appendChild(row);
        resultEl.classList.remove("hidden");
        onToast(t("lab.saved"), "ok");
        await refresh();
      } else {
        const vid = profileSelect.value;
        if (!vid) {
          onToast(t("errors.voice_not_found"), "error");
          return;
        }
        const updated = await api("POST", `/api/voices/${encodeURIComponent(vid)}/enhance`, fd);
        pending = [];
        renderPending();
        resultEl.innerHTML = "";
        const row = document.createElement("div");
        row.className = "list-sub";
        const bLbl = document.createElement("span");
        bLbl.textContent = `${t("lab.before")}:`;
        const arrow = document.createElement("span");
        arrow.textContent = "→";
        const aLbl = document.createElement("span");
        aLbl.textContent = `${t("lab.after")}:`;
        row.append(
          bLbl,
          makeQualityBadge(updated.before),
          arrow,
          aLbl,
          makeQualityBadge(updated.after),
        );
        if (updated.split_info && updated.split_info.auto_split) {
          const sp = document.createElement("span");
          sp.className = "badge";
          sp.textContent = t("lab.auto_split_done", {
            count: updated.split_info.chunks_created,
            sec: updated.split_info.chunk_seconds,
          });
          row.appendChild(sp);
        }
        resultEl.appendChild(row);
        resultEl.classList.remove("hidden");
        onToast(t("lab.updated"), "ok");
        await refresh();
      }
    } catch (err) {
      onToast(t(`errors.${err.code || "engine_error"}`), "error");
    } finally {
      progressEl.classList.add("hidden");
      submitBtn.disabled = false;
    }
  });

  if (transcribeBtn) {
    transcribeBtn.addEventListener("click", async () => {
      const valid = pending.filter((x) => !x.error && !x.analyzing);
      if (!valid.length) {
        onToast(t("errors.no_audio"), "error");
        return;
      }
      transcribeBtn.disabled = true;
      transcribeBtn.textContent = t("workflow.transcribing");
      try {
        const fd = new FormData();
        fd.append("file", valid[0].file);
        fd.append("language", selectedLang);
        const res = await api("POST", "/api/asr/transcribe", fd);
        if (transcriptArea) transcriptArea.value = res.text || "";
        if (confirmCheckbox) confirmCheckbox.checked = false;
        lastDraftFromAsr = true;
        activeAsrName = res.model_name || activeAsrName;
        if (asrModelBadge) asrModelBadge.textContent = activeAsrName;
        renderAsrSegments(res.segments || [], res.flagged_count || 0, Boolean(res.vram_released));
        updateStepper(2);
      } catch (err) {
        onToast(t(`errors.${err.code || "asr_error"}`), "error");
      } finally {
        transcribeBtn.disabled = false;
        transcribeBtn.textContent = t("workflow.transcribe_btn");
      }
    });
  }

  if (confirmCheckbox) {
    confirmCheckbox.addEventListener("change", () => {
      stepDone[2] = Boolean(confirmCheckbox.checked);
      updateStepper(confirmCheckbox.checked ? 3 : 2);
    });
  }

  if (goStudioBtn && onGoStudio) {
    goStudioBtn.addEventListener("click", () => onGoStudio());
  }

  function refreshLabels() {
    updateSubmitLabel();
    if (!langTouched) setProfileLang(getLang());
    recordBtn.textContent = recorder.isRecording() ? t("lab.stop") : t("lab.record");
    if (transcribeBtn && !transcribeBtn.disabled) {
      transcribeBtn.textContent = t("workflow.transcribe_btn");
    }
    refPlayer.refreshLabels();
    renderPending();
    renderTrainedLocalList();
    renderProfiles();
    syncAsrPanel();
  }

  function openEnhance(voiceId) {
    setMode("enhance", voiceId);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return { refresh, refreshLabels, setLocalModels, openEnhance, setFeatureFlags };
}
