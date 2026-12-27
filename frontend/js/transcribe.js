import { api } from "./api.js";
import { formatDuration, t } from "./i18n.js";
import { createRecorder } from "./recorder.js";
import { createPlayer } from "./waveform.js";

function formatSrtTime(sec) {
  const s = Math.max(0, Number(sec || 0));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const whole = Math.floor(s % 60);
  const ms = Math.round((s - Math.floor(s)) * 1000);
  return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(whole).padStart(2, "0")},${String(Math.min(999, ms)).padStart(3, "0")}`;
}

function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (n < 1024 * 1024) return `${Math.max(1, Math.round(n / 1024))} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function triggerDownload(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function initTranscribe({
  onToast,
  onOpenModels,
  onOpenSettings,
  onSendToStudio,
  onVoicesRefresh,
  onTriggerAsrDownload,
}) {
  const disabledNotice = document.getElementById("tr-disabled-notice");
  const openSettingsBtn = document.getElementById("tr-open-settings-btn");
  const activeAsrBadge = document.getElementById("tr-active-asr-badge");
  const dropzone = document.getElementById("tr-dropzone");
  const fileInput = document.getElementById("tr-file-input");
  const recordBtn = document.getElementById("tr-record-btn");
  const recordTimer = document.getElementById("tr-record-timer");
  const clearFileBtn = document.getElementById("tr-clear-file-btn");
  const fileInfoEl = document.getElementById("tr-file-info");
  const audioPlayerWrap = document.getElementById("tr-audio-player");
  const audioPlayer = audioPlayerWrap ? createPlayer(audioPlayerWrap) : null;
  const asrModelSelect = document.getElementById("tr-asr-model");
  const manageAsrBtn = document.getElementById("tr-manage-asr-btn");
  const langBtns = document.querySelectorAll("#tr-lang button");
  const progressEl = document.getElementById("tr-progress");
  const runBtn = document.getElementById("tr-run-btn");
  const asrCardsEl = document.getElementById("tr-asr-cards");

  const outputText = document.getElementById("tr-output-text");
  const textStats = document.getElementById("tr-text-stats");
  const metaStrip = document.getElementById("tr-meta-strip");
  const copyBtn = document.getElementById("tr-copy-btn");
  const downloadTxtBtn = document.getElementById("tr-download-txt-btn");
  const downloadSrtBtn = document.getElementById("tr-download-srt-btn");
  const sendStudioBtn = document.getElementById("tr-send-studio-btn");
  const segmentsWrap = document.getElementById("tr-segments-wrap");
  const segmentsStatus = document.getElementById("tr-segments-status");
  const segmentsList = document.getElementById("tr-segments-list");

  const matchedBox = document.getElementById("tr-matched-box");
  const matchedName = document.getElementById("tr-matched-name");
  const matchedSim = document.getElementById("tr-matched-sim");
  const matchedEnhanceBtn = document.getElementById("tr-matched-enhance-btn");
  const matchedStudioBtn = document.getElementById("tr-matched-studio-btn");

  const profModeBtns = document.querySelectorAll("#tr-prof-mode button");
  const profNewFields = document.getElementById("tr-prof-new-fields");
  const profExistingFields = document.getElementById("tr-prof-existing-fields");
  const profNameInput = document.getElementById("tr-prof-name");
  const profGenderSelect = document.getElementById("tr-prof-gender");
  const profLangSelect = document.getElementById("tr-prof-lang");
  const profSelect = document.getElementById("tr-prof-select");
  const profConfirmWrap = document.getElementById("tr-prof-confirm-wrap");
  const profConfirm = document.getElementById("tr-prof-confirm");
  const profResult = document.getElementById("tr-prof-result");
  const profSaveBtn = document.getElementById("tr-prof-save-btn");

  let selectedFile = null;
  let previewUrl = null;
  let selectedLang = "auto";
  let profMode = "new";
  let voices = [];
  let asrModels = [];
  let activeAsrId = "";
  let activeAsrName = "-";
  let cachedFallback = null;
  let featureFlags = {
    feature_asr_enabled: true,
    feature_asr_alignment: true,
  };
  let lastResult = null;

  const recorder = createRecorder({
    onTick: (txt) => {
      if (recordTimer) recordTimer.textContent = txt;
    },
    onError: (err) => onToast(t(`errors.${err.code || "mic_denied"}`), "error"),
  });

  function updateTextStats() {
    if (!textStats || !outputText) return;
    const val = outputText.value || "";
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    textStats.textContent = `${words} ${t("transcribe.words")} · ${val.length} ${t("studio.chars")}`;
  }

  function setFile(file) {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    selectedFile = file || null;
    if (!selectedFile) {
      if (fileInfoEl) fileInfoEl.classList.add("hidden");
      if (clearFileBtn) clearFileBtn.classList.add("hidden");
      if (audioPlayerWrap) audioPlayerWrap.classList.add("hidden");
      if (audioPlayer) audioPlayer.reset();
      return;
    }
    if (fileInfoEl) {
      fileInfoEl.textContent = `${selectedFile.name} · ${formatBytes(selectedFile.size)}`;
      fileInfoEl.classList.remove("hidden");
    }
    if (clearFileBtn) clearFileBtn.classList.remove("hidden");
    previewUrl = URL.createObjectURL(selectedFile);
    if (audioPlayerWrap && audioPlayer) {
      audioPlayerWrap.classList.remove("hidden");
      audioPlayer.load(previewUrl, false);
    }
  }

  function setLang(lang) {
    selectedLang = ["auto", "tr", "en", "de"].includes(lang) ? lang : "auto";
    langBtns.forEach((b) => b.classList.toggle("active", b.dataset.tlang === selectedLang));
  }

  function setProfMode(nextMode, selectId = null) {
    profMode = nextMode === "enhance" ? "enhance" : "new";
    profModeBtns.forEach((b) => b.classList.toggle("active", b.dataset.pmode === profMode));
    if (profNewFields) profNewFields.classList.toggle("hidden", profMode !== "new");
    if (profExistingFields) profExistingFields.classList.toggle("hidden", profMode !== "enhance");
    if (selectId && profSelect) profSelect.value = selectId;
  }

  function syncFeatureState() {
    const asrOn = featureFlags.feature_asr_enabled !== false;
    const alignOn = featureFlags.feature_asr_alignment !== false;
    if (disabledNotice) disabledNotice.classList.toggle("hidden", asrOn);
    if (runBtn) runBtn.disabled = !asrOn;
    if (profConfirmWrap) profConfirmWrap.classList.toggle("hidden", !alignOn);
    if (activeAsrBadge) {
      activeAsrBadge.className = asrOn ? "badge-ok" : "badge";
      activeAsrBadge.textContent = asrOn ? (activeAsrName || "-") : t("asr.status_disabled");
    }
  }

  function renderAsrPicker() {
    if (asrModelSelect) {
      const prev = asrModelSelect.value;
      asrModelSelect.innerHTML = "";
      if (cachedFallback && cachedFallback.repo_id) {
        const fbOpt = document.createElement("option");
        fbOpt.value = cachedFallback.repo_id;
        fbOpt.textContent = `${t("transcribe.cached_ready_opt")} · ${cachedFallback.size_human}`;
        asrModelSelect.appendChild(fbOpt);
      }
      for (const m of asrModels) {
        const opt = document.createElement("option");
        opt.value = m.id;
        const stTxt = m.status === "disabled" ? t("asr.status_disabled") : t(`models.status.${m.status || "not_downloaded"}`);
        opt.textContent = `${m.name} (${stTxt})`;
        asrModelSelect.appendChild(opt);
      }
      const anyCatalogCached = asrModels.some((m) => m.status === "cached" || m.status === "ready");
      if (prev && Array.from(asrModelSelect.options).some((o) => o.value === prev)) {
        asrModelSelect.value = prev;
      } else if (!anyCatalogCached && cachedFallback && cachedFallback.repo_id) {
        asrModelSelect.value = cachedFallback.repo_id;
      } else if (activeAsrId && asrModels.some((m) => m.id === activeAsrId)) {
        asrModelSelect.value = activeAsrId;
      }
    }

    if (!asrCardsEl) return;
    asrCardsEl.innerHTML = "";
    const asrOn = featureFlags.feature_asr_enabled !== false;
    for (const m of asrModels) {
      const row = document.createElement("div");
      row.className = `tr-asr-mini-item${m.active ? " active" : ""}`;

      const meta = document.createElement("div");
      meta.className = "list-meta";
      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = m.name;
      const sub = document.createElement("div");
      sub.className = "list-sub";
      const spd = document.createElement("span");
      spd.className = "badge";
      spd.textContent = `${t("asr.speed")}: ${t(`asr.tiers.${m.speed_tier || "fast"}`)}`;
      const mem = document.createElement("span");
      mem.className = "badge";
      mem.textContent = `${m.vram_req}`;
      const st = document.createElement("span");
      st.className = m.status === "ready" ? "badge-ok" : "badge";
      st.textContent = m.status === "disabled" ? t("asr.status_disabled") : t(`models.status.${m.status || "not_downloaded"}`);
      sub.append(spd, mem, st);
      meta.append(title, sub);

      const act = document.createElement("button");
      act.type = "button";
      const isCached = m.status === "cached" || m.status === "ready";
      act.className = isCached ? "btn" : "btn btn-primary";
      act.disabled = !asrOn || m.status === "downloading";
      act.textContent = isCached ? (m.active ? t("models.active_asr") : t("models.use_asr")) : t("models.download_now");
      act.addEventListener("click", async () => {
        if (isCached) {
          try {
            await api("POST", "/api/asr/select", { model_id: m.id });
            onToast(t("models.asr_selected_ok"), "ok");
            await refresh();
          } catch (err) {
            onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
          }
        } else if (onTriggerAsrDownload) {
          await onTriggerAsrDownload(m.id);
        } else if (onOpenModels) {
          onOpenModels();
        }
      });

      row.append(meta, act);
      asrCardsEl.appendChild(row);
    }
  }

  function renderVoicesSelect() {
    if (!profSelect) return;
    const prev = profSelect.value;
    profSelect.innerHTML = "";
    if (!voices.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = t("lab.no_profiles");
      profSelect.appendChild(opt);
      return;
    }
    for (const v of voices) {
      const opt = document.createElement("option");
      opt.value = v.id;
      opt.textContent = v.name;
      profSelect.appendChild(opt);
    }
    if (prev && voices.some((v) => v.id === prev)) profSelect.value = prev;
  }

  function renderResult(res) {
    lastResult = res;
    if (!res) return;
    if (outputText) {
      outputText.value = res.text || "";
      updateTextStats();
    }
    if (profConfirm) profConfirm.checked = false;
    if (profLangSelect && ["tr", "en", "de"].includes(res.detected_language)) {
      profLangSelect.value = res.detected_language;
    }

    if (metaStrip) {
      metaStrip.innerHTML = "";
      const badges = [
        `${t("studio.language")}: ${(res.detected_language || "-").toUpperCase()}`,
        `${res.model_name || res.backend || "-"}`,
        res.duration !== undefined ? formatDuration(res.duration) : "-",
      ];
      if (res.quality && res.quality.snr_db !== undefined) {
        badges.push(`SNR ${res.quality.snr_db} dB`);
      }
      if (res.vram_released) {
        badges.push(t("workflow.vram_freed"));
      }
      for (const txt of badges) {
        const b = document.createElement("span");
        b.className = "badge";
        b.textContent = txt;
        metaStrip.appendChild(b);
      }
      metaStrip.classList.remove("hidden");
    }

    const segs = res.segments || [];
    if (segmentsWrap && segmentsList) {
      segmentsList.innerHTML = "";
      if (segs.length) {
        if (segmentsStatus) {
          const flagged = Number(res.flagged_count || 0);
          segmentsStatus.className = flagged > 0 ? "badge-warn" : "badge-ok";
          segmentsStatus.textContent = flagged > 0
            ? t("workflow.flagged_badge", { count: flagged })
            : t("workflow.all_clean_badge");
        }
        for (const sg of segs) {
          const row = document.createElement("div");
          row.className = `segment-item${sg.flagged ? " flagged" : ""}`;
          const head = document.createElement("div");
          head.className = "field-row";
          const ts = document.createElement("span");
          ts.className = "value-mono muted";
          ts.textContent = `${Number(sg.start || 0).toFixed(1)}s – ${Number(sg.end || 0).toFixed(1)}s · SNR ${sg.snr_db ?? "-"} dB`;
          head.appendChild(ts);
          if (sg.flagged && Array.isArray(sg.flag_reasons) && sg.flag_reasons.length) {
            const fb = document.createElement("span");
            fb.className = "badge-warn";
            fb.textContent = sg.flag_reasons.map((r) => t(`workflow.flag_${r}`)).join(", ");
            head.appendChild(fb);
          }
          const body = document.createElement("div");
          body.textContent = sg.text || "-";
          row.append(head, body);
          segmentsList.appendChild(row);
        }
        segmentsWrap.classList.remove("hidden");
      } else {
        segmentsWrap.classList.add("hidden");
      }
    }

    const mp = res.matched_profile;
    if (matchedBox) {
      if (mp && mp.id) {
        if (matchedName) matchedName.textContent = mp.name;
        if (matchedSim) {
          matchedSim.textContent = t("transcribe.match_similarity", { pct: mp.similarity_pct ?? 0 });
        }
        matchedBox.classList.remove("hidden");
      } else {
        matchedBox.classList.add("hidden");
      }
    }
  }

  function setModelsData(data) {
    if (!data) return;
    if (Array.isArray(data.asr_models)) {
      asrModels = data.asr_models;
    }
    if (data.active_asr_model_id !== undefined) {
      activeAsrId = data.active_asr_model_id || "";
    }
    const act = asrModels.find((m) => m.active);
    activeAsrName = act ? act.name : (data.active_asr_model || "-");
    if (data.asr_enabled !== undefined) {
      featureFlags.feature_asr_enabled = Boolean(data.asr_enabled);
    }
    syncFeatureState();
    renderAsrPicker();
  }

  function setFeatureFlags(flags) {
    if (flags && typeof flags === "object") {
      featureFlags = { ...featureFlags, ...flags };
    }
    syncFeatureState();
    renderAsrPicker();
  }

  function setVoices(list) {
    voices = Array.isArray(list) ? list : [];
    renderVoicesSelect();
  }

  async function refresh() {
    try {
      const res = await api("GET", "/api/asr/models");
      asrModels = res.models || [];
      cachedFallback = res.cached_asr_fallback || null;
      activeAsrId = res.active_asr_model_id || "";
      featureFlags.feature_asr_enabled = res.enabled !== false;
      featureFlags.feature_asr_alignment = res.alignment_enabled !== false;
      const act = asrModels.find((m) => m.active);
      activeAsrName = act ? act.name : (res.active_asr_model || "-");
      syncFeatureState();
      renderAsrPicker();
    } catch {
      // keep existing UI state on transient failure
    }
  }

  function refreshLabels() {
    updateTextStats();
    syncFeatureState();
    renderAsrPicker();
    renderVoicesSelect();
    if (recordBtn) recordBtn.textContent = recorder.isRecording() ? t("lab.stop") : t("lab.record");
    if (audioPlayer) audioPlayer.refreshLabels();
    if (lastResult) renderResult(lastResult);
  }

  // Event bindings
  if (dropzone && fileInput) {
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
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0]) {
        setFile(ev.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        setFile(fileInput.files[0]);
        fileInput.value = "";
      }
    });
  }

  if (clearFileBtn) {
    clearFileBtn.addEventListener("click", () => setFile(null));
  }

  if (recordBtn) {
    recordBtn.addEventListener("click", async () => {
      if (recorder.isRecording()) {
        const file = await recorder.stop();
        recordBtn.textContent = t("lab.record");
        if (recordTimer) recordTimer.classList.add("hidden");
        if (file) setFile(file);
      } else {
        try {
          await recorder.start();
          recordBtn.textContent = t("lab.stop");
          if (recordTimer) recordTimer.classList.remove("hidden");
        } catch {
          // handled via onError
        }
      }
    });
  }

  langBtns.forEach((b) => b.addEventListener("click", () => setLang(b.dataset.tlang)));
  profModeBtns.forEach((b) => b.addEventListener("click", () => setProfMode(b.dataset.pmode)));

  if (openSettingsBtn && onOpenSettings) {
    openSettingsBtn.addEventListener("click", onOpenSettings);
  }
  if (manageAsrBtn && onOpenModels) {
    manageAsrBtn.addEventListener("click", onOpenModels);
  }

  if (outputText) {
    outputText.addEventListener("input", updateTextStats);
  }

  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      if (!selectedFile) {
        onToast(t("errors.no_audio"), "error");
        return;
      }
      runBtn.disabled = true;
      runBtn.textContent = t("workflow.transcribing");
      if (progressEl) progressEl.classList.remove("hidden");
      try {
        const fd = new FormData();
        fd.append("file", selectedFile);
        if (selectedLang && selectedLang !== "auto") {
          fd.append("language", selectedLang);
        } else {
          fd.append("language", "auto");
        }
        if (asrModelSelect && asrModelSelect.value) {
          fd.append("model_id", asrModelSelect.value);
        }
        const res = await api("POST", "/api/asr/transcribe", fd);
        renderResult(res);
        onToast(t("transcribe.done"), "ok");
      } catch (err) {
        onToast(t(`errors.${err.code || "asr_error"}`), "error");
      } finally {
        if (progressEl) progressEl.classList.add("hidden");
        runBtn.disabled = featureFlags.feature_asr_enabled === false;
        runBtn.textContent = t("workflow.transcribe_btn");
      }
    });
  }

  if (copyBtn && outputText) {
    copyBtn.addEventListener("click", async () => {
      const txt = outputText.value.trim();
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        onToast(t("studio.copied"), "ok");
      } catch {
        onToast(t("studio.copied"), "ok");
      }
    });
  }

  if (downloadTxtBtn && outputText) {
    downloadTxtBtn.addEventListener("click", () => {
      const txt = outputText.value.trim();
      if (!txt) {
        onToast(t("errors.text_required"), "error");
        return;
      }
      const stem = selectedFile ? selectedFile.name.replace(/\.[^.]+$/, "") : "desifre";
      triggerDownload(`${stem}.txt`, txt, "text/plain;charset=utf-8");
    });
  }

  if (downloadSrtBtn && outputText) {
    downloadSrtBtn.addEventListener("click", () => {
      const segs = (lastResult && lastResult.segments) || [];
      const txt = outputText.value.trim();
      if (!segs.length && !txt) {
        onToast(t("errors.text_required"), "error");
        return;
      }
      const blocks = segs.length
        ? segs.map((sg, i) => `${i + 1}\n${formatSrtTime(sg.start)} --> ${formatSrtTime(sg.end)}\n${sg.text || ""}\n`)
        : [`1\n00:00:00,000 --> 00:00:05,000\n${txt}\n`];
      const stem = selectedFile ? selectedFile.name.replace(/\.[^.]+$/, "") : "desifre";
      triggerDownload(`${stem}.srt`, blocks.join("\n"), "application/x-subrip;charset=utf-8");
    });
  }

  if (sendStudioBtn && outputText && onSendToStudio) {
    sendStudioBtn.addEventListener("click", () => {
      const txt = outputText.value.trim();
      if (!txt) {
        onToast(t("errors.text_required"), "error");
        return;
      }
      const matchedId = (lastResult && lastResult.matched_profile && lastResult.matched_profile.id) || "";
      onSendToStudio(txt, matchedId);
    });
  }

  if (matchedEnhanceBtn) {
    matchedEnhanceBtn.addEventListener("click", () => {
      const id = lastResult && lastResult.matched_profile && lastResult.matched_profile.id;
      if (id) {
        setProfMode("enhance", id);
        if (profSaveBtn) profSaveBtn.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
  }

  if (matchedStudioBtn && onSendToStudio) {
    matchedStudioBtn.addEventListener("click", () => {
      const id = (lastResult && lastResult.matched_profile && lastResult.matched_profile.id) || "";
      const txt = (outputText && outputText.value.trim()) || "";
      onSendToStudio(txt, id);
    });
  }

  if (profSaveBtn) {
    profSaveBtn.addEventListener("click", async () => {
      if (!selectedFile) {
        onToast(t("errors.no_audio"), "error");
        return;
      }
      const alignReq = featureFlags.feature_asr_alignment !== false;
      if (alignReq && profConfirm && !profConfirm.checked) {
        onToast(t("errors.transcript_confirmation_required"), "error");
        return;
      }
      const fd = new FormData();
      fd.append("files", selectedFile);
      const refText = (outputText && outputText.value.trim()) || "";
      if (refText) fd.append("ref_text", refText);
      fd.append("transcript_confirmed", (profConfirm && profConfirm.checked) ? "true" : "false");

      profSaveBtn.disabled = true;
      if (profResult) profResult.classList.add("hidden");
      try {
        if (profMode === "new") {
          const name = (profNameInput && profNameInput.value.trim()) || "";
          if (!name) {
            onToast(t("errors.name_required"), "error");
            return;
          }
          fd.append("name", name);
          fd.append("gender", (profGenderSelect && profGenderSelect.value) || "male");
          fd.append("language", (profLangSelect && profLangSelect.value) || "tr");
          const created = await api("POST", "/api/voices", fd);
          if (profResult) {
            profResult.textContent = `${t("lab.saved")}: ${created.name}`;
            profResult.classList.remove("hidden");
          }
          if (profNameInput) profNameInput.value = "";
          onToast(t("lab.saved"), "ok");
        } else {
          const vid = (profSelect && profSelect.value) || "";
          if (!vid) {
            onToast(t("errors.voice_not_found"), "error");
            return;
          }
          const updated = await api("POST", `/api/voices/${encodeURIComponent(vid)}/enhance`, fd);
          if (profResult) {
            profResult.textContent = `${t("lab.updated")}: ${updated.name}`;
            profResult.classList.remove("hidden");
          }
          onToast(t("lab.updated"), "ok");
        }
        if (onVoicesRefresh) await onVoicesRefresh();
      } catch (err) {
        onToast(t(`errors.${err.code || "engine_error"}`), "error");
      } finally {
        profSaveBtn.disabled = false;
      }
    });
  }

  updateTextStats();
  syncFeatureState();
  renderVoicesSelect();
  renderAsrPicker();

  return { refresh, refreshLabels, setVoices, setModelsData, setFeatureFlags };
}
