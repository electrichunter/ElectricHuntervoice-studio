import { api } from "./api.js";
import { t } from "./i18n.js";

function formatEta(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return "-";
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function tierLabel(tier) {
  return t(`models.tiers.${tier}`);
}

function statusLabel(status) {
  return t(`models.status.${status}`);
}

export function initModels({ onToast, onModelReady, onDataChanged, onVoicesRefresh, onOpenSettings }) {
  const modal = document.getElementById("model-modal");
  const closeBtn = document.getElementById("model-modal-close");
  const cardsEl = document.getElementById("model-cards");
  const asrCardsEl = document.getElementById("asr-model-cards");
  const asrSectionBadge = document.getElementById("asr-section-badge");
  const asrDisabledNotice = document.getElementById("asr-disabled-notice");
  const startBtn = document.getElementById("model-start-btn");
  const detectedBox = document.getElementById("detected-local-box");
  const detectedList = document.getElementById("detected-local-list");
  const cachePathEl = document.getElementById("hf-cache-path");
  const cacheSummaryEl = document.getElementById("hf-cache-summary");
  const importPathInput = document.getElementById("modal-import-path");
  const importNameInput = document.getElementById("modal-import-name");
  const importBtn = document.getElementById("modal-import-btn");

  const dlPanel = document.getElementById("download-panel");
  const dlTitle = document.getElementById("dl-model-title");
  const dlBadge = document.getElementById("dl-state-badge");
  const dlFill = document.getElementById("dl-progress-fill");
  const dlPercent = document.getElementById("dl-percent");
  const dlFiles = document.getElementById("dl-files");
  const dlBytes = document.getElementById("dl-bytes");
  const dlSpeed = document.getElementById("dl-speed");
  const dlCurrent = document.getElementById("dl-current-file");
  const dlWarnings = document.getElementById("dl-warnings");
  const dlCancelBtn = document.getElementById("dl-cancel-btn");
  const dlRetryBtn = document.getElementById("dl-retry-btn");
  const openSettingsBtn = document.getElementById("modal-open-settings-btn");

  let data = null;
  let selectedId = "";
  let eventSource = null;
  let lastFailedId = "";
  let lastFailedCategory = "tts";
  let scrolledForDownload = false;

  function isDownloadingState(st) {
    return st === "queued" || st === "downloading";
  }

  function openModal() {
    modal.classList.remove("hidden");
    if (data) {
      closeBtn.classList.toggle("hidden", !data.setup_complete);
    }
  }

  function closeModal() {
    if (data && !data.setup_complete) return;
    modal.classList.add("hidden");
  }

  function scrollToDownloadPanel() {
    if (!dlPanel) return;
    dlPanel.classList.remove("hidden");
    requestAnimationFrame(() => {
      dlPanel.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  function stopStream() {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
  }

  function renderTelemetry(snap) {
    if (!snap || snap.state === "idle") {
      dlPanel.classList.add("hidden");
      scrolledForDownload = false;
      return;
    }
    dlPanel.classList.remove("hidden");
    const tierTxt = snap.tier ? ` (${tierLabel(snap.tier)})` : "";
    dlTitle.textContent = `${snap.model_name || snap.repo_id}${tierTxt}`;
    dlBadge.textContent = t(`download.states.${snap.state}`);
    const pct = Math.max(0, Math.min(100, Number(snap.percent || 0)));
    dlFill.style.width = `${pct}%`;
    dlPercent.textContent = `${pct.toFixed(1)}%`;
    dlFiles.textContent = `${snap.files_done || 0} / ${snap.files_total || 0}`;
    dlBytes.textContent = `${snap.transferred_human || "0 MB"} / ${snap.total_human || "0 MB"}`;
    dlSpeed.textContent = `${Number(snap.speed_mbps || 0).toFixed(2)} MB/s · ${formatEta(snap.eta_seconds)}`;
    dlCurrent.textContent = snap.current_file || "";

    const warns = Array.isArray(snap.warnings) ? snap.warnings.slice() : [];
    dlWarnings.innerHTML = "";
    if (snap.error_code) {
      const ep = document.createElement("p");
      ep.textContent = t(`errors.${snap.error_code}`);
      dlWarnings.appendChild(ep);
    }
    for (const w of warns) {
      const wp = document.createElement("p");
      wp.textContent = t(`warnings.${w}`);
      dlWarnings.appendChild(wp);
    }
    dlWarnings.classList.toggle("hidden", dlWarnings.childElementCount === 0);

    const active = isDownloadingState(snap.state);
    if (active && !scrolledForDownload) {
      scrolledForDownload = true;
      scrollToDownloadPanel();
    } else if (!active) {
      scrolledForDownload = false;
    }
    dlCancelBtn.classList.toggle("hidden", !active);
    dlRetryBtn.classList.toggle("hidden", snap.state !== "error" && snap.state !== "cancelled");
    startBtn.disabled = active;
  }

  function startStream() {
    stopStream();
    eventSource = new EventSource("/api/models/download/stream");
    eventSource.onmessage = async (ev) => {
      let snap;
      try {
        snap = JSON.parse(ev.data);
      } catch {
        return;
      }
      renderTelemetry(snap);

      if (snap.state === "error" || snap.state === "cancelled") {
        lastFailedId = snap.model_id || lastFailedId;
        lastFailedCategory = snap.category || lastFailedCategory;
        stopStream();
        await refresh(false);
        if (snap.state === "error") {
          onToast(t(`errors.${snap.error_code || "download_error"}`), "error");
        }
      } else if (snap.state === "done") {
        stopStream();
        await refresh(false);
        if (snap.category === "asr") {
          onToast(t("models.asr_selected_ok"), "ok");
          return;
        }
        const dlModel = data && (data.models || []).find((x) => x.id === snap.model_id);
        if (dlModel && !dlModel.runtime_available) {
          onToast(t("models.downloaded_needs_pkg", { name: dlModel.name }), "error");
        } else {
          onToast(t("download.completed"), "ok");
        }
        modal.classList.add("hidden");
        if (onModelReady) onModelReady(data);
      }
    };
    eventSource.onerror = () => {
      // EventSource retries automatically unless closed
    };
  }

  function updateStartBtnLabel() {
    if (!data) return;
    const m = (data.models || []).find((x) => x.id === selectedId);
    if (m && (m.status === "cached" || m.status === "ready")) {
      startBtn.textContent = t("models.use_selected");
    } else {
      startBtn.textContent = t("models.download_and_start");
    }
  }

  function kvLine(label, value) {
    const row = document.createElement("div");
    row.className = "kv-row";
    const k = document.createElement("span");
    k.className = "kv-key";
    k.textContent = label;
    const v = document.createElement("span");
    v.className = "kv-val value-mono";
    v.textContent = value;
    row.append(k, v);
    return row;
  }

  async function handleAddProfile(item) {
    try {
      await api("POST", "/api/voices/from-model", {
        model_path: item.local_path || item.path,
        name: item.name,
      });
      onToast(t("lab.saved"), "ok");
      if (onVoicesRefresh) await onVoicesRefresh();
    } catch (err) {
      onToast(t(`errors.${err.code || "invalid_model_dir"}`), "error");
    }
  }

  async function handleSelectAsr(payload) {
    const body = typeof payload === "string" ? { repo_id: payload } : payload;
    try {
      const res = await api("POST", "/api/asr/select", body);
      await refresh(false);
      if (onDataChanged) onDataChanged(data);
      onToast(t("models.asr_selected_ok"), "ok");
      return res;
    } catch (err) {
      onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
      return null;
    }
  }

  function renderAsrCards() {
    if (!asrCardsEl || !data) return;
    asrCardsEl.innerHTML = "";
    const asrModels = data.asr_models || [];
    const asrEnabled = data.asr_enabled !== false;

    if (asrDisabledNotice) {
      asrDisabledNotice.classList.toggle("hidden", asrEnabled);
    }
    if (asrSectionBadge) {
      asrSectionBadge.className = asrEnabled ? "badge-ok" : "badge";
      asrSectionBadge.textContent = asrEnabled ? t("features.on") : t("asr.status_disabled");
    }

    for (const m of asrModels) {
      const card = document.createElement("div");
      card.className = `model-card${m.active ? " selected" : ""}${!asrEnabled ? " asr-card-disabled" : ""}`;

      const head = document.createElement("div");
      head.className = "model-card-head";
      const memBadge = document.createElement("span");
      memBadge.className = "badge";
      memBadge.textContent = t(`asr.${m.memory_label_key || "low_mem_fast"}`);

      const statusBadge = document.createElement("span");
      const stKey = m.status || "not_downloaded";
      statusBadge.className = stKey === "ready" ? "badge-ok" : "badge";
      statusBadge.textContent = stKey === "disabled" ? t("asr.status_disabled") : statusLabel(stKey);
      head.append(memBadge, statusBadge);

      const title = document.createElement("h3");
      title.className = "model-card-title";
      title.textContent = m.name;

      const repo = document.createElement("div");
      repo.className = "model-card-repo";
      repo.textContent = m.repo_id;

      const badges = document.createElement("div");
      badges.className = "btn-row";
      if (m.low_vram_warning) {
        const warn = document.createElement("span");
        warn.className = "badge-warn";
        warn.textContent = t("models.low_vram_warn");
        badges.appendChild(warn);
      }
      if (!m.runtime_available && m.fallback_available) {
        const fb = document.createElement("span");
        fb.className = "badge";
        fb.textContent = t("asr.fallback_ready");
        badges.appendChild(fb);
      }

      const kv = document.createElement("div");
      kv.className = "kv-list";
      kv.append(
        kvLine(t("asr.speed"), t(`asr.tiers.${m.speed_tier || "fast"}`)),
        kvLine(t("asr.accuracy"), t(`asr.tiers.${m.accuracy_tier || "high"}`)),
        kvLine(t("asr.memory"), `${m.vram_req} · ${m.size_gb} GB`),
        kvLine(t("asr.languages"), m.languages || "-"),
        kvLine(t("asr.usage"), t(`asr.${m.usage_key || "asr_usage_small"}`)),
      );

      const actRow = document.createElement("div");
      actRow.className = "btn-row btn-end";
      const isCached = m.status === "cached" || m.status === "ready";
      if (m.cached_bytes > 0 && m.status !== "downloading") {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger";
        delBtn.textContent = t("models.delete");
        delBtn.addEventListener("click", async () => {
          await handleDeleteModel({
            modelId: m.id,
            repoId: m.repo_id,
            name: m.name,
            size: m.cached_human || `${m.size_gb} GB`,
          });
        });
        actRow.appendChild(delBtn);
      }

      const actBtn = document.createElement("button");
      actBtn.type = "button";
      actBtn.className = isCached ? "btn" : "btn btn-primary";
      actBtn.disabled = !asrEnabled || m.status === "downloading";
      actBtn.textContent = isCached ? (m.active ? t("models.active_asr") : t("models.use_asr")) : t("models.download_now");
      actBtn.addEventListener("click", async () => {
        if (isCached) {
          await handleSelectAsr({ model_id: m.id });
        } else {
          await triggerDownload(m.id, true);
        }
      });
      actRow.appendChild(actBtn);

      card.append(head, title, repo);
      if (badges.childElementCount > 0) card.appendChild(badges);
      card.append(kv, actRow);
      asrCardsEl.appendChild(card);
    }
  }

  async function handleOpenFolder(folderPath) {
    try {
      await api("POST", "/api/models/open-folder", { path: folderPath });
    } catch (err) {
      onToast(t(`errors.${err.code || "invalid_model_dir"}`), "error");
    }
  }

  async function handleDeleteModel({ modelId = null, repoId = null, name = "", size = "" }) {
    const msg = t("models.confirm_delete", { name: name || repoId || modelId, size: size || "0 MB" });
    if (!window.confirm(msg)) return;
    try {
      const res = await api("POST", "/api/models/delete", {
        model_id: modelId,
        repo_id: repoId,
      });
      data = res.models;
      renderDetected();
      renderCards();
      renderAsrCards();
      if (onDataChanged) onDataChanged(data);
      onToast(t("models.deleted_ok", { size: res.freed_human || "0 MB" }), "ok");
    } catch (err) {
      onToast(t(`errors.${err.code || "download_error"}`), "error");
    }
  }

  function renderDetected() {
    if (!data) return;
    const info = data.cache_info || {};
    cachePathEl.textContent = info.path || "-";
    cacheSummaryEl.textContent = `${t("models.cache_total")}: ${info.all_detected_human || info.total_human || "0 MB"}`;

    detectedList.innerHTML = "";
    const items = data.detected_local || [];
    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = t("models.detected_empty");
      detectedList.appendChild(empty);
      return;
    }

    for (const item of items) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";
      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = item.name;
      const sub = document.createElement("div");
      sub.className = "list-sub";
      const srcBadge = document.createElement("span");
      srcBadge.className = "badge";
      srcBadge.textContent = item.source === "local_dir" ? t("models.source_local") : t("models.source_cache");
      sub.appendChild(srcBadge);

      if (item.partial) {
        const pb = document.createElement("span");
        pb.className = "badge-warn";
        pb.textContent = t("models.partial_cache");
        sub.appendChild(pb);
      } else if (item.role === "asr") {
        const rb = document.createElement("span");
        rb.className = "badge";
        rb.textContent = item.asr_supported ? t("models.role_asr") : t("models.role_asr_fw");
        sub.appendChild(rb);
      }

      const sz = document.createElement("span");
      sz.className = "value-mono";
      sz.textContent = item.size_human;
      sub.appendChild(sz);
      meta.append(title, sub);
      row.appendChild(meta);

      const actions = document.createElement("div");
      actions.className = "btn-row";

      if (item.source === "local_dir") {
        const profBtn = document.createElement("button");
        profBtn.type = "button";
        profBtn.className = "btn";
        profBtn.textContent = t("models.add_profile");
        profBtn.addEventListener("click", () => handleAddProfile(item));
        actions.appendChild(profBtn);
      }

      if (item.action === "use" && item.selectable) {
        const useBtn = document.createElement("button");
        useBtn.type = "button";
        useBtn.className = "btn";
        useBtn.textContent = t("models.use_now");
        useBtn.addEventListener("click", async () => {
          await handleSelect({
            model_id: item.local_path ? null : item.model_id,
            local_path: item.local_path || null,
          });
        });
        actions.appendChild(useBtn);
      } else if (item.action === "download" && item.model_id) {
        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = "btn btn-primary";
        dlBtn.textContent = t("models.download_now");
        dlBtn.addEventListener("click", async () => {
          selectedId = item.model_id;
          renderCards();
          await triggerDownload(item.model_id);
        });
        actions.appendChild(dlBtn);
      } else if (item.action === "use_asr") {
        if (item.asr_active) {
          const actBadge = document.createElement("span");
          actBadge.className = "badge";
          actBadge.textContent = t("models.active_asr");
          actions.appendChild(actBadge);
        } else {
          const asrBtn = document.createElement("button");
          asrBtn.type = "button";
          asrBtn.className = "btn";
          asrBtn.textContent = t("models.use_asr");
          asrBtn.addEventListener("click", () => handleSelectAsr(item.repo_id));
          actions.appendChild(asrBtn);
        }
      }

      const openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "btn";
      openBtn.textContent = t("models.open_folder");
      openBtn.addEventListener("click", () => handleOpenFolder(item.path));
      actions.appendChild(openBtn);

      if (item.deletable) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger";
        delBtn.textContent = t("models.delete");
        delBtn.addEventListener("click", () =>
          handleDeleteModel({
            modelId: item.model_id || null,
            repoId: item.repo_id || null,
            name: item.name,
            size: item.size_human,
          }),
        );
        actions.appendChild(delBtn);
      }

      row.appendChild(actions);
      detectedList.appendChild(row);
    }
    detectedBox.classList.remove("hidden");
  }

  function renderCards() {
    if (!data) return;
    cardsEl.innerHTML = "";
    const models = data.models || [];
    for (const m of models) {
      const card = document.createElement("div");
      card.className = `model-card${m.id === selectedId ? " selected" : ""}`;
      card.dataset.modelId = m.id;
      card.setAttribute("role", "button");
      card.setAttribute("tabindex", "0");

      const head = document.createElement("div");
      head.className = "model-card-head";

      const tierBadge = document.createElement("span");
      tierBadge.className = "badge";
      tierBadge.textContent = tierLabel(m.tier);

      const statusBadge = document.createElement("span");
      statusBadge.className = "badge";
      statusBadge.textContent = statusLabel(m.status);

      head.append(tierBadge, statusBadge);

      const title = document.createElement("h3");
      title.className = "model-card-title";
      title.textContent = m.name;

      const repo = document.createElement("div");
      repo.className = "model-card-repo";
      repo.textContent = m.repo_id;

      const badges = document.createElement("div");
      badges.className = "btn-row";
      if (m.scores && m.scores.overall !== undefined) {
        const sb = document.createElement("span");
        sb.className = "delta-badge";
        sb.textContent = `${t("models.score")}: ${m.scores.overall}/100`;
        badges.appendChild(sb);
      }
      if (m.low_vram_warning) {
        const warn = document.createElement("span");
        warn.className = "badge-warn";
        warn.textContent = t("models.low_vram_warn");
        badges.appendChild(warn);
      }

      const kv = document.createElement("div");
      kv.className = "kv-list";
      kv.append(
        kvLine(t("models.size"), `${m.size_gb} GB`),
        kvLine(t("models.vram_clone"), m.vram_clone),
        kvLine(t("models.vram_gen"), m.vram_gen),
        kvLine(t("models.min_record"), `${m.min_record_sec}s (${m.rec_record_sec}s)`),
        kvLine(t("models.usage"), t(`models.usage_${m.id}`)),
      );
      if (m.scores) {
        kv.appendChild(
          kvLine(
            t("models.score_breakdown"),
            `${t("models.score_numbers")}: ${m.scores.numbers} · ${t("models.score_pron")}: ${m.scores.pronunciation} · ${t("models.score_prosody")}: ${m.scores.prosody}`,
          ),
        );
      }
      if (m.specs) {
        kv.appendChild(
          kvLine(
            t("models.specs"),
            `${m.specs.params} · ${m.specs.sample_rate} · RTF ${m.specs.rtf}`,
          ),
        );
      }

      let pkgBox = null;
      if (!m.runtime_available) {
        pkgBox = document.createElement("div");
        pkgBox.className = "pkg-box";
        const pt = document.createElement("strong");
        pt.textContent = `${t("models.runtime_missing")}: ${m.runtime_pkg || m.runtime}`;
        const pd = document.createElement("span");
        pd.className = "muted";
        pd.textContent = t("models.pkg_desc");
        const cmdWrap = document.createElement("div");
        cmdWrap.className = "pkg-cmd";
        const code = document.createElement("span");
        code.textContent = m.pip_hint;
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn";
        copyBtn.textContent = t("studio.copy");
        copyBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          try {
            await navigator.clipboard.writeText(m.pip_hint);
            onToast(t("studio.copied"), "ok");
          } catch {
            onToast(m.pip_hint, "ok");
          }
        });
        cmdWrap.append(code, copyBtn);
        pkgBox.append(pt, pd, cmdWrap);
      }

      const actRow = document.createElement("div");
      actRow.className = "btn-row btn-end";
      if (m.cached_bytes > 0 && m.status !== "downloading") {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger";
        delBtn.textContent = t("models.delete");
        delBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          await handleDeleteModel({
            modelId: m.id,
            repoId: m.repo_id,
            name: m.name,
            size: m.cached_human || `${m.size_gb} GB`,
          });
        });
        actRow.appendChild(delBtn);
      }
      const actBtn = document.createElement("button");
      actBtn.type = "button";
      const isReadyOrCached = m.status === "cached" || m.status === "ready";
      actBtn.className = isReadyOrCached ? "btn" : "btn btn-primary";
      actBtn.textContent = isReadyOrCached ? t("models.use_now") : t("models.download_now");
      actBtn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        selectedId = m.id;
        renderCards();
        updateStartBtnLabel();
        if (isReadyOrCached) {
          await handleSelect({ model_id: m.id });
        } else {
          await triggerDownload(m.id);
        }
      });
      actRow.appendChild(actBtn);

      card.append(head, title, repo);
      if (badges.childElementCount > 0) card.appendChild(badges);
      card.appendChild(kv);
      if (pkgBox) card.appendChild(pkgBox);
      card.appendChild(actRow);

      const pick = () => {
        selectedId = m.id;
        renderCards();
        updateStartBtnLabel();
      };
      card.addEventListener("click", pick);
      card.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          pick();
        }
      });

      cardsEl.appendChild(card);
    }
    updateStartBtnLabel();
  }

  async function handleSelect(payload) {
    startBtn.disabled = true;
    try {
      const res = await api("POST", "/api/models/select", payload);
      data = res.models;
      selectedId = res.selected.model_id || selectedId;
      renderDetected();
      renderCards();
      closeBtn.classList.toggle("hidden", !data.setup_complete);
      if (onDataChanged) onDataChanged(data);
      if (res.selected && !res.selected.runtime_available) {
        onToast(t("errors.runtime_not_installed"), "error");
      } else {
        onToast(t("models.selected_ok"), "ok");
      }
      modal.classList.add("hidden");
      if (onModelReady) onModelReady(data);
    } catch (err) {
      onToast(t(`errors.${err.code || "download_error"}`), "error");
    } finally {
      startBtn.disabled = false;
    }
  }

  async function triggerDownload(modelId, isAsr = false) {
    if (!modelId) return;
    if (!isAsr) selectedId = modelId;
    openModal();
    scrolledForDownload = false;
    startBtn.disabled = true;
    try {
      const url = isAsr ? "/api/asr/download" : "/api/models/download";
      const snap = await api("POST", url, { model_id: modelId });
      renderTelemetry(snap);
      scrollToDownloadPanel();
      scrolledForDownload = true;
      startStream();
    } catch (err) {
      startBtn.disabled = false;
      onToast(t(`errors.${err.code || "download_error"}`), "error");
    }
  }

  async function refresh(autoOpen = true) {
    try {
      data = await api("GET", "/api/models");
    } catch {
      return null;
    }

    if (!selectedId) {
      if (data.active_model_id && data.models.some((m) => m.id === data.active_model_id)) {
        selectedId = data.active_model_id;
      } else {
        const cached = data.models.find((m) => m.runtime_available && (m.status === "cached" || m.status === "ready"));
        selectedId = (cached && cached.id) || "mid2";
      }
    }

    closeBtn.classList.toggle("hidden", !data.setup_complete);
    renderDetected();
    renderCards();
    renderAsrCards();
    renderTelemetry(data.download);

    if (onDataChanged) onDataChanged(data);

    if (data.download && isDownloadingState(data.download.state)) {
      startStream();
      if (autoOpen) openModal();
      return data;
    }

    const activeEntry = data.models.find((m) => m.id === data.active_model_id);
    const activeMissing = Boolean(activeEntry && activeEntry.status === "not_downloaded");
    if (autoOpen && (!data.setup_complete || activeMissing)) {
      openModal();
    }
    return data;
  }

  if (importBtn) {
    importBtn.addEventListener("click", async () => {
      const pathStr = (importPathInput && importPathInput.value.trim()) || "";
      const nameStr = (importNameInput && importNameInput.value.trim()) || "";
      if (!pathStr) {
        onToast(t("errors.invalid_model_dir"), "error");
        return;
      }
      importBtn.disabled = true;
      try {
        const res = await api("POST", "/api/models/import", {
          path: pathStr,
          name: nameStr || undefined,
          add_as_profile: true,
        });
        data = res.models;
        if (importPathInput) importPathInput.value = "";
        if (importNameInput) importNameInput.value = "";
        renderDetected();
        renderCards();
        if (onDataChanged) onDataChanged(data);
        if (onVoicesRefresh) await onVoicesRefresh();
        onToast(t("lab.saved"), "ok");
      } catch (err) {
        onToast(t(`errors.${err.code || "invalid_model_dir"}`), "error");
      } finally {
        importBtn.disabled = false;
      }
    });
  }

  startBtn.addEventListener("click", async () => {
    if (!data || !selectedId) return;
    const m = (data.models || []).find((x) => x.id === selectedId);
    if (m && (m.status === "cached" || m.status === "ready")) {
      await handleSelect({ model_id: m.id });
    } else {
      await triggerDownload(selectedId);
    }
  });

  dlCancelBtn.addEventListener("click", async () => {
    try {
      const snap = await api("POST", "/api/models/download/cancel");
      renderTelemetry(snap);
    } catch (err) {
      onToast(t(`errors.${err.code || "download_error"}`), "error");
    }
  });

  dlRetryBtn.addEventListener("click", async () => {
    const id = lastFailedId || selectedId;
    if (id) await triggerDownload(id, lastFailedCategory === "asr");
  });

  closeBtn.addEventListener("click", closeModal);

  if (openSettingsBtn && onOpenSettings) {
    openSettingsBtn.addEventListener("click", () => {
      if (data && data.setup_complete) {
        modal.classList.add("hidden");
      } else {
        modal.classList.add("hidden");
      }
      onOpenSettings();
    });
  }

  function refreshLabels() {
    if (!data) return;
    renderDetected();
    renderCards();
    renderAsrCards();
    renderTelemetry(data.download);
  }

  return {
    refresh,
    openModal,
    closeModal,
    refreshLabels,
    handleSelect,
    triggerDownload,
    handleSelectAsr,
    handleOpenFolder,
  };
}
