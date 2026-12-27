import { api } from "./api.js";
import { t } from "./i18n.js";

function kvRow(key, value) {
  const row = document.createElement("div");
  row.className = "kv-row";
  const k = document.createElement("span");
  k.className = "kv-key";
  k.textContent = key;
  const v = document.createElement("span");
  v.className = "kv-val value-mono";
  v.textContent = value;
  row.append(k, v);
  return row;
}

export function initSystem({ onToast, onOpenModels, onEnvChanged, onFeaturesChanged }) {
  const hwList = document.getElementById("system-hw-list");
  const modelList = document.getElementById("system-model-list");
  const scoreTableWrap = document.getElementById("system-score-table");
  const sizeList = document.getElementById("system-size-list");
  const devSelect = document.getElementById("sys-device");
  const vramSelect = document.getElementById("sys-vram");
  const fmtSelect = document.getElementById("sys-format");
  const saveBtn = document.getElementById("sys-save-btn");
  const cacheBtn = document.getElementById("sys-cache-btn");
  const modelBtn = document.getElementById("sys-model-btn");
  const hfTokenLabelInput = document.getElementById("sys-hf-token-label");
  const hfTokenInput = document.getElementById("sys-hf-token");
  const hfTokenToggleBtn = document.getElementById("sys-hf-token-toggle");
  const hfTokenAddBtn = document.getElementById("sys-hf-token-add-btn");
  const hfTokensListEl = document.getElementById("sys-hf-tokens-list");
  const hfTokensCountEl = document.getElementById("sys-hf-tokens-count");
  const hfTokenStatus = document.getElementById("sys-hf-token-status");
  const hfTokenClearBtn = document.getElementById("sys-hf-token-clear");
  const hfCacheInput = document.getElementById("sys-hf-cache");
  const symlinkWarnSel = document.getElementById("sys-symlink-warn");
  const hfSaveBtn = document.getElementById("sys-hf-save-btn");
  const flagsListEl = document.getElementById("feature-flags-list");
  const flagsSummaryEl = document.getElementById("feature-flags-summary");

  const FEATURE_KEYS = [
    "feature_asr_enabled",
    "feature_pre_denoise",
    "feature_pre_vad_chunk",
    "feature_pre_loudness_norm",
    "feature_asr_alignment",
    "feature_text_norm",
    "feature_post_dsp",
    "feature_post_neural_enhance",
  ];

  let lastData = null;

  function renderFeatureFlags(settings) {
    if (!flagsListEl) return;
    flagsListEl.innerHTML = "";
    const cur = settings || {};
    let activeCount = 0;

    for (const key of FEATURE_KEYS) {
      const isOn = key === "feature_post_neural_enhance" ? Boolean(cur[key]) : (cur[key] !== false);
      if (isOn) activeCount++;

      const row = document.createElement("div");
      row.className = "toggle-row";

      const meta = document.createElement("div");
      meta.className = "toggle-meta";
      const title = document.createElement("span");
      title.className = "toggle-title";
      title.textContent = t(`features.labels.${key}`);
      const desc = document.createElement("span");
      desc.className = "toggle-desc";
      desc.textContent = t(`features.descs.${key}`);
      meta.append(title, desc);

      const controls = document.createElement("div");
      controls.className = "toggle-controls";
      const stateBadge = document.createElement("span");
      stateBadge.className = isOn ? "badge-ok" : "badge";
      stateBadge.textContent = isOn ? t("features.on") : t("features.off");

      const sw = document.createElement("label");
      sw.className = "toggle-switch";
      const input = document.createElement("input");
      input.type = "checkbox";
      input.checked = isOn;
      input.dataset.flagKey = key;
      input.setAttribute("aria-label", t(`features.labels.${key}`));
      const slider = document.createElement("span");
      slider.className = "toggle-slider";
      sw.append(input, slider);

      input.addEventListener("change", async () => {
        const nextVal = Boolean(input.checked);
        input.disabled = true;
        try {
          const payload = {};
          payload[key] = nextVal;
          const saved = await api("POST", "/api/settings", payload);
          if (lastData) {
            lastData.settings = saved;
            lastData.feature_flags = Object.fromEntries(
              FEATURE_KEYS.map((k) => [k, Boolean(saved[k])])
            );
          }
          renderFeatureFlags(saved);
          onToast(t("system.saved"), "ok");
          if (onFeaturesChanged) onFeaturesChanged(saved);
        } catch (err) {
          input.checked = !nextVal;
          onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
        } finally {
          input.disabled = false;
        }
      });

      controls.append(stateBadge, sw);
      row.append(meta, controls);
      flagsListEl.appendChild(row);
    }

    if (flagsSummaryEl) {
      flagsSummaryEl.textContent = t("features.summary", {
        active: activeCount,
        total: FEATURE_KEYS.length,
      });
    }
  }

  function renderHfTokens(settings) {
    if (!hfTokensListEl) return;
    const tokens = (settings && Array.isArray(settings.hf_tokens)) ? settings.hf_tokens : [];
    if (hfTokensCountEl) hfTokensCountEl.textContent = String(tokens.length);
    hfTokensListEl.innerHTML = "";

    if (!tokens.length) {
      const empty = document.createElement("div");
      empty.className = "muted";
      empty.textContent = t("system.hf_tokens_empty");
      hfTokensListEl.appendChild(empty);
      return;
    }

    for (const item of tokens) {
      const row = document.createElement("div");
      row.className = "list-item";

      const meta = document.createElement("div");
      meta.className = "list-meta";
      const title = document.createElement("div");
      title.className = "list-title";
      title.textContent = item.label || "Token";
      const sub = document.createElement("div");
      sub.className = "list-sub";
      const masked = document.createElement("span");
      masked.className = "value-mono";
      masked.textContent = item.masked || "••••";
      sub.appendChild(masked);
      if (item.active) {
        const ab = document.createElement("span");
        ab.className = "badge-ok";
        ab.textContent = t("features.on");
        sub.appendChild(ab);
      }
      meta.append(title, sub);

      const actions = document.createElement("div");
      actions.className = "btn-row";
      if (!item.active) {
        const useBtn = document.createElement("button");
        useBtn.type = "button";
        useBtn.className = "btn";
        useBtn.textContent = t("system.hf_token_activate");
        useBtn.addEventListener("click", async () => {
          useBtn.disabled = true;
          try {
            await api("POST", `/api/settings/hf-tokens/${encodeURIComponent(item.id)}/activate`);
            onToast(t("system.saved"), "ok");
            await refresh();
            if (onEnvChanged) onEnvChanged();
          } catch (err) {
            onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
          } finally {
            useBtn.disabled = false;
          }
        });
        actions.appendChild(useBtn);
      }

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-danger";
      delBtn.textContent = t("studio.delete");
      delBtn.addEventListener("click", async () => {
        delBtn.disabled = true;
        try {
          await api("DELETE", `/api/settings/hf-tokens/${encodeURIComponent(item.id)}`);
          onToast(t("system.saved"), "ok");
          await refresh();
          if (onEnvChanged) onEnvChanged();
        } catch (err) {
          onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
        } finally {
          delBtn.disabled = false;
        }
      });
      actions.appendChild(delBtn);

      row.append(meta, actions);
      hfTokensListEl.appendChild(row);
    }
  }

  function renderScores(catalogScores) {
    if (!scoreTableWrap) return;
    scoreTableWrap.innerHTML = "";
    const rows = catalogScores || [];
    if (!rows.length) return;

    const table = document.createElement("table");
    table.className = "matrix-table";

    const headers = [
      t("models.tier_col"),
      t("models.name_col"),
      t("models.score"),
      t("models.score_numbers"),
      t("models.score_pron"),
      t("models.score_prosody"),
      t("models.params"),
      t("models.rtf"),
      t("models.arch"),
    ];

    const thead = document.createElement("thead");
    const htr = document.createElement("tr");
    for (const h of headers) {
      const th = document.createElement("th");
      th.textContent = h;
      htr.appendChild(th);
    }
    thead.appendChild(htr);

    const tbody = document.createElement("tbody");
    for (const m of rows) {
      const sc = m.scores || {};
      const sp = m.specs || {};
      const tr = document.createElement("tr");
      const vals = [
        t(`models.tiers.${m.tier}`),
        m.name,
        `${sc.overall ?? "-"}/100`,
        String(sc.numbers ?? "-"),
        String(sc.pronunciation ?? "-"),
        String(sc.prosody ?? "-"),
        sp.params || "-",
        sp.rtf || "-",
        sp.architecture || "-",
      ];
      for (const v of vals) {
        const td = document.createElement("td");
        td.textContent = v;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }

    table.append(thead, tbody);
    scoreTableWrap.appendChild(table);
  }

  function render(data) {
    lastData = data;
    if (!data) return;
    const hw = data.hardware || {};
    const active = data.active || {};
    const settings = data.settings || {};
    const sizes = data.sizes || {};
    const am = data.active_model || {};
    const hfc = data.hf_cache || {};

    hwList.innerHTML = "";
    hwList.append(
      kvRow(t("system.gpu"), hw.cuda ? hw.gpu_name : t("system.none")),
      kvRow(t("system.vram"), hw.cuda ? `${hw.vram_total_gb} GB` : "-"),
      kvRow(t("system.cpu"), hw.cpu_name || "-"),
      kvRow(t("system.cores"), String(hw.cpu_cores || "-")),
      kvRow(t("system.ram"), `${hw.ram_total_gb || 0} GB`),
      kvRow(t("system.torch"), hw.torch_version || "-"),
      kvRow(t("system.active_device"), (active.device || "-").toUpperCase()),
      kvRow(t("system.dtype"), active.dtype || "-"),
      kvRow(
        t("system.low_vram"),
        `${active.low_vram ? t("system.on") : t("system.off")}${active.auto_vram ? ` (${t("system.auto")})` : ""}`,
      ),
    );

    if (modelList) {
      modelList.innerHTML = "";
      modelList.append(
        kvRow(t("models.active"), am.name || "-"),
        kvRow(t("models.path"), am.path || "-"),
        kvRow(t("system.hf_cache_path"), hfc.path || "-"),
        kvRow(t("system.hf_cache_size"), hfc.size || "0 MB"),
      );
    }

    renderScores(data.catalog_scores);
    renderFeatureFlags(settings);

    const cudaOpt = devSelect.querySelector('option[value="cuda"]');
    const mpsOpt = devSelect.querySelector('option[value="mps"]');
    if (cudaOpt) cudaOpt.disabled = !hw.cuda;
    if (mpsOpt) mpsOpt.disabled = !hw.mps;

    devSelect.value = settings.device || "auto";
    vramSelect.value = settings.vram_mode || "auto";
    fmtSelect.value = settings.output_format || "wav";

    if (hfCacheInput) hfCacheInput.value = settings.hf_hub_cache || "";
    if (symlinkWarnSel) symlinkWarnSel.value = settings.disable_symlinks_warning ? "1" : "0";
    if (hfTokenStatus) {
      hfTokenStatus.textContent = settings.hf_token_set
        ? `${t("system.hf_token_saved")}: ${settings.hf_token_masked || "••••"}`
        : t("system.hf_token_unset");
    }
    if (hfTokenClearBtn) {
      hfTokenClearBtn.classList.toggle("hidden", !settings.hf_token_set);
    }
    renderHfTokens(settings);

    sizeList.innerHTML = "";
    sizeList.append(
      kvRow(t("system.temp_size"), sizes.temp || "0 MB"),
      kvRow(t("system.voices_size"), sizes.voices || "0 MB"),
      kvRow(t("system.outputs_size"), sizes.outputs || "0 MB"),
    );
  }

  async function refresh() {
    try {
      const data = await api("GET", "/api/system");
      render(data);
    } catch (err) {
      onToast(t(`errors.${err.code || "network"}`), "error");
    }
  }

  saveBtn.addEventListener("click", async () => {
    saveBtn.disabled = true;
    try {
      await api("PUT", "/api/settings", {
        device: devSelect.value,
        vram_mode: vramSelect.value,
        output_format: fmtSelect.value,
      });
      onToast(t("system.saved"), "ok");
      await refresh();
    } catch (err) {
      onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
    } finally {
      saveBtn.disabled = false;
    }
  });

  cacheBtn.addEventListener("click", async () => {
    cacheBtn.disabled = true;
    try {
      const res = await api("POST", "/api/cache/clear");
      onToast(t("system.cleared", { size: res.freed_human }), "ok");
      await refresh();
    } catch (err) {
      onToast(t(`errors.${err.code || "network"}`), "error");
    } finally {
      cacheBtn.disabled = false;
    }
  });

  if (hfTokenToggleBtn && hfTokenInput) {
    hfTokenToggleBtn.addEventListener("click", () => {
      const showing = hfTokenInput.type === "text";
      hfTokenInput.type = showing ? "password" : "text";
      hfTokenToggleBtn.textContent = showing ? t("system.show") : t("system.hide");
    });
  }

  async function addCurrentToken() {
    const tok = (hfTokenInput && hfTokenInput.value.trim()) || "";
    const lbl = (hfTokenLabelInput && hfTokenLabelInput.value.trim()) || "";
    if (!tok) {
      onToast(t("errors.invalid_setting"), "error");
      return false;
    }
    await api("POST", "/api/settings/hf-tokens", { token: tok, label: lbl || undefined });
    if (hfTokenInput) hfTokenInput.value = "";
    if (hfTokenLabelInput) hfTokenLabelInput.value = "";
    return true;
  }

  if (hfTokenAddBtn) {
    hfTokenAddBtn.addEventListener("click", async () => {
      hfTokenAddBtn.disabled = true;
      try {
        const added = await addCurrentToken();
        if (added) {
          onToast(t("system.saved"), "ok");
          await refresh();
          if (onEnvChanged) onEnvChanged();
        }
      } catch (err) {
        onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
      } finally {
        hfTokenAddBtn.disabled = false;
      }
    });
  }

  if (hfSaveBtn) {
    hfSaveBtn.addEventListener("click", async () => {
      hfSaveBtn.disabled = true;
      try {
        const tok = (hfTokenInput && hfTokenInput.value.trim()) || "";
        if (tok) {
          await addCurrentToken();
        }
        const payload = {
          hf_hub_cache: (hfCacheInput && hfCacheInput.value.trim()) || "",
          disable_symlinks_warning: Boolean(symlinkWarnSel && symlinkWarnSel.value === "1"),
        };
        await api("PUT", "/api/settings", payload);
        onToast(t("system.saved"), "ok");
        await refresh();
        if (onEnvChanged) onEnvChanged();
      } catch (err) {
        onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
      } finally {
        hfSaveBtn.disabled = false;
      }
    });
  }

  if (hfTokenClearBtn) {
    hfTokenClearBtn.addEventListener("click", async () => {
      hfTokenClearBtn.disabled = true;
      try {
        await api("PUT", "/api/settings", { hf_token: "", hf_tokens: [], active_hf_token_id: "" });
        if (hfTokenInput) hfTokenInput.value = "";
        if (hfTokenLabelInput) hfTokenLabelInput.value = "";
        onToast(t("system.saved"), "ok");
        await refresh();
        if (onEnvChanged) onEnvChanged();
      } catch (err) {
        onToast(t(`errors.${err.code || "invalid_setting"}`), "error");
      } finally {
        hfTokenClearBtn.disabled = false;
      }
    });
  }

  if (modelBtn && onOpenModels) {
    modelBtn.addEventListener("click", onOpenModels);
  }

  function refreshLabels() {
    if (hfTokenToggleBtn && hfTokenInput) {
      hfTokenToggleBtn.textContent = hfTokenInput.type === "text" ? t("system.hide") : t("system.show");
    }
    if (lastData) render(lastData);
  }

  return { refresh, refreshLabels };
}
