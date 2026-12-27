import { api } from "./api.js";
import { getLang, loadLang, pickInitialLang, t } from "./i18n.js";
import { initGuide } from "./guide.js";
import { initLab } from "./lab.js";
import { initModels } from "./models.js";
import { initSpecs } from "./specs.js";
import { initStudio } from "./studio.js";
import { initSystem } from "./system.js";
import { initTranscribe } from "./transcribe.js";
import { createPlayer } from "./waveform.js";

const VALID_PAGES = ["home", "lab", "studio", "transcribe", "system", "guide", "specs"];

function showToast(message, kind = "error") {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = kind === "ok" ? "toast ok" : "toast";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

function updateLangButtons() {
  const lang = getLang();
  document.querySelectorAll("#lang-switch button").forEach((b) => {
    b.classList.toggle("active", b.dataset.lang === lang);
  });
}

async function bootstrap() {
  let settingsLang = "tr";
  let initialSettings = {};
  try {
    const settings = await api("GET", "/api/settings");
    initialSettings = settings || {};
    settingsLang = settings.ui_lang || "tr";
  } catch {
    // ignore
  }

  await loadLang(pickInitialLang(settingsLang), false);
  updateLangButtons();

  const guide = initGuide();
  const studio = initStudio({ onToast: showToast });

  // Home Quick TTS widget
  const homeVoiceSel = document.getElementById("home-voice");
  const homeLangSel = document.getElementById("home-lang");
  const homeSpeedSel = document.getElementById("home-speed");
  const homeText = document.getElementById("home-text");
  const homeChars = document.getElementById("home-chars");
  const homePauseAdd = document.getElementById("home-pause-add");
  const homeTxtDrop = document.getElementById("home-txt-dropzone");
  const homeTxtInput = document.getElementById("home-txt-input");
  const homeTxtBtn = document.getElementById("home-txt-btn");
  const homeGenBtn = document.getElementById("home-gen-btn");
  const homeProgress = document.getElementById("home-progress");
  const homeResult = document.getElementById("home-result");
  const homeDownloadBtn = document.getElementById("home-download-btn");
  const homePlayerWrap = document.getElementById("home-player");
  const homePlayer = homePlayerWrap ? createPlayer(homePlayerWrap) : null;

  let homePresets = [];
  let homeVoices = [];

  function updateHomeChars() {
    if (!homeChars || !homeText) return;
    homeChars.textContent = `${homeText.value.length} / 10.000`;
  }

  function rebuildHomeVoiceSelect() {
    if (!homeVoiceSel) return;
    const prev = homeVoiceSel.value;
    homeVoiceSel.innerHTML = "";

    if (homeVoices.length) {
      const grpV = document.createElement("optgroup");
      grpV.label = t("studio.group_voices");
      for (const v of homeVoices) {
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = v.name;
        grpV.appendChild(opt);
      }
      homeVoiceSel.appendChild(grpV);
    }

    if (homePresets.length) {
      const grp = document.createElement("optgroup");
      grp.label = t("studio.group_presets");
      for (const p of homePresets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.style_key === "auto" ? t("presets.auto") : p.name} · ${t(`presets.styles.${p.style_key}`)}`;
        grp.appendChild(opt);
      }
      homeVoiceSel.appendChild(grp);
    }

    const allIds = new Set([
      ...homeVoices.map((v) => v.id),
      ...homePresets.map((p) => p.id),
    ]);
    if (prev && allIds.has(prev)) {
      homeVoiceSel.value = prev;
    } else if (allIds.has("preset:auto")) {
      homeVoiceSel.value = "preset:auto";
    } else if (homeVoices.length) {
      homeVoiceSel.value = homeVoices[0].id;
    }
  }

  async function loadHomePresets() {
    try {
      const res = await api("GET", "/api/presets");
      homePresets = res.presets || [];
    } catch {
      homePresets = [];
    }
    rebuildHomeVoiceSelect();
  }

  async function loadTextFile(file) {
    if (!file || !homeText) return;
    try {
      const content = await file.text();
      homeText.value = content.slice(0, 10000);
      updateHomeChars();
    } catch {
      showToast(t("errors.network"), "error");
    }
  }

  if (homeLangSel) homeLangSel.value = getLang();
  if (homeText) {
    homeText.addEventListener("input", updateHomeChars);
    updateHomeChars();
  }
  if (homeTxtBtn && homeTxtInput) {
    homeTxtBtn.addEventListener("click", () => homeTxtInput.click());
    homeTxtInput.addEventListener("change", () => {
      if (homeTxtInput.files && homeTxtInput.files[0]) {
        loadTextFile(homeTxtInput.files[0]);
        homeTxtInput.value = "";
      }
    });
  }
  if (homeTxtDrop) {
    homeTxtDrop.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      homeTxtDrop.classList.add("dragover");
    });
    homeTxtDrop.addEventListener("dragleave", () => homeTxtDrop.classList.remove("dragover"));
    homeTxtDrop.addEventListener("drop", (ev) => {
      ev.preventDefault();
      homeTxtDrop.classList.remove("dragover");
      if (ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0]) {
        loadTextFile(ev.dataTransfer.files[0]);
      }
    });
  }
  if (homePauseAdd && homeText) {
    homePauseAdd.addEventListener("click", () => {
      const word = getLang() === "tr" ? "bekle" : "pause";
      const tag = ` [${word}: 1.5s] `;
      const start = homeText.selectionStart ?? homeText.value.length;
      const end = homeText.selectionEnd ?? start;
      homeText.value = `${homeText.value.slice(0, start)}${tag}${homeText.value.slice(end)}`;
      homeText.focus();
      homeText.setSelectionRange(start + tag.length, start + tag.length);
      updateHomeChars();
    });
  }
  if (homeGenBtn && homeText && homeVoiceSel) {
    homeGenBtn.addEventListener("click", async () => {
      const text = homeText.value.trim();
      const voiceId = homeVoiceSel.value;
      if (!text) {
        showToast(t("errors.text_required"), "error");
        return;
      }
      if (!voiceId) {
        showToast(t("errors.voice_not_found"), "error");
        return;
      }
      homeGenBtn.disabled = true;
      if (homeProgress) homeProgress.classList.remove("hidden");
      try {
        const res = await api("POST", "/api/generate", {
          text,
          voice_id: voiceId,
          language: (homeLangSel && homeLangSel.value) || getLang(),
          speed: Number((homeSpeedSel && homeSpeedSel.value) || 1.0),
          temperature: 0.0,
        });
        if (homeResult) homeResult.classList.remove("hidden");
        if (homeDownloadBtn) {
          homeDownloadBtn.href = res.download_url;
          homeDownloadBtn.setAttribute("download", res.file);
        }
        if (homePlayer) homePlayer.load(res.url, true);
        studio.refreshStorage();
      } catch (err) {
        showToast(t(`errors.${err.code || "engine_error"}`), "error");
      } finally {
        homeGenBtn.disabled = false;
        if (homeProgress) homeProgress.classList.add("hidden");
      }
    });
  }

  let transcribe = null;

  const lab = initLab({
    onToast: showToast,
    onVoicesChanged: (voices) => {
      homeVoices = voices || [];
      studio.setVoices(homeVoices);
      if (transcribe) transcribe.setVoices(homeVoices);
      rebuildHomeVoiceSelect();
    },
    onGoStudio: () => navigate("studio"),
  });
  lab.setFeatureFlags(initialSettings);
  studio.setFeatureFlags(initialSettings);

  transcribe = initTranscribe({
    onToast: showToast,
    onOpenModels: () => {
      modelsUI.refresh(false).then(() => modelsUI.openModal());
    },
    onOpenSettings: () => navigate("system"),
    onSendToStudio: (text, voiceId) => {
      if (text) studio.setText(text);
      if (voiceId) studio.selectVoice(voiceId);
      navigate("studio");
    },
    onVoicesRefresh: () => lab.refresh(),
    onTriggerAsrDownload: async (modelId) => {
      await modelsUI.triggerDownload(modelId, true);
    },
  });
  transcribe.setFeatureFlags(initialSettings);

  const navBtns = document.querySelectorAll("#main-nav .nav-btn");
  const pages = document.querySelectorAll(".page[data-page]");
  let lastModelData = null;

  let specs = null;

  function navigate(page) {
    const target = VALID_PAGES.includes(page) ? page : "home";
    navBtns.forEach((b) => b.classList.toggle("active", b.dataset.nav === target));
    pages.forEach((p) => p.classList.toggle("hidden", p.dataset.page !== target));
    studio.setActive(target === "studio");
    if (target === "system") system.refresh();
    if (target === "lab") lab.refresh();
    if (target === "transcribe" && transcribe) transcribe.refresh();
    if (target === "guide") guide.render();
    if (target === "specs" && specs) specs.refresh();
    if (window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }
  }

  specs = initSpecs({
    onToast: showToast,
    onUseInStudio: (voiceId) => {
      studio.selectVoice(voiceId);
      navigate("studio");
    },
    onEnhance: (voiceId) => {
      navigate("lab");
      lab.openEnhance(voiceId);
    },
  });

  let modelsUI = null;

  function renderHome(modelData) {
    const sideName = document.getElementById("sidebar-model-name");
    const homeStatModel = document.getElementById("home-stat-model");
    const tiersGrid = document.getElementById("home-tiers-grid");
    if (!modelData) return;

    const activeEntry = (modelData.models || []).find((m) => m.id === modelData.active_model_id);
    const activeLabel = activeEntry
      ? activeEntry.name
      : modelData.active_model_id
        ? modelData.active_model_id.replace(/^local:/, "")
        : t("models.none_selected");

    if (sideName) sideName.textContent = activeLabel;
    if (homeStatModel) homeStatModel.textContent = activeLabel;

    if (!tiersGrid) return;
    tiersGrid.innerHTML = "";
    for (const m of modelData.models || []) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "model-card";

      const head = document.createElement("div");
      head.className = "model-card-head";
      const tier = document.createElement("span");
      tier.className = "badge";
      tier.textContent = t(`models.tiers.${m.tier}`);
      const sc = document.createElement("span");
      sc.className = "delta-badge";
      sc.textContent = `${t("models.score")}: ${(m.scores && m.scores.overall) ?? "-"}/100`;
      head.append(tier, sc);

      const title = document.createElement("h4");
      title.className = "model-card-title";
      title.textContent = m.name;

      const tech = document.createElement("div");
      tech.className = "tech-strip";
      const sp = m.specs || {};
      tech.textContent = `${sp.params || "-"} · ${m.vram_gen} · ${m.size_gb} GB`;

      const desc = document.createElement("span");
      desc.className = "muted";
      desc.textContent = t(`models.usage_${m.id}`);

      card.append(head, title, tech, desc);
      card.addEventListener("click", () => {
        if (modelsUI) modelsUI.refresh(false).then(() => modelsUI.openModal());
      });
      tiersGrid.appendChild(card);
    }
  }

  let lastActiveModelId = null;

  modelsUI = initModels({
    onToast: showToast,
    onDataChanged: (d) => {
      lastModelData = d;
      lab.setLocalModels(d.detected_local || []);
      const activeAsr = (d.asr_models || []).find((x) => x.active);
      lab.setFeatureFlags(
        { feature_asr_enabled: d.asr_enabled !== false },
        activeAsr ? activeAsr.name : (d.active_asr_model || "-"),
      );
      if (transcribe) transcribe.setModelsData(d);
      renderHome(d);
      const nextMid = d && d.active_model_id ? d.active_model_id : "";
      if (lastActiveModelId !== null && nextMid !== lastActiveModelId) {
        studio.loadPresets();
        loadHomePresets();
      }
      lastActiveModelId = nextMid;
    },
    onVoicesRefresh: () => lab.refresh(),
    onModelReady: () => {
      studio.loadPresets();
      loadHomePresets();
      pollStatusOnce();
      navigate("studio");
    },
    onOpenSettings: () => {
      navigate("system");
      const tokEl = document.getElementById("sys-hf-token");
      if (tokEl) {
        tokEl.scrollIntoView({ behavior: "smooth", block: "center" });
        setTimeout(() => tokEl.focus(), 150);
      }
    },
  });

  const system = initSystem({
    onToast: showToast,
    onOpenModels: () => {
      modelsUI.refresh(false).then(() => modelsUI.openModal());
    },
    onEnvChanged: () => {
      pollStatusOnce();
      modelsUI.refresh(false);
    },
    onFeaturesChanged: (saved) => {
      lab.setFeatureFlags(saved);
      studio.setFeatureFlags(saved);
      if (transcribe) transcribe.setFeatureFlags(saved);
      modelsUI.refresh(false);
      pollStatusOnce();
    },
  });

  const openModal = () => modelsUI.refresh(false).then(() => modelsUI.openModal());
  ["open-model-modal-btn", "home-model-btn"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", openModal);
  });

  const homeGoLabBtn = document.getElementById("home-go-lab-btn");
  const homeGoStudioBtn = document.getElementById("home-go-studio-btn");
  const homeGoGuideBtn = document.getElementById("home-go-guide-btn");
  if (homeGoLabBtn) homeGoLabBtn.addEventListener("click", () => navigate("lab"));
  if (homeGoStudioBtn) homeGoStudioBtn.addEventListener("click", () => navigate("studio"));
  if (homeGoGuideBtn) homeGoGuideBtn.addEventListener("click", () => navigate("guide"));

  navBtns.forEach((b) => {
    b.addEventListener("click", () => navigate(b.dataset.nav));
  });

  document.querySelectorAll("#lang-switch button").forEach((b) => {
    b.addEventListener("click", async () => {
      const next = b.dataset.lang;
      if (next === getLang()) return;
      await loadLang(next, true);
      updateLangButtons();
      lab.refreshLabels();
      studio.refreshLabels();
      studio.setSpeechLang(next);
      if (homeLangSel) homeLangSel.value = next;
      rebuildHomeVoiceSelect();
      if (homePlayer) homePlayer.refreshLabels();
      system.refreshLabels();
      guide.render();
      specs.refreshLabels();
      modelsUI.refreshLabels();
      if (transcribe) transcribe.refreshLabels();
      renderHome(lastModelData);
      pollStatusOnce();
    });
  });

  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const envBanner = document.getElementById("env-notice-banner");
  let statusTimer = null;
  let lastStatus = null;

  function renderEnvBanner(st) {
    if (!envBanner || !st) return;
    envBanner.innerHTML = "";
    const hasRuntimeIssue = st.state === "runtime_missing" || (st.state === "error" && st.error);

    // Only surface actual runtime/engine errors in the top banner; soft HF_TOKEN / symlink
    // notices stay inside the Model Download modal & System settings instead of popping up every launch.
    if (!hasRuntimeIssue) {
      envBanner.classList.add("hidden");
      return;
    }

    const head = document.createElement("div");
    head.className = "field-row";
    const title = document.createElement("strong");
    title.textContent = t("warnings.runtime_banner_title");
    const acts = document.createElement("div");
    acts.className = "btn-row";

    const guideBtn = document.createElement("button");
    guideBtn.type = "button";
    guideBtn.className = "btn";
    guideBtn.textContent = t("warnings.open_guide");
    guideBtn.addEventListener("click", () => navigate("guide"));
    acts.appendChild(guideBtn);

    const chgBtn = document.createElement("button");
    chgBtn.type = "button";
    chgBtn.className = "btn btn-primary";
    chgBtn.textContent = t("models.change");
    chgBtn.addEventListener("click", openModal);
    acts.appendChild(chgBtn);

    head.append(title, acts);
    envBanner.appendChild(head);

    if (st.state === "runtime_missing") {
      const p = document.createElement("p");
      p.textContent = t("warnings.runtime_missing_detail", {
        model: st.active_model_name || st.model || "-",
        cmd: st.pip_hint || "",
      });
      envBanner.appendChild(p);
    } else if (st.state === "error" && st.error) {
      const p = document.createElement("p");
      p.textContent = st.error;
      envBanner.appendChild(p);
    }

    envBanner.classList.remove("hidden");
  }

  async function pollStatusOnce() {
    if (document.hidden && lastStatus) {
      scheduleStatus(8000);
      return;
    }
    try {
      const st = await api("GET", "/api/status");
      lastStatus = st;
      const dotClass = st.state === "runtime_missing" ? "error" : (st.state || "idle");
      statusDot.className = `status-dot ${dotClass}`;
      statusText.textContent = t(`status.${st.state || "idle"}`);
      statusText.title = st.error || "";
      renderEnvBanner(st);
      scheduleStatus(st.state === "loading" ? 5000 : 8000);
    } catch {
      statusDot.className = "status-dot error";
      statusText.textContent = t("status.error");
      scheduleStatus(8000);
    }
  }

  function scheduleStatus(delay) {
    if (statusTimer) clearTimeout(statusTimer);
    statusTimer = setTimeout(pollStatusOnce, delay);
  }

  await loadHomePresets();
  await lab.refresh();
  const initialHash = (window.location.hash || "#home").slice(1);
  navigate(initialHash);
  await modelsUI.refresh(true);
  pollStatusOnce();

  window.addEventListener("hashchange", () => {
    navigate((window.location.hash || "#home").slice(1));
  });
}

bootstrap();
