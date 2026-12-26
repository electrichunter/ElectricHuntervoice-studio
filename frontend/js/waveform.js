import { t } from "./i18n.js";

function readCssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function fmtSec(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export function createPlayer(container) {
  container.innerHTML = "";
  const root = document.createElement("div");
  root.className = "wave-player";

  const playBtn = document.createElement("button");
  playBtn.type = "button";
  playBtn.className = "btn";
  playBtn.textContent = t("studio.play");

  const wrap = document.createElement("div");
  wrap.className = "wave-canvas-wrap";

  const canvas = document.createElement("canvas");
  canvas.className = "wave-canvas";
  wrap.appendChild(canvas);

  const timeEl = document.createElement("span");
  timeEl.className = "wave-time";
  timeEl.textContent = "0:00 / 0:00";

  root.append(playBtn, wrap, timeEl);
  container.appendChild(root);

  const audio = new Audio();
  let peaks = [];
  let rafId = null;
  let currentUrl = null;
  let audioCtx = null;

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    const width = wrap.clientWidth || 240;
    const height = 56;
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const accent = readCssVar("--accent", "#F05537");
    const rest = "rgba(17, 24, 39, 0.22)";
    const bars = peaks.length || 64;
    const barStep = width / bars;
    const barW = Math.max(2, barStep * 0.62);
    const dur = audio.duration || 0;
    const progress = dur > 0 ? Math.min(1, Math.max(0, audio.currentTime / dur)) : 0;

    for (let i = 0; i < bars; i++) {
      const amp = peaks.length ? peaks[i] : 0.2;
      const barH = Math.max(4, amp * (height - 8));
      const x = i * barStep + (barStep - barW) / 2;
      const y = (height - barH) / 2;
      ctx.fillStyle = i / bars < progress ? accent : rest;
      ctx.fillRect(x, y, barW, barH);
    }

    timeEl.textContent = `${fmtSec(audio.currentTime)} / ${fmtSec(dur)}`;
  }

  function tick() {
    draw();
    if (!audio.paused && !audio.ended) {
      rafId = requestAnimationFrame(tick);
    } else {
      rafId = null;
    }
  }

  function updateBtnLabel() {
    playBtn.textContent = audio.paused ? t("studio.play") : t("lab.stop");
  }

  playBtn.addEventListener("click", () => {
    if (!currentUrl) return;
    if (audio.paused) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  });

  audio.addEventListener("play", () => {
    updateBtnLabel();
    if (!rafId) rafId = requestAnimationFrame(tick);
  });

  audio.addEventListener("pause", () => {
    updateBtnLabel();
    draw();
  });

  audio.addEventListener("ended", () => {
    audio.currentTime = 0;
    updateBtnLabel();
    draw();
  });

  audio.addEventListener("loadedmetadata", () => draw());

  wrap.addEventListener("click", (ev) => {
    if (!audio.duration) return;
    const rect = wrap.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
    audio.currentTime = ratio * audio.duration;
    draw();
  });

  window.addEventListener("resize", () => {
    if (currentUrl) draw();
  });

  async function computePeaks(url) {
    try {
      const res = await fetch(url);
      const buf = await res.arrayBuffer();
      if (!audioCtx) {
        const AC = window.AudioContext || window.webkitAudioContext;
        audioCtx = new AC();
      }
      const decoded = await audioCtx.decodeAudioData(buf.slice(0));
      const ch = decoded.getChannelData(0);
      const bins = 80;
      const step = Math.max(1, Math.floor(ch.length / bins));
      const out = new Array(bins).fill(0);
      let maxVal = 0.001;
      for (let i = 0; i < bins; i++) {
        let peak = 0;
        const start = i * step;
        const end = Math.min(ch.length, start + step);
        for (let j = start; j < end; j++) {
          const v = Math.abs(ch[j]);
          if (v > peak) peak = v;
        }
        out[i] = peak;
        if (peak > maxVal) maxVal = peak;
      }
      return out.map((v) => v / maxVal);
    } catch {
      return [];
    }
  }

  async function load(url, autoplay = false) {
    audio.pause();
    currentUrl = url;
    audio.src = url;
    audio.currentTime = 0;
    audio.load();
    peaks = [];
    updateBtnLabel();
    draw();
    peaks = await computePeaks(url);
    if (currentUrl === url) {
      draw();
      if (autoplay) audio.play().catch(() => {});
    }
  }

  function reset() {
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    currentUrl = null;
    peaks = [];
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    updateBtnLabel();
    draw();
  }

  function getUrl() {
    return currentUrl;
  }

  function refreshLabels() {
    updateBtnLabel();
  }

  draw();
  return { load, reset, getUrl, refreshLabels };
}
