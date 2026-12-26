import { api } from "./api.js";

const SUPPORTED = ["tr", "en", "de"];
let currentLang = "tr";
let dict = {};

function getByPath(obj, key) {
  return key.split(".").reduce((acc, part) => (acc && acc[part] !== undefined ? acc[part] : undefined), obj);
}

export function getLang() {
  return currentLang;
}

export function t(key, vars = undefined) {
  const val = getByPath(dict, key);
  if (typeof val !== "string") return key;
  if (!vars) return val;
  return val.replace(/\{(\w+)\}/g, (_m, k) => (vars[k] !== undefined ? String(vars[k]) : `{${k}}`));
}

export function tRaw(key) {
  return getByPath(dict, key);
}

export function applyI18n(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key) el.setAttribute("placeholder", t(key));
  });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const key = el.getAttribute("data-i18n-title");
    if (key) el.setAttribute("title", t(key));
  });
  document.documentElement.lang = currentLang;
  document.title = t("app.title");
}

export async function loadLang(lang, persist = false) {
  const next = SUPPORTED.includes(lang) ? lang : "tr";
  const res = await fetch(`/static/i18n/${next}.json`);
  if (!res.ok) throw new Error("i18n load failed");
  dict = await res.json();
  currentLang = next;
  if (persist) {
    try {
      localStorage.setItem("studio_lang", next);
    } catch {
      // ignore
    }
    api("PUT", "/api/settings", { ui_lang: next }).catch(() => {});
  }
  applyI18n();
  return next;
}

export function pickInitialLang(settingsLang) {
  try {
    const saved = localStorage.getItem("studio_lang");
    if (saved && SUPPORTED.includes(saved)) return saved;
  } catch {
    // ignore
  }
  if (settingsLang && SUPPORTED.includes(settingsLang)) return settingsLang;
  const nav = (navigator.language || "tr").slice(0, 2).toLowerCase();
  if (SUPPORTED.includes(nav)) return nav;
  return "tr";
}
