import { api } from "./api.js";
import { formatDuration, t, tRaw } from "./i18n.js";

function formatSecHuman(sec) {
  const num = Number(sec || 0);
  if (!Number.isFinite(num) || num <= 0) return "0s";
  if (num < 60) return `${num}s`;
  const m = Math.floor(num / 60);
  const s = Math.round(num % 60);
  return `${num}s (~${m}m ${s}s)`;
}

function formatMbGb(mb) {
  const num = Number(mb || 0);
  if (!Number.isFinite(num) || num <= 0) return "0 MB";
  if (num < 1024) return `${num} MB`;
  return `${num} MB (~${(num / 1024).toFixed(2)} GB)`;
}

function kvRow(key, value, hint = "") {
  const row = document.createElement("div");
  row.className = "kv-row";
  const meta = document.createElement("div");
  meta.className = "kv-meta";
  const k = document.createElement("span");
  k.className = "kv-key";
  k.textContent = key;
  meta.appendChild(k);
  if (hint) {
    const h = document.createElement("span");
    h.className = "kv-hint";
    h.textContent = hint;
    meta.appendChild(h);
  }
  const v = document.createElement("span");
  v.className = "kv-val value-mono";
  v.textContent = value;
  row.append(meta, v);
  return row;
}

function teleBox(label, value, hint = "") {
  const box = document.createElement("div");
  box.className = "telemetry-item";
  const l = document.createElement("span");
  l.className = "muted";
  l.textContent = label;
  const v = document.createElement("strong");
  v.className = "value-mono";
  v.textContent = value;
  box.append(l, v);
  if (hint) {
    const h = document.createElement("span");
    h.className = "tele-hint";
    h.textContent = hint;
    box.appendChild(h);
  }
  return box;
}

function makeTable(headers, rows) {
  const table = document.createElement("table");
  table.className = "matrix-table";
  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const h of headers) {
    const th = document.createElement("th");
    th.textContent = h;
    htr.appendChild(th);
  }
  thead.appendChild(htr);

  const tbody = document.createElement("tbody");
  for (const r of rows) {
    const tr = document.createElement("tr");
    for (const cell of r) {
      const td = document.createElement("td");
      if (cell instanceof Node) {
        td.appendChild(cell);
      } else {
        td.textContent = cell;
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  table.append(thead, tbody);
  return table;
}

export function initSpecs({ onToast, onUseInStudio, onEnhance }) {
  const profilesWrap = document.getElementById("specs-profiles");
  const explainerWrap = document.getElementById("specs-explainer");
  const catalogWrap = document.getElementById("specs-catalog");
  const presetsWrap = document.getElementById("specs-presets");
  const jsonPre = document.getElementById("specs-json-pre");
  const copyJsonBtn = document.getElementById("specs-copy-json");

  let lastData = null;

  function renderExplainer() {
    if (!explainerWrap) return;
    explainerWrap.innerHTML = "";

    const details = document.createElement("details");
    details.className = "card";
    details.open = true;

    const summary = document.createElement("summary");
    summary.className = "specs-explainer-summary";
    const headLeft = document.createElement("div");
    headLeft.className = "field";
    const title = document.createElement("h3");
    title.className = "card-title";
    title.textContent = t("specs.explainer_title");
    const sub = document.createElement("p");
    sub.className = "card-subtitle";
    sub.textContent = t("specs.explainer_subtitle");
    headLeft.append(title, sub);
    const toggleBadge = document.createElement("span");
    toggleBadge.className = "badge";
    toggleBadge.textContent = t("specs.explainer_toggle");
    summary.append(headLeft, toggleBadge);
    details.appendChild(summary);

    const sections = tRaw("specs.explainer_sections");
    if (Array.isArray(sections)) {
      const grid = document.createElement("div");
      grid.className = "specs-explainer-grid";
      for (const sec of sections) {
        const grp = document.createElement("div");
        grp.className = "specs-explainer-group";
        const h4 = document.createElement("h4");
        h4.textContent = sec.title || "";
        const ul = document.createElement("ul");
        ul.className = "specs-glossary-list";
        for (const it of sec.items || []) {
          const li = document.createElement("li");
          const strong = document.createElement("strong");
          strong.textContent = `${it.term}: `;
          li.append(strong, document.createTextNode(it.desc || ""));
          ul.appendChild(li);
        }
        grp.append(h4, ul);
        grid.appendChild(grp);
      }
      details.appendChild(grid);
    }

    explainerWrap.appendChild(details);
  }

  function renderProfileCard(p) {
    const card = document.createElement("div");
    card.className = "card specs-profile-card";

    const mt = p.metrics || {};
    const tr = mt.training_report || null;
    const arch = p.architecture || null;

    const head = document.createElement("div");
    head.className = "card-header";
    const left = document.createElement("div");
    left.className = "field";
    const title = document.createElement("h3");
    title.className = "card-title";
    title.textContent = p.name;
    const badges = document.createElement("div");
    badges.className = "btn-row";
    const idb = document.createElement("span");
    idb.className = "badge value-mono";
    idb.textContent = p.id;
    const typeb = document.createElement("span");
    typeb.className = "badge";
    typeb.textContent = p.source_type === "trained_model" ? t("lab.trained_badge") : t("specs.type_cloned");
    const scb = document.createElement("span");
    scb.className = "delta-badge";
    scb.textContent = `${t("lab.score")}: ${mt.score ?? (p.quality && p.quality.score) ?? "-"}/100`;
    scb.title = t("specs.hints.score");
    badges.append(idb, typeb, scb);
    if (tr && tr.loss_gain_pct > 0) {
      const gb = document.createElement("span");
      gb.className = "delta-badge";
      gb.textContent = `+${tr.loss_gain_pct}% Loss`;
      gb.title = t("specs.hints.eval_loss");
      badges.appendChild(gb);
    } else if (mt.total_gain > 0) {
      const gb = document.createElement("span");
      gb.className = "delta-badge";
      gb.textContent = `+${mt.total_gain} ${t("lab.quality_gain")}`;
      badges.appendChild(gb);
    }
    left.append(title, badges);

    const actions = document.createElement("div");
    actions.className = "btn-row";
    const useBtn = document.createElement("button");
    useBtn.type = "button";
    useBtn.className = "btn btn-primary";
    useBtn.textContent = t("specs.use_in_studio");
    useBtn.addEventListener("click", () => {
      if (onUseInStudio) onUseInStudio(p.id);
    });
    const enhBtn = document.createElement("button");
    enhBtn.type = "button";
    enhBtn.className = "btn";
    enhBtn.textContent = t("lab.enhance");
    enhBtn.addEventListener("click", () => {
      if (onEnhance) onEnhance(p.id);
    });
    actions.append(useBtn, enhBtn);
    head.append(left, actions);
    card.appendChild(head);

    // Telemetry strip with inline hints
    const tele = document.createElement("div");
    tele.className = "telemetry-grid";
    if (tr) {
      const pctNum = tr.total_params ? (tr.trainable_params / tr.total_params) * 100 : 0;
      const pctParam = pctNum.toFixed(2);
      const frozenPct = (100 - pctNum).toFixed(2);
      tele.append(
        teleBox(t("models.params"), `${tr.total_params_m}M`, t("specs.hints.params")),
        teleBox(
          "LoRA",
          `${tr.trainable_params_m}M (${pctParam}%)`,
          t("specs.frozen_pct", { pct: frozenPct }),
        ),
        teleBox(
          "Eval Loss",
          `${tr.eval_loss_base ?? "-"} → ${tr.eval_loss_best ?? "-"}`,
          t("specs.hints.eval_loss"),
        ),
        teleBox(
          "Epoch / Örnek",
          `${tr.epochs} / ${tr.train_samples}`,
          t("specs.hints.epoch_samples"),
        ),
        teleBox("Peak VRAM", formatMbGb(tr.peak_vram_mb), t("specs.hints.peak_vram")),
        teleBox(
          t("specs.train_duration"),
          formatSecHuman(tr.duration_sec),
          t("specs.hints.train_duration"),
        ),
        teleBox(
          t("specs.weights_size"),
          (arch && arch.weights_size_human) || "-",
          t("specs.hints.weights_size"),
        ),
        teleBox(t("specs.dtype"), (arch && arch.dtype) || "-", t("specs.hints.dtype")),
      );
    } else {
      tele.append(
        teleBox(t("lab.score"), `${mt.score ?? 0}/100`, t("specs.hints.score")),
        teleBox("SNR", `${mt.snr_db ?? 0} dB`, t("specs.hints.snr")),
        teleBox("RMS", `${mt.rms_db ?? 0} dBFS`, t("specs.hints.rms")),
        teleBox("Clip", `${mt.clip_pct ?? 0}%`, t("specs.hints.clip")),
        teleBox(
          t("specs.sample_rate"),
          `${Math.round((mt.sample_rate || 24000) / 1000)} kHz`,
          t("specs.hints.sample_rate"),
        ),
        teleBox(t("specs.samples"), String(p.sample_count || 0), t("specs.hints.samples")),
        teleBox(
          t("specs.ref_duration"),
          formatDuration(p.reference_duration || 0),
          t("specs.hints.ref_duration"),
        ),
        teleBox(
          t("specs.version"),
          p.version_str ? `v${p.version_str}` : `v${p.version || 1}`,
          t("specs.hints.version"),
        ),
      );
    }
    card.appendChild(tele);

    // Architecture key-values (from config.json) with inline explanations
    if (arch) {
      const archTitle = document.createElement("h4");
      archTitle.className = "card-title";
      archTitle.textContent = t("specs.arch_title");
      const kvGrid = document.createElement("div");
      kvGrid.className = "grid-cards";
      const k1 = document.createElement("div");
      k1.className = "kv-list";
      k1.append(
        kvRow(
          "Architecture",
          `${arch.architecture || "-"} / ${arch.llm_architecture || "-"}`,
          t("specs.hints.arch_backbone"),
        ),
        kvRow("Hidden Layers", String(arch.num_layers ?? "-"), t("specs.hints.arch_layers")),
        kvRow("Hidden Size", String(arch.hidden_size ?? "-"), t("specs.hints.arch_hidden")),
        kvRow(
          "Attention / KV Heads",
          `${arch.num_attention_heads ?? "-"} / ${arch.num_kv_heads ?? "-"}`,
          t("specs.hints.arch_heads"),
        ),
        kvRow(
          "Head Dim / Intermediate",
          `${arch.head_dim ?? "-"} / ${arch.intermediate_size ?? "-"}`,
          t("specs.hints.arch_head_dim"),
        ),
      );
      const k2 = document.createElement("div");
      k2.className = "kv-list";
      k2.append(
        kvRow("Text Vocab", String(arch.vocab_size ?? "-"), t("specs.hints.arch_vocab")),
        kvRow("Max Context", String(arch.max_context ?? "-"), t("specs.hints.arch_context")),
        kvRow(
          "Audio Codebooks",
          `${arch.num_audio_codebook ?? "-"} (vocab ${arch.audio_vocab_size ?? "-"})`,
          t("specs.hints.arch_codebooks"),
        ),
        kvRow(
          "Codebook Weights",
          (arch.audio_codebook_weights || []).join(", ") || "-",
          t("specs.hints.arch_weights"),
        ),
        kvRow("Transformers", arch.transformers_version || "-", t("specs.hints.arch_transformers")),
      );
      kvGrid.append(k1, k2);
      card.append(archTitle, kvGrid);
    }

    // Epoch loss history table + explanatory note
    if (tr && Array.isArray(tr.epochs_history) && tr.epochs_history.length) {
      const et = document.createElement("h4");
      et.className = "card-title";
      et.textContent = t("specs.epoch_history");
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const rows = tr.epochs_history.map((e) => {
        const tl = Number(e.train_loss || 0);
        const el = Number(e.eval_loss || 0);
        return [String(e.epoch), tl.toFixed(4), el.toFixed(4), (el - tl).toFixed(4)];
      });
      wrap.appendChild(makeTable(["Epoch", "Train Loss", "Eval Loss", "Gap (Eval−Train)"], rows));
      const enote = document.createElement("div");
      enote.className = "muted";
      enote.textContent = t("specs.epoch_note");
      card.append(et, wrap, enote);
    }

    // A/B test summary + explanatory note
    if (tr && tr.ab_test && tr.ab_test.baz && tr.ab_test.egitilmis) {
      const ab = tr.ab_test;
      const abt = document.createElement("div");
      abt.className = "notice value-mono";
      abt.textContent = `A/B Test — Base: ${ab.baz.sure}s · RMS ${ab.baz.rms}  |  Trained: ${ab.egitilmis.sure}s · RMS ${ab.egitilmis.rms}`;
      const abNote = document.createElement("div");
      abNote.className = "muted";
      abNote.textContent = t("specs.ab_note");
      card.append(abt, abNote);
    }

    // Version history for cloned voices
    if (!tr && Array.isArray(p.history) && p.history.length > 0) {
      const ht = document.createElement("h4");
      ht.className = "card-title";
      ht.textContent = t("specs.version_history");
      const wrap = document.createElement("div");
      wrap.className = "table-wrap";
      const rows = p.history.map((h) => [
        h.version_str ? `v${h.version_str}` : `v${h.version}`,
        `${h.score}/100`,
        `${h.snr_db} dB`,
        formatDuration(h.duration),
        String(h.samples),
      ]);
      wrap.appendChild(
        makeTable([t("specs.version"), t("lab.score"), "SNR", t("specs.ref_duration"), t("specs.samples")], rows),
      );
      card.append(ht, wrap);
    }

    return card;
  }

  function render(data) {
    lastData = data;
    if (!data) return;

    // 1. User profiles FIRST (en üstte)
    if (profilesWrap) {
      profilesWrap.innerHTML = "";
      const headCard = document.createElement("div");
      headCard.className = "card";
      const h = document.createElement("div");
      h.className = "card-header";
      const tEl = document.createElement("h3");
      tEl.className = "card-title";
      tEl.textContent = t("specs.profiles_title");
      const cnt = document.createElement("span");
      cnt.className = "badge";
      cnt.textContent = String((data.profiles || []).length);
      h.append(tEl, cnt);
      headCard.appendChild(h);

      const profiles = data.profiles || [];
      if (!profiles.length) {
        const empty = document.createElement("div");
        empty.className = "muted";
        empty.textContent = t("lab.no_profiles");
        headCard.appendChild(empty);
        profilesWrap.appendChild(headCard);
      } else {
        profilesWrap.appendChild(headCard);
        for (const p of profiles) {
          profilesWrap.appendChild(renderProfileCard(p));
        }
      }
    }

    // 1b. "Meraklısına" technical explainer
    renderExplainer();

    // 2. Catalog models
    if (catalogWrap) {
      catalogWrap.innerHTML = "";
      const rows = (data.catalog_models || []).map((m) => {
        const sc = m.scores || {};
        const sp = m.specs || {};
        return [
          t(`models.tiers.${m.tier}`),
          m.name,
          sp.architecture || "-",
          sp.params || "-",
          sp.sample_rate || "-",
          `${m.vram_clone} / ${m.vram_gen}`,
          `${m.min_record_sec}s (${m.rec_record_sec}s)`,
          sp.rtf || "-",
          `${sc.overall}/100`,
          `${sc.numbers} / ${sc.pronunciation} / ${sc.prosody}`,
          `${m.size_gb} GB`,
          m.runtime_available ? "OK" : m.runtime_pkg || m.runtime,
        ];
      });
      catalogWrap.appendChild(
        makeTable(
          [
            t("models.tier_col"),
            t("models.name_col"),
            t("models.arch"),
            t("models.params"),
            t("specs.sample_rate"),
            "VRAM (Clone/Gen)",
            t("models.min_record"),
            t("models.rtf"),
            t("models.score"),
            `${t("models.score_numbers")} / ${t("models.score_pron")} / ${t("models.score_prosody")}`,
            "Disk",
            "Runtime",
          ],
          rows,
        ),
      );
    }

    // 3. Built-in presets
    if (presetsWrap) {
      presetsWrap.innerHTML = "";
      const rows = (data.presets || []).map((p) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn";
        btn.textContent = t("specs.use_in_studio");
        btn.addEventListener("click", () => {
          if (onUseInStudio) onUseInStudio(p.id);
        });
        return [
          p.id,
          p.style_key === "auto" ? t("presets.auto") : p.name,
          p.gender,
          t(`presets.styles.${p.style_key}`),
          p.instruct || "(auto)",
          btn,
        ];
      });
      presetsWrap.appendChild(
        makeTable(["ID", t("lab.name"), "Gender", "Style", "OmniVoice instruct", ""], rows),
      );
    }

    // 4. Raw JSON
    if (jsonPre) {
      jsonPre.textContent = JSON.stringify(data, null, 2);
    }
  }

  async function refresh() {
    try {
      const data = await api("GET", "/api/specs");
      render(data);
    } catch (err) {
      onToast(t(`errors.${err.code || "network"}`), "error");
    }
  }

  if (copyJsonBtn) {
    copyJsonBtn.addEventListener("click", async () => {
      if (!lastData) return;
      const txt = JSON.stringify(lastData, null, 2);
      try {
        await navigator.clipboard.writeText(txt);
        onToast(t("studio.copied"), "ok");
      } catch {
        onToast(t("errors.network"), "error");
      }
    });
  }

  function refreshLabels() {
    if (lastData) render(lastData);
  }

  return { refresh, refreshLabels };
}
