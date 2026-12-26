import { t, tRaw } from "./i18n.js";

function makeBulletCard(title, items) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h3");
  h.className = "card-title";
  h.textContent = title;
  const ul = document.createElement("ul");
  ul.className = "guide-list";
  for (const text of items) {
    const li = document.createElement("li");
    li.textContent = text;
    ul.appendChild(li);
  }
  card.append(h, ul);
  return card;
}

function makeMatrixCard(filter = "") {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h3");
  h.className = "card-title";
  h.textContent = t("guide.matrix.title");

  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  const table = document.createElement("table");
  table.className = "matrix-table";

  const headers = tRaw("guide.matrix.headers") || [];
  const rows = tRaw("guide.matrix.rows") || [];
  const q = filter.trim().toLowerCase();
  const visibleRows = q
    ? rows.filter((r) => r.some((cell) => String(cell).toLowerCase().includes(q)))
    : rows;

  if (!visibleRows.length) return null;

  const thead = document.createElement("thead");
  const htr = document.createElement("tr");
  for (const col of headers) {
    const th = document.createElement("th");
    th.textContent = col;
    htr.appendChild(th);
  }
  thead.appendChild(htr);

  const tbody = document.createElement("tbody");
  for (const r of visibleRows) {
    const tr = document.createElement("tr");
    for (const cell of r) {
      const td = document.createElement("td");
      td.textContent = cell;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  wrap.appendChild(table);
  card.append(h, wrap);
  return card;
}

export function initGuide() {
  const tabBtns = document.querySelectorAll("#guide-tabs button");
  const searchInput = document.getElementById("guide-search");
  const content = document.getElementById("guide-content");

  let activeTab = "keys";

  function renderSectionGroup(key, filter) {
    const sections = tRaw(`guide.sections.${key}`) || [];
    const q = filter.trim().toLowerCase();
    const cards = [];
    for (const sec of sections) {
      const items = Array.isArray(sec.items) ? sec.items : [];
      const matched = q
        ? items.filter(
            (it) =>
              it.toLowerCase().includes(q) ||
              (sec.title || "").toLowerCase().includes(q),
          )
        : items;
      if (matched.length) {
        cards.push(makeBulletCard(sec.title, matched));
      }
    }
    return cards;
  }

  function render() {
    tabBtns.forEach((b) => b.classList.toggle("active", b.dataset.gtab === activeTab));
    content.innerHTML = "";
    const q = searchInput ? searchInput.value : "";

    const tabsToRender = q.trim()
      ? ["keys", "matrix", "recording", "studio", "troubleshooting"]
      : [activeTab];

    let renderedAny = false;
    for (const tab of tabsToRender) {
      if (tab === "matrix") {
        const mc = makeMatrixCard(q);
        if (mc) {
          content.appendChild(mc);
          renderedAny = true;
        }
      } else {
        const cards = renderSectionGroup(tab, q);
        if (cards.length) {
          const grid = document.createElement("div");
          grid.className = cards.length > 1 ? "grid-cards" : "stack";
          cards.forEach((c) => grid.appendChild(c));
          content.appendChild(grid);
          renderedAny = true;
        }
      }
    }

    if (!renderedAny) {
      const empty = document.createElement("div");
      empty.className = "card muted";
      empty.textContent = t("guide.no_results");
      content.appendChild(empty);
    }
  }

  tabBtns.forEach((b) => {
    b.addEventListener("click", () => {
      activeTab = b.dataset.gtab;
      render();
    });
  });

  if (searchInput) {
    searchInput.addEventListener("input", render);
  }

  render();
  return { render };
}
