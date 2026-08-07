/**
 * Builds the Notes index from data/notes.json.
 * Browser cannot list GitHub Pages directories, so the JSON manifest is the source of truth.
 */
(() => {
  "use strict";

  const grid = document.querySelector(".notes-compact-grid");
  const filterBar = document.querySelector(".filter-bar");
  const pagination = document.querySelector("[data-notes-pagination]");
  if (!grid || !filterBar) return;

  const pageSize = 8;
  let activeFilter = "all";
  let currentPage = 1;

  fetch("./data/notes.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((payload) => {
      const notes = Array.isArray(payload.notes) ? payload.notes : [];
      if (!notes.length) return;
      renderFilters(notes);
      renderNotes(notes);
    })
    .catch(() => {
      /* Keep static fallback cards. */
    });

  function escapeHtml(value = "") {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  function formatCategoryLabel(category) {
    const value = String(category || "").trim();
    if (!value) return "Note";
    if (value.length <= 4) return value.toUpperCase();
    return value
      .split(/[-_\s]+/)
      .filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
      .join(" ");
  }

  function uniqueCategories(notes) {
    const seen = new Map();
    notes.forEach((note) => {
      if (!note.category) return;
      if (!seen.has(note.category)) {
        seen.set(note.category, note.categoryLabel || formatCategoryLabel(note.category));
      }
    });
    return [...seen.entries()].map(([key, label]) => ({ key, label }));
  }

  function renderFilters(notes) {
    const categories = uniqueCategories(notes);
    filterBar.innerHTML = [
      '<button class="filter-button active" type="button" data-filter="all">All</button>',
      ...categories.map((category) => `<button class="filter-button" type="button" data-filter="${escapeHtml(category.key)}">${escapeHtml(category.label)}</button>`)
    ].join("");

    filterBar.querySelectorAll("[data-filter]").forEach((button) => {
      button.addEventListener("click", () => {
        activeFilter = button.dataset.filter || "all";
        currentPage = 1;
        filterBar.querySelectorAll("[data-filter]").forEach((item) => {
          item.classList.toggle("active", item === button);
        });
        renderNotes(notes);
      });
    });
  }

  function renderNotes(notes) {
    const visibleNotes = activeFilter === "all" ? notes : notes.filter((note) => note.category === activeFilter);
    const pageCount = Math.max(1, Math.ceil(visibleNotes.length / pageSize));
    currentPage = Math.min(currentPage, pageCount);
    const start = (currentPage - 1) * pageSize;
    const pageNotes = visibleNotes.slice(start, start + pageSize);

    grid.innerHTML = pageNotes.map((note, index) => renderCard(note, start + index)).join("");
    grid.querySelectorAll(".reveal").forEach((node) => node.classList.add("is-visible"));
    renderPagination(notes, pageCount, visibleNotes.length);
  }

  function renderPagination(notes, pageCount, total) {
    if (!pagination) return;
    if (total <= pageSize) {
      pagination.innerHTML = "";
      pagination.hidden = true;
      return;
    }

    pagination.hidden = false;
    const pageButtons = Array.from({ length: pageCount }, (_, index) => {
      const page = index + 1;
      const activeClass = page === currentPage ? " active" : "";
      const currentAttr = page === currentPage ? ' aria-current="page"' : "";
      return `<button class="notes-page-button${activeClass}" type="button" data-page="${page}"${currentAttr}>${page}</button>`;
    }).join("");

    pagination.innerHTML = `
      <button class="notes-page-button notes-page-arrow" type="button" data-page-action="prev" aria-label="Previous page" ${currentPage === 1 ? "disabled" : ""}>
        <i class="fa-solid fa-chevron-left" aria-hidden="true"></i>
      </button>
      ${pageButtons}
      <button class="notes-page-button notes-page-arrow" type="button" data-page-action="next" aria-label="Next page" ${currentPage === pageCount ? "disabled" : ""}>
        <i class="fa-solid fa-chevron-right" aria-hidden="true"></i>
      </button>
    `;

    pagination.querySelectorAll("[data-page]").forEach((button) => {
      button.addEventListener("click", () => {
        currentPage = Number(button.dataset.page) || 1;
        renderNotes(notes);
      });
    });

    pagination.querySelectorAll("[data-page-action]").forEach((button) => {
      button.addEventListener("click", () => {
        currentPage += button.dataset.pageAction === "next" ? 1 : -1;
        currentPage = Math.min(Math.max(currentPage, 1), pageCount);
        renderNotes(notes);
      });
    });
  }

  function renderCoverTitle(title) {
    return String(title || "")
      .split(/([\u3400-\u9FFF]+)/)
      .filter((part) => part && part.trim())
      .map((part) => {
        const className = /[\u3400-\u9FFF]/.test(part) ? "note-cover-zh" : "note-cover-en";
        return `<span class="${className}">${escapeHtml(part.trim())}</span>`;
      })
      .join("");
  }

  function renderCrestLabel(note) {
    const value = String(note.categoryLabel || note.category || "N").trim();
    const parts = value.split(/[-_\s]+/).filter(Boolean);
    if (!parts.length) return "N";
    return escapeHtml(parts.slice(0, 2).map((part) => part.charAt(0).toUpperCase()).join(""));
  }

  function renderCard(note, index) {
    const href = `./note.html?file=${encodeURIComponent(note.key || "")}`;
    const tags = (note.tags || []).map((tag) => `<span>${escapeHtml(tag)}</span>`).join("");
    const categoryLabel = note.categoryLabel || formatCategoryLabel(note.category);
    const volume = String(index + 1).padStart(2, "0");
    const title = note.title || "Untitled Note";

    return `
      <a class="project-card note-card-link note-book-card reveal is-visible" href="${href}" data-category="${escapeHtml(note.category || "")}" aria-label="Read ${escapeHtml(title)}">
        <span class="note-corner note-corner-top-left" aria-hidden="true"></span>
        <span class="note-corner note-corner-top-right" aria-hidden="true"></span>
        <span class="note-corner note-corner-bottom-left" aria-hidden="true"></span>
        <span class="note-corner note-corner-bottom-right" aria-hidden="true"></span>
        <span class="note-volume-badge" aria-hidden="true">Vol. ${volume}</span>
        <div class="project-content">
          <div class="project-meta"><span>${escapeHtml(categoryLabel)}</span></div>
          <div class="note-cover-crest" aria-hidden="true">
            <span class="note-cover-crest-ring"></span>
            <span class="note-cover-crest-core">${renderCrestLabel(note)}</span>
          </div>
          <h2 class="note-cover-title">${renderCoverTitle(title)}</h2>
          <div class="tech-stack">${tags}</div>
        </div>
      </a>
    `;
  }
})();
