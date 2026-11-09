/** Build the browsable bookshop from the GitHub Pages notes manifest. */
(() => {
  "use strict";

  const shelves = document.querySelector("[data-shelves]");
  const filters = document.querySelector("[data-shelf-filters]");
  const search = document.querySelector("[data-shelf-search]");
  const count = document.querySelector("[data-shelf-count]");
  if (!shelves || !filters || !search) return;

  const collections = {
    llm: { name: "大语言模型", en: "LANGUAGE MODELS", number: "01", description: "从注意力机制到模型内部的每一个齿轮" },
    vlm: { name: "视觉与多模态", en: "VISION & MULTIMODAL", number: "02", description: "让文字与图像在同一页相遇" },
    generative: { name: "生成式模型", en: "GENERATIVE", number: "03", description: "记录从噪声到图像的过程" },
    rl: { name: "强化学习", en: "REINFORCEMENT LEARNING", number: "04", description: "关于选择、反馈与不断改进" },
    infra: { name: "推理与工程", en: "SYSTEMS & INFRA", number: "05", description: "模型跑起来以后发生的事" },
    ml: { name: "机器学习基础", en: "FOUNDATIONS", number: "06", description: "偶尔也回到最开始的地方" }
  };
  const order = Object.keys(collections);
  let notes = [];
  let activeCategory = "all";

  fetch("./data/notes.json")
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((payload) => {
      notes = Array.isArray(payload.notes) ? payload.notes : [];
      if (!notes.length) throw new Error("No notes in manifest");
      renderFilters();
      renderShelves();
    })
    .catch(() => {
      shelves.innerHTML = '<p class="bookstore-empty">书架暂时打不开。请稍后刷新，或者从首页进入笔记。</p>';
      filters.innerHTML = "";
      if (count) count.textContent = "暂时无法读取";
    });

  function escapeHtml(value = "") {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
  }

  function categoryName(category) {
    return collections[category]?.name || category || "未分类";
  }

  function renderFilters() {
    const categories = [...new Set(notes.map((note) => note.category).filter(Boolean))]
      .sort((a, b) => (order.indexOf(a) < 0 ? 99 : order.indexOf(a)) - (order.indexOf(b) < 0 ? 99 : order.indexOf(b)));
    filters.innerHTML = [
      `<button class="bookstore-filter is-active" type="button" data-shelf-filter="all" aria-pressed="true">全部书架 <span>${notes.length}</span></button>`,
      ...categories.map((category) => `<button class="bookstore-filter" type="button" data-shelf-filter="${escapeHtml(category)}" aria-pressed="false">${escapeHtml(categoryName(category))} <span>${notes.filter((note) => note.category === category).length}</span></button>`)
    ].join("");
    filters.addEventListener("click", (event) => {
      const button = event.target.closest("[data-shelf-filter]");
      if (!button || !filters.contains(button)) return;
      activeCategory = button.dataset.shelfFilter;
      filters.querySelectorAll("[data-shelf-filter]").forEach((item) => {
        const selected = item === button;
        item.classList.toggle("is-active", selected);
        item.setAttribute("aria-pressed", String(selected));
      });
      renderShelves();
    });
    search.addEventListener("input", renderShelves);
  }

  function renderShelves() {
    const query = search.value.trim().toLocaleLowerCase();
    const visible = notes.filter((note) => {
      const matchesCategory = activeCategory === "all" || note.category === activeCategory;
      const haystack = [note.title, note.categoryLabel, note.excerpt, ...(note.tags || [])].join(" ").toLocaleLowerCase();
      return matchesCategory && (!query || haystack.includes(query));
    });
    if (count) count.textContent = query || activeCategory !== "all" ? `找到 ${visible.length} 本笔记` : `共 ${visible.length} 本笔记 · ${new Set(visible.map((note) => note.category)).size} 个书架`;
    if (!visible.length) {
      shelves.innerHTML = '<div class="bookstore-empty"><span aria-hidden="true">✦</span><p>这排书架暂时没有找到。换个关键词，再逛逛吧。</p></div>';
      return;
    }

    const categories = [...new Set(visible.map((note) => note.category))]
      .sort((a, b) => (order.indexOf(a) < 0 ? 99 : order.indexOf(a)) - (order.indexOf(b) < 0 ? 99 : order.indexOf(b)));
    shelves.innerHTML = categories.map((category) => {
      const config = collections[category] || { name: categoryName(category), en: "NOTES", number: "·", description: "随手记下的学习片段" };
      const books = visible.filter((note) => note.category === category);
      const id = `shelf-${category.replace(/[^a-z0-9_-]/gi, "-")}`;
      return `<section class="bookstore-shelf" data-shelf-category="${escapeHtml(category)}" aria-labelledby="${id}">
        <div class="bookstore-shelf-heading"><div class="bookstore-shelf-title"><span class="bookstore-shelf-number">${escapeHtml(config.number)}</span><div><span class="bookstore-shelf-en">${escapeHtml(config.en)}</span><h2 id="${id}">${escapeHtml(config.name)}</h2></div></div><p>${escapeHtml(config.description)}</p><span class="bookstore-shelf-total">${books.length} 本</span></div>
        <div class="bookstore-shelf-case"><div class="bookstore-book-row" role="list" aria-label="${escapeHtml(config.name)}书架">${books.map((note, index) => renderBook(note, index)).join("")}</div><div class="bookstore-shelf-plank" aria-hidden="true"></div></div>
      </section>`;
    }).join("");
  }

  function renderBook(note, index) {
    const title = String(note.title || "未命名笔记");
    const shortTitle = title.replace(/笔记$/, "").split(/[：:]/)[0].replace("VLM Learning Roadmap", "VLM Roadmap") || title;
    const number = String(index + 1).padStart(2, "0");
    const href = `./note.html?file=${encodeURIComponent(note.key || "")}`;
    return `<div class="bookstore-book-slot" role="listitem"><a class="bookstore-book" href="${href}" data-category="${escapeHtml(note.category || "")}" aria-label="阅读《${escapeHtml(title)}》" title="${escapeHtml(title)}">
      <span class="bookstore-book-top" aria-hidden="true">${number}</span><span class="bookstore-book-title">${escapeHtml(shortTitle)}</span><span class="bookstore-book-mark" aria-hidden="true">✦</span>
      </a><span class="bookstore-book-caption" aria-hidden="true">${escapeHtml(shortTitle)}</span></div>`;
  }
})();
