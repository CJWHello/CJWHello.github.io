/** Build the browsable bookshop from the GitHub Pages notes manifest. */
(() => {
  "use strict";

  const shelves = document.querySelector("[data-shelves]");
  const filters = document.querySelector("[data-shelf-filters]");
  const search = document.querySelector("[data-shelf-search]");
  const count = document.querySelector("[data-shelf-count]");
  if (!shelves || !filters || !search) return;

  const collections = {
    llm: { name: "大语言模型", description: "从注意力机制到模型内部的每一个齿轮" },
    vlm: { name: "视觉与多模态", description: "让文字与图像在同一页相遇" },
    generative: { name: "生成式模型", description: "记录从噪声到图像的过程" },
    rl: { name: "强化学习", description: "关于选择、反馈与不断改进" },
    infra: { name: "推理与工程", description: "模型跑起来以后发生的事" },
    ml: { name: "机器学习基础", description: "偶尔也回到最开始的地方" }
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
      shelves.innerHTML = '<p class="bookstore-empty">没有找到匹配的笔记，试试其他关键词或主题。</p>';
      return;
    }

    const categories = [...new Set(visible.map((note) => note.category))]
      .sort((a, b) => (order.indexOf(a) < 0 ? 99 : order.indexOf(a)) - (order.indexOf(b) < 0 ? 99 : order.indexOf(b)));
    shelves.innerHTML = categories.map((category) => {
      const config = collections[category] || { name: categoryName(category), description: "随手记下的学习片段" };
      const books = visible.filter((note) => note.category === category);
      const id = `shelf-${encodeURIComponent(category)}`;
      return `<section class="bookstore-shelf" data-shelf-category="${escapeHtml(category)}" aria-labelledby="${id}">
        <header class="bookstore-shelf-heading">
          <h2 id="${id}">${escapeHtml(config.name)}</h2><span class="bookstore-shelf-total">${books.length} 本</span>
          <p>${escapeHtml(config.description)}</p>
        </header>
        <ul class="bookstore-book-row">${books.map(renderBook).join("")}</ul>
      </section>`;
    }).join("");
  }

  function renderBook(note) {
    const title = String(note.title || "未命名笔记");
    const coverTitle = title.replace(/笔记$/, "") || title;
    const href = `./note.html?file=${encodeURIComponent(note.key || "")}`;
    return `<li><a class="bookstore-book" href="${href}" aria-label="阅读《${escapeHtml(title)}》" title="${escapeHtml(title)}">
      <span class="bookstore-book-title">${escapeHtml(coverTitle)}</span>
    </a></li>`;
  }
})();
