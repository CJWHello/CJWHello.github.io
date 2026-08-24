(() => {
  "use strict";

  const output = document.querySelector("[data-markdown-output]");
  const tocRoot = document.querySelector("[data-note-toc]");
  const tocBody = document.querySelector("[data-note-toc-body]");
  const rawLink = document.querySelector("[data-raw-note]");
  if (!output) return;
  let tocObserver = null;

  const fallbackNotes = [
    { key: "multimodal-roadmap", title: "多模态大模型算法学习路线", path: "./notes/vlm/多模态大模型算法学习路线.md" },
    { key: "diffusion-interview", title: "Diffusion 视频算法面试八股", path: "./notes/interview/Diffusion视频算法面试八股.md" },
    { key: "resume-projects", title: "简历项目", path: "./notes/projects/简历项目.md" }
  ];

  const params = new URLSearchParams(window.location.search);
  const key = params.get("file") || "multimodal-roadmap";
  const headings = [];

  const md = createMarkdownRenderer(headings);

  loadNotes()
    .then((notes) => {
      const note = notes.find((item) => item.key === key);

      if (!note?.path) {
        output.innerHTML = "<p>未找到对应笔记。请从笔记库重新进入。</p>";
        renderToc([]);
        return;
      }

      if (rawLink) rawLink.setAttribute("href", note.path);

      return fetch(withCacheBust(note.path), { cache: "no-store" })
        .then((response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.text();
        })
        .then((markdown) => {
          headings.length = 0;
          md.mermaidSources.length = 0;
          const prepared = preserveMath(markdown);
          const rendered = md.render(prepared.text);
          output.innerHTML = wrapTables(prepared.restore(rendered));
          renderToc(headings);
          bindTocSpy();
          renderMermaid(output, md.mermaidSources);
          document.title = `${note.title || fileNameFromPath(note.path)} | 恍如昨日`;

          renderMath(output);
        });
    })
    .catch(() => {
      output.innerHTML = [
        "<h2>笔记加载失败</h2>",
        "<p>如果你是直接双击打开 HTML，浏览器可能会阻止读取本地 Markdown 文件。</p>",
        "<p>部署到 GitHub Pages 后可以正常访问；本地预览建议运行 <code>python -m http.server 8080</code>。</p>"
      ].join("");
      renderToc([]);
    });

  function createMarkdownRenderer(headingStore) {
    if (!window.markdownit) {
      throw new Error("markdown-it unavailable");
    }

    const slugCount = new Map();
    const mermaidSources = [];
    const instance = window.markdownit({
      html: true,
      breaks: true,
      linkify: true,
      typographer: true
    });

    if (typeof window.markdownitTaskLists === "function") {
      instance.use(window.markdownitTaskLists, { enabled: true, label: true, labelAfter: true });
    }

    const defaultFence = instance.renderer.rules.fence
      || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
    instance.renderer.rules.fence = (tokens, idx, options, env, self) => {
      const token = tokens[idx];
      const language = token.info.trim().split(/\s+/)[0].toLowerCase();
      if (language !== "mermaid") return defaultFence(tokens, idx, options, env, self);

      const sourceIndex = mermaidSources.push(token.content) - 1;
      return `<div class="mermaid-placeholder" data-mermaid-index="${sourceIndex}" role="img" aria-label="Mermaid 图表加载中">图表正在加载...</div>`;
    };
    instance.mermaidSources = mermaidSources;

    const defaultHeadingOpen = instance.renderer.rules.heading_open
      || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
    instance.renderer.rules.heading_open = (tokens, idx, options, env, self) => {
      const inline = tokens[idx + 1];
      const text = inline?.content?.trim() || "";
      const level = Number(tokens[idx].tag.replace("h", ""));
      const slug = createSlug(text, slugCount);
      tokens[idx].attrSet("id", slug);
      if (level >= 1 && level <= 4) {
        headingStore.push({ level, text, slug });
      }
      return defaultHeadingOpen(tokens, idx, options, env, self);
    };

    const defaultImage = instance.renderer.rules.image
      || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
    instance.renderer.rules.image = (tokens, idx, options, env, self) => {
      const token = tokens[idx];
      const loadingIndex = token.attrIndex("loading");
      if (loadingIndex < 0) token.attrPush(["loading", "lazy"]);
      else token.attrs[loadingIndex][1] = "lazy";
      return defaultImage(tokens, idx, options, env, self);
    };

    const defaultLinkOpen = instance.renderer.rules.link_open
      || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
    instance.renderer.rules.link_open = (tokens, idx, options, env, self) => {
      const token = tokens[idx];
      setOrPushAttr(token, "target", "_blank");
      setOrPushAttr(token, "rel", "noopener");
      return defaultLinkOpen(tokens, idx, options, env, self);
    };

    return instance;
  }

  async function renderMermaid(root, sources) {
    const placeholders = [...root.querySelectorAll("[data-mermaid-index]")];
    if (!placeholders.length) return;

    if (!window.mermaid?.run) {
      placeholders.forEach((node) => {
        node.className = "mermaid-error";
        node.textContent = "图表暂时无法渲染，请检查 Mermaid 资源是否加载成功。";
      });
      return;
    }

    placeholders.forEach((node) => {
      node.className = "mermaid";
      node.textContent = sources[Number(node.dataset.mermaidIndex)] || "";
    });
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: document.documentElement.getAttribute("data-theme") === "light" ? "default" : "dark"
    });

    try {
      await window.mermaid.run({ nodes: placeholders });
    } catch (error) {
      placeholders.forEach((node) => {
        node.className = "mermaid-error";
        node.textContent = "图表渲染失败，请检查 Mermaid 语法。";
      });
      console.error("Mermaid render failed", error);
    }
  }

  function renderMath(root) {
    if (window.MathJax?.typesetPromise) {
      window.MathJax.typesetPromise([root]).catch((error) => {
        console.error("MathJax render failed", error);
      });
      return;
    }

    // MathJax is loaded with defer in the document head. The reader script
    // can run first, so retry once after deferred scripts have completed.
    window.addEventListener("load", () => {
      if (window.MathJax?.typesetPromise) {
        window.MathJax.typesetPromise([root]).catch((error) => {
          console.error("MathJax render failed", error);
        });
      }
    }, { once: true });
  }

  function createSlug(text, slugCount) {
    const base = String(text || "")
      .toLowerCase()
      .replace(/<[^>]*>/g, "")
      .replace(/[^\p{L}\p{N}\s-]/gu, "")
      .trim()
      .replace(/\s+/g, "-")
      || "section";
    const count = slugCount.get(base) || 0;
    slugCount.set(base, count + 1);
    return count ? `${base}-${count}` : base;
  }

  function setOrPushAttr(token, name, value) {
    const index = token.attrIndex(name);
    if (index < 0) token.attrPush([name, value]);
    else token.attrs[index][1] = value;
  }

  function renderToc(items) {
    if (!tocRoot || !tocBody) return;
    if (!items.length) {
      tocBody.innerHTML = '<p class="note-toc-empty">当前笔记没有可用标题。</p>';
      return;
    }

    tocBody.innerHTML = [
      '<nav class="note-toc-nav" aria-label="Markdown outline">',
      items.map((item) => (
        `<a class="note-toc-link level-${item.level}" href="#${item.slug}" data-toc-link="${item.slug}">${escapeHtml(item.text)}</a>`
      )).join(""),
      "</nav>"
    ].join("");
  }

  function bindTocSpy() {
    const links = [...document.querySelectorAll("[data-toc-link]")];
    const sections = links
      .map((link) => {
        const slug = link.getAttribute("data-toc-link");
        const node = slug ? document.getElementById(slug) : null;
        return node ? { slug, node } : null;
      })
      .filter(Boolean);

    if (!links.length || !sections.length) return;

    const setActive = (slug) => {
      links.forEach((link) => {
        link.classList.toggle("is-active", link.getAttribute("data-toc-link") === slug);
      });
    };

    setActive(sections[0].slug);

    if (tocObserver) {
      tocObserver.disconnect();
    }

    tocObserver = new IntersectionObserver((entries) => {
      const visible = entries
        .filter((entry) => entry.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (!visible.length) return;
      setActive(visible[0].target.id);
    }, {
      rootMargin: "-20% 0px -65% 0px",
      threshold: [0, 1]
    });

    sections.forEach(({ node }) => tocObserver.observe(node));
  }

  function loadNotes() {
    return fetch(withCacheBust("./data/notes.json"), { cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((payload) => Array.isArray(payload.notes) ? payload.notes : fallbackNotes)
      .catch(() => fallbackNotes);
  }

  function withCacheBust(url) {
    const separator = url.includes("?") ? "&" : "?";
    return `${url}${separator}t=${Date.now()}`;
  }

  function fileNameFromPath(path) {
    return decodeURIComponent(path.split("/").pop().replace(/\.md$/i, ""));
  }

  function preserveMath(markdown) {
    const tokens = [];
    let text = preserveQuotedMath(markdown, tokens);

    text = text.replace(/```math\s*([\s\S]*?)```/g, (_, formula) => {
      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`<div class="math-block">$$${formula.trim()}$$</div>`);
      return token;
    });

    text = text.replace(/\\\[([\s\S]+?)\\\]/g, (_, formula) => {
      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`<div class="math-block">\\[${formula}\\]</div>`);
      return token;
    });

    text = text.replace(/\\\(([\s\S]+?)\\\)/g, (_, formula) => {
      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`\\(${formula}\\)`);
      return token;
    });

    text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, formula) => {
      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`<div class="math-block">$$${formula.trim()}$$</div>`);
      return token;
    });

    text = text.replace(/(^|[^$\\])\$([^\n$]+?)\$(?!\$)/g, (_, prefix, formula) => {
      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`${prefix}$${formula}$`);
      return token;
    });

    return {
      text,
      restore(rendered) {
        return tokens.reduce((acc, token, index) => acc.replaceAll(`@@MATH_${index}@@`, token), rendered);
      }
    };
  }

  function preserveQuotedMath(markdown, tokens) {
    const lines = markdown.split("\n");
    const outputLines = [];

    for (let index = 0; index < lines.length; index += 1) {
      const line = lines[index];
      const quoteDisplayOpen = line.match(/^\s*>\s*(\$\$|\\\[)\s*$/);
      if (!quoteDisplayOpen) {
        outputLines.push(line);
        continue;
      }

      const open = quoteDisplayOpen[1];
      const close = open === "$$" ? "$$" : "\\]";
      const body = [];

      while (index + 1 < lines.length) {
        index += 1;
        const current = lines[index];
        const match = current.match(/^\s*>\s?(.*)$/);
        if (!match) {
          body.push(current);
          continue;
        }

        const content = match[1];
        if (content.trim() === close) {
          break;
        }
        body.push(content);
      }

      const token = `@@MATH_${tokens.length}@@`;
      tokens.push(`<div class="math-block">${open}${body.join("\n").trim()}${close}</div>`);
      outputLines.push(`> ${token}`);
    }

    return outputLines.join("\n");
  }

  function wrapTables(html) {
    return html
      .replace(/<table>/g, '<div class="markdown-table-wrap"><table>')
      .replace(/<\/table>/g, "</table></div>");
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }
})();
