"use strict";
{
  const $ = (q, e = document) => e.querySelector(q), $$ = (q, e = document) => [...e.querySelectorAll(q)];
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const el = (tag, set = {}, ...kids) => { const e = document.createElement(tag); Object.assign(e, set); e.append(...kids); return e; };

  // Films play while they are seen, and only then are they loaded.
  const watch = new IntersectionObserver(list => list.forEach(({ target: v, isIntersecting: on }) => {
    if (on && !v.src) v.src = v.dataset.film;
    if (still) v.controls = true; else if (on) v.play().catch(() => { v.controls = true; }); else v.pause();
  }), { rootMargin: "120px" });
  $$("video[data-film]").forEach(v => watch.observe(v));
  $("#copy-bibtex").onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText($("#bibtex").textContent); b.textContent = "Copied"; } catch { b.textContent = "Copying was refused"; } setTimeout(() => { b.textContent = "Copy BibTeX"; }, 1800); };

  // Opening film: with transparency where the browser can show it, otherwise on white.
  const lead = $("#lead-film"), clear = lead.canPlayType('video/webm; codecs="vp9"') && !/^((?!chrome|chromium|android|crios|fxios).)*safari/i.test(navigator.userAgent);
  $("#cover").classList.toggle("opaque", !clear);
  if (!still) { lead.src = clear ? "films/cross_cover.webm" : "films/cross_cover.mp4"; lead.play().catch(() => {}); }
  new IntersectionObserver(([e]) => { if (!still) e.isIntersecting ? lead.play().catch(() => {}) : lead.pause(); }).observe(lead);

  // The whole planner, printed as large as it fits.
  const sheet = $("#sheet"), text = CODE["plan.c"].trimEnd().replace(/\t/g, "  ").split("\n");
  const print = () => {
    const w = sheet.clientWidth, h = sheet.clientHeight, dpr = Math.min(3, devicePixelRatio || 1); if (!w) return;
    sheet.width = w * dpr; sheet.height = h * dpr;
    const g = sheet.getContext("2d"), wide = 104; g.scale(dpr, dpr);
    let size = 12, rows, cols;
    do { size -= .02; rows = Math.floor(h / (size * 1.28)); cols = w / (size * .6 * wide); } while (Math.ceil(text.length / rows) > cols && size > 1);
    const step = w / Math.ceil(text.length / rows);
    g.font = `400 ${size}px "Geist Mono", monospace`; g.textBaseline = "top";
    text.forEach((line, i) => { g.fillStyle = /^\s*\/\//.test(line) ? "#c3c8cd" : "#8b9299"; g.fillText(line.slice(0, wide), Math.floor(i / rows) * step, (i % rows) * size * 1.28); });
  };

  // Scaled gains beside the X2's gains
  $("#levels").append(...DATA.levels.map(([who, a, b, c, d]) => el("div", {}, el("h4", { textContent: who }), ...[["Scaled gains", a, b, "#3f6bf0"], ["X2's gains", c, d, "#a5b9f7"]].map(([name, x, n, tone]) => {
    const bar = el("i"); bar.style.cssText = `width:${100 * x / n}%;--k:${tone}`;
    return el("div", { className: "row" }, el("span", { textContent: name }), el("div", {}, bar), el("span", { textContent: `${x} of ${n}` }));
  }))));

  // Code viewer
  const listing = $(".listing"), pre = $("pre", listing), files = $(".files"), size = $(".size"); let now = "";
  const words = { c: /\b(?:static|const|inline|void|double|float|int|char|struct|enum|typedef|return|if|else|for|while|do|break|continue|sizeof|restrict)\b|#\w+/g, py: /\b(?:def|class|return|if|elif|else|for|while|in|import|from|as|not|and|or|None|True|False|self|lambda|break|continue|assert)\b/g };
  const paint = (line, py) => {
    const out = [], cut = line.search(py ? /#|"""/ : /\/\//), code = cut < 0 ? line : line.slice(0, cut); let at = 0;
    for (const m of code.matchAll(words[py ? "py" : "c"])) { out.push(code.slice(at, m.index), el("span", { className: "k", textContent: m[0] })); at = m.index + m[0].length; }
    out.push(code.slice(at)); if (cut >= 0) out.push(el("span", { className: "c", textContent: line.slice(cut) })); return out;
  };
  const show = file => {
    const body = CODE[now = file], all = body.trimEnd().split("\n");
    pre.replaceChildren(...all.map((l, i) => { const d = el("div", {}, ...paint(l, file.endsWith("py"))); d.dataset.n = i + 1; return d; }));
    size.textContent = `${all.length.toLocaleString("en-US")} lines, ${(new Blob([body]).size / 1000).toFixed(1)} KB`; listing.scrollTo(0, 0);
    files.replaceChildren(...Object.keys(CODE).map(f => { const b = el("button", { textContent: f, onclick: () => show(f) }); b.setAttribute("aria-pressed", f === file); return b; }));
  };
  show("plan.c");
  $("#copy").onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText(CODE[now]); b.textContent = "Copied"; } catch { b.textContent = "Copying was refused"; } setTimeout(() => { b.textContent = "Copy file"; }, 1800); };

  let width = 0; new ResizeObserver(() => { if (innerWidth !== width) { width = innerWidth; print(); } }).observe(document.body);
  print(); document.fonts.ready.then(print);
}
