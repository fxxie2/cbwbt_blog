"use strict";
{
  const $ = (q, e = document) => e.querySelector(q), $$ = (q, e = document) => [...e.querySelectorAll(q)];
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const el = (tag, set = {}, ...kids) => { const e = document.createElement(tag); Object.assign(e, set); e.append(...kids); return e; };
  const NAME = { net: "SuperMimic", ours: "Ours" }, TONE = { net: "#a5abb2", ours: "#3f6bf0" };

  // Films play while they are seen, and only then are they loaded.
  const watch = new IntersectionObserver(list => list.forEach(({ target: v, isIntersecting: on }) => {
    if (on && !v.src) v.src = v.dataset.film || "films/" + v.closest("figure").id + ".mp4";
    if (still) v.controls = true; else if (on) v.play().catch(() => { v.controls = true; }); else v.pause();
  }), { rootMargin: "120px" });
  $$("video[data-film]").forEach(v => watch.observe(v));
  $("#copy-bibtex").onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText($("#bibtex").textContent); b.textContent = "Copied"; } catch { b.textContent = "Copying was refused"; } setTimeout(() => { b.textContent = "Copy BibTeX"; }, 1800); };

  // Opening film: with transparency where the browser can show it, otherwise on white. Safari plays the first kind without its transparency.
  const lead = $("#lead-film"), clear = lead.canPlayType('video/webm; codecs="vp9"') && !/^((?!chrome|chromium|android|crios|fxios).)*safari/i.test(navigator.userAgent);
  $("#cover").classList.toggle("opaque", !clear);
  if (!clear) lead.poster = "posters/cover-white.webp";
  if (!still) { lead.src = clear ? "films/cover.webm" : "films/cover.mp4"; lead.play().catch(() => {}); }
  new IntersectionObserver(([e]) => { if (!still) e.isIntersecting ? lead.play().catch(() => {}) : lead.pause(); }).observe(lead);

  // The whole planner, printed as large as it fits.
  const sheet = $("#sheet"), text = CODE.x2["plan.c"].trimEnd().replace(/\t/g, "  ").split("\n");
  const print = () => {
    const w = sheet.clientWidth, h = sheet.clientHeight, dpr = Math.min(3, devicePixelRatio || 1); if (!w) return;
    sheet.width = w * dpr; sheet.height = h * dpr;
    const g = sheet.getContext("2d"), wide = 104; g.scale(dpr, dpr);
    let size = 12, rows, cols;
    do { size -= .02; rows = Math.floor(h / (size * 1.28)); cols = w / (size * .6 * wide); } while (Math.ceil(text.length / rows) > cols && size > 1);
    const need = Math.ceil(text.length / rows), step = w / need;
    g.font = `400 ${size}px "Geist Mono", monospace`; g.textBaseline = "top";
    text.forEach((line, i) => { g.fillStyle = /^\s*\/\//.test(line) ? "#c3c8cd" : "#8b9299"; g.fillText(line.slice(0, wide), Math.floor(i / rows) * step, (i % rows) * size * 1.28); });
  };

  // Charts
  const NS = "http://www.w3.org/2000/svg";
  const svg = (box, height, draw) => {
    const s = document.createElementNS(NS, "svg"); box.append(s);
    const add = (tag, at, words) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (words != null) e.textContent = words; s.append(e); return e; };
    let was = 0;
    const redraw = () => { const w = box.clientWidth; if (!w || w === was) return; was = w; s.replaceChildren(); s.setAttribute("viewBox", `0 0 ${w} ${height}`); s.setAttribute("height", height); draw(add, w, height); };
    new ResizeObserver(redraw).observe(box); redraw(); return s;
  };
  const drift = (box, key, title, top, ticks) => svg(box, 250, (add, w, h) => {   // one value every 0.2 s
    const l = 44, b = 34, t = 34, x = s => l + (w - l - 12) * s / 10, y = v => h - b - (h - b - t) * Math.min(v, top) / top;
    add("text", { x: 0, y: 14, class: "strong" }, title);
    for (const v of ticks) { add("line", { x1: l, x2: w - 12, y1: y(v), y2: y(v), stroke: v ? "#12151718" : "#121517" }); add("text", { x: l - 8, y: y(v) + 5, "text-anchor": "end" }, v); }
    for (const s of [0, 2, 4, 6, 8, 10]) add("text", { x: x(s), y: h - 12, "text-anchor": "middle" }, s + (s === 10 ? " s" : ""));
    const q = DATA.estimate[key], at = k => (.02 + .2 * k), n = q[1].findLastIndex(v => v === v && v != null) + 1, path = a => a.slice(0, n).map((v, k) => `${k ? "L" : "M"}${x(at(k)).toFixed(1)} ${y(v).toFixed(1)}`).join("");
    add("path", { d: path(q[2]) + q[0].slice(0, n).map((v, k) => [k, v]).reverse().map(([k, v]) => `L${x(at(k)).toFixed(1)} ${y(v).toFixed(1)}`).join("") + "Z", fill: TONE.ours, opacity: .16 });
    add("path", { d: path(q[1]), fill: "none", stroke: TONE.ours, "stroke-width": 3, "stroke-linejoin": "round" });
  });
  drift($("[data-chart=place]"), "place_cm", "Horizontal error (cm)", 60, [0, 20, 40, 60]);
  drift($("[data-chart=height]"), "height_mm", "Height error (mm)", 4, [0, 1, 2, 3, 4]);
  svg($("[data-chart=time]"), 270, (add, w, h) => {
    const b = 46, t = 24, max = 21.5, s = DATA.time, p = s.hist.map(v => v / s.steps), top = Math.max(...p), x = v => 4 + (w - 12) * v / max, y = v => h - b - (h - b - t) * v / top;
    let d = `M${x(0)} ${y(0)}`; p.forEach((v, k) => { d += `L${x(k / 2)} ${y(v)}L${x((k + 1) / 2)} ${y(v)}`; }); d += `L${x(p.length / 2)} ${y(0)}Z`;
    add("path", { d, fill: TONE.ours, opacity: .32 }); add("path", { d, fill: "none", stroke: TONE.ours, "stroke-width": 1.8 });
    add("path", { d: `M${x(s.max)} ${h - b - 26}V${h - b}`, stroke: TONE.ours, "stroke-width": 2 });
    const near = s.max > 18; add("text", { x: x(s.max) - (near ? 5 : 0), y: h - b - (near ? 14 : 31), "text-anchor": near ? "end" : "middle", fill: "#2653d9" }, s.max.toFixed(1));
    add("line", { x1: x(0), x2: x(max), y1: h - b, y2: h - b, stroke: "#121517" });
    add("line", { x1: x(20), x2: x(20), y1: t, y2: h - b, stroke: "#121517", "stroke-dasharray": "3 4" }); add("text", { x: x(20) - 7, y: t + 10, "text-anchor": "end", class: "strong" }, "20 ms available");
    for (const v of [0, 5, 10, 15, 20]) add("text", { x: x(v), y: h - b + 20, "text-anchor": v ? "middle" : "start" }, v);
    add("text", { x: w / 2, y: h - 4, "text-anchor": "middle" }, "Processor time of a step (ms)"); add("text", { x: x(0), y: 12 }, "Share of steps");
  });

  // Finished runs by type of motion
  $("#types").append(...Object.keys(DATA.types.ours).map(kind => el("div", {}, el("h4", { textContent: kind }), ...["net", "ours"].map(n => {
    const [a, b] = DATA.types[n][kind], bar = el("i"); bar.style.cssText = `width:${100 * a / b}%;--k:${TONE[n]}`;
    return el("div", { className: "row" }, el("span", { textContent: NAME[n] }), el("div", {}, bar), el("span", { textContent: `${a} of ${b}` }));
  }))));

  // What makes it work: finished motions out of 48, in bars and over the size of the program and its look-ahead
  const PALE = "#b3c4fa", WHY = DATA.why;
  for (const [key, tone] of [["others", n => n === "Ours" ? TONE.ours : TONE.net], ["rules", n => n === "All rules" ? TONE.ours : PALE]])
    $(`[data-bars=${key}]`).append(...WHY[key].map(([name, v]) => { const bar = el("i"); bar.style.cssText = `width:${100 * v / WHY.of}%;--k:${tone(name)}`; return el("div", { className: "row" }, el("span", { textContent: name }), el("div", {}, bar), el("span", { textContent: v })); }));
  const finished = (key, max, ticks, unit, draw) => svg($(`[data-chart=${key}]`), 250, (add, w, h) => {
    const l = 30, b = 46, t = 10, x = v => l + (w - l - 10) * v / max, y = v => h - b - (h - b - t) * v / WHY.of;
    for (const v of [0, 12, 24, 36, 48]) { add("line", { x1: l, x2: w - 10, y1: y(v), y2: y(v), stroke: v ? "#12151718" : "#121517" }); add("text", { x: l - 8, y: y(v) + 5, "text-anchor": "end" }, v); }
    for (const v of ticks) add("text", { x: x(v), y: h - b + 20, "text-anchor": "middle" }, v);
    add("text", { x: x(max / 2), y: h - 4, "text-anchor": "middle" }, unit); draw(add, x, y);
  });
  const line = pts => ({ d: pts.map(([a, b], k) => `${k ? "L" : "M"}${a.toFixed(1)} ${b.toFixed(1)}`).join(""), fill: "none", stroke: TONE.ours, "stroke-width": 3, "stroke-linejoin": "round" });
  finished("size", 100, [0, 20, 40, 60, 80, 100], "Size of the program (KB)", (add, x, y) => {
    const at = Math.min(x(56), x(100) - 156); let best = 0; const steps = []; for (const [kb, v] of WHY.versions) if (v > best) { steps.push([x(kb), y(best)], [x(kb), y(v)]); best = v; } steps.push([x(WHY.versions.at(-1)[0]), y(best)]);
    for (const [kb, v, sensors] of WHY.versions) add("circle", { cx: x(kb), cy: y(v), r: 4, fill: sensors ? TONE.ours : PALE, stroke: "#fff", "stroke-width": 1 });
    add("path", line(steps));
    [["Reads the exact state", PALE], ["Reads only sensors", TONE.ours]].forEach(([words, fill], k) => { add("circle", { cx: at, cy: y(13 - 6 * k) - 5, r: 5, fill }); add("text", { x: at + 12, y: y(13 - 6 * k) }, words); });
  });
  finished("ahead", .8, [0, .2, .4, .6, .8], "Look-ahead of the planner (s)", (add, x, y) => {
    add("path", line(WHY.ahead.map(([s, v]) => [x(s), y(v)])));
    for (const [s, v] of WHY.ahead) add("circle", { cx: x(s), cy: y(v), r: s === .32 ? 6 : 4, fill: s === .32 ? "#121517" : TONE.ours, stroke: "#fff", "stroke-width": 1.5 });
    const used = WHY.ahead.find(p => p[0] === .32); add("text", { x: x(.32) - 6, y: y(used[1]) + 26, class: "strong" }, "Used: 0.32 s");
  });

  // Code viewer
  const listing = $(".listing"), pre = $("pre", listing), files = $(".files"), robots = $(".robots"), size = $(".size"), ROBOTS = { x2: "X2", t2: "T2" }; let now = "", robot = "x2";
  const words = { c: /\b(?:static|const|inline|void|double|float|int|char|struct|typedef|return|if|else|for|while|do|break|continue|sizeof|restrict)\b|#\w+/g, py: /\b(?:def|class|return|if|elif|else|for|while|in|import|from|as|not|and|or|None|True|False|self|lambda|break|continue)\b/g };
  const paint = (line, py) => {
    const out = [], cut = line.search(py ? /#|"""/ : /\/\//), code = cut < 0 ? line : line.slice(0, cut); let at = 0;
    for (const m of code.matchAll(words[py ? "py" : "c"])) { out.push(code.slice(at, m.index), el("span", { className: "k", textContent: m[0] })); at = m.index + m[0].length; }
    out.push(code.slice(at)); if (cut >= 0) out.push(el("span", { className: "c", textContent: line.slice(cut) })); return out;
  };
  const tab = (words, on, onclick) => { const b = el("button", { textContent: words, onclick }); b.setAttribute("aria-pressed", on); return b; };
  const show = (file, line, body = robot) => {
    if (file !== now || body !== robot) {
      const text = CODE[robot = body][now = file], all = text.trimEnd().split("\n"); pre.replaceChildren(...all.map((l, i) => { const d = el("div", {}, ...paint(l, file.endsWith("py"))); d.dataset.n = i + 1; return d; }));
      size.textContent = `${all.length.toLocaleString("en-US")} lines, ${(new Blob([text]).size / 1000).toFixed(1)} KB`; listing.scrollTo(0, 0);
      files.replaceChildren(...["plan.c", "estimator.c", "controller.py"].map(f => tab(f, f === file, () => show(f))));
      robots.replaceChildren(...Object.keys(ROBOTS).map(r => tab(ROBOTS[r], r === robot, () => show(now, null, r))));
    }
    $$(".at", pre).forEach(d => d.classList.remove("at"));
    if (line != null) { const d = pre.children[line]; d.classList.add("at"); listing.scrollTop = d.offsetTop - listing.offsetTop - listing.clientHeight / 3; }
  };
  show("plan.c");
  $("#copy").onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText(CODE[robot][now]); b.textContent = "Copied"; } catch { b.textContent = "Copying was refused"; } setTimeout(() => { b.textContent = "Copy file"; }, 1800); };

  // Map of all lines, with the chosen part in colour
  const map = $("#map canvas"), say = $("#map output"), parts = $$("[data-part]"), hint = "Point at a line to see its function. Click to read it."; let spots = [], part = parts[0].dataset.part;
  const label = Object.fromEntries(parts.map(b => [b.dataset.part, $("b", b).textContent]));
  const drawMap = hot => {
    const w = map.clientWidth, dpr = Math.min(3, devicePixelRatio || 1), g = map.getContext("2d"), rowH = 2, rows = w < 420 ? 330 : 270, gap = 12, head = 26, sets = ["plan.c", "estimator.c", "controller.py"];
    const cols = sets.map(f => Math.ceil(DATA.map[f].lines.length / rows)), total = cols[0] + cols[1] + cols[2], cw = (w - gap * (total - 1)) / total, H = head + rows * rowH; let x = 0;
    map.style.height = H + "px"; map.width = w * dpr; map.height = H * dpr; g.scale(dpr, dpr); spots = [];
    sets.forEach((f, k) => {
      const F = DATA.map[f], L = F.lines, size = cw < 90 && k ? 10.5 : 13; g.fillStyle = "#5a6066"; g.font = `${size}px "Geist Mono", monospace`; g.fillText(cols[k] * (cw + gap) < 100 ? [, "est.", ".py"][k] || f : f, x, 12);
      for (let c = 0; c < cols[k]; c++, x += cw + gap) {
        spots.push({ x, y: head, w: cw, f, from: c * rows, rows });
        for (let i = c * rows; i < Math.min(L.length, (c + 1) * rows); i++) {
          const [a, b, p] = L[i], u = cw / 100; if (b <= a) continue;
          g.fillStyle = hot && hot.f === f && hot.name && F.functions[i] === hot.name && hot.part === p ? "#121517" : p === "comment" ? "#e6e8ea" : p === part ? "#3f6bf0" : "#b9bfc5";
          g.fillRect(x + Math.min(a, 90) * u, head + (i - c * rows) * rowH, Math.max(1, Math.min(b, 100) - Math.min(a, 90)) * u, rowH - .45);
        }
      }
    });
  };
  const find = e => { const r = map.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; for (const s of spots) if (x >= s.x - 6 && x < s.x + s.w + 6 && y >= s.y && y < s.y + s.rows * 2) { const i = s.from + Math.floor((y - s.y) / 2), F = DATA.map[s.f]; if (i < F.lines.length) return { ...s, i, name: F.functions[i], part: F.lines[i][2] }; } };
  let last = ""; say.textContent = hint;
  parts.forEach(b => { b.onclick = () => { part = b.dataset.part; parts.forEach(o => o.setAttribute("aria-pressed", o === b)); drawMap(); }; });
  map.onpointermove = e => { const s = find(e), key = s ? s.f + s.name + s.part : ""; if (key !== last) { last = key; drawMap(s); } say.textContent = s ? `${s.f}, line ${s.i + 1}${s.name ? `, in ${s.name}()` : ""}: ${s.part === "comment" ? "comment" : label[s.part]}` : hint; };
  map.onpointerleave = () => { last = ""; drawMap(); say.textContent = hint; };
  map.onclick = e => { const s = find(e); if (s) { show(s.f, s.i, "x2"); $("#viewer").scrollIntoView({ behavior: still ? "auto" : "smooth" }); } };

  const lay = () => { print(); drawMap(); };
  let width = 0; new ResizeObserver(() => { if (innerWidth !== width) { width = innerWidth; lay(); } }).observe(document.body);
  lay(); document.fonts.ready.then(lay);
}
