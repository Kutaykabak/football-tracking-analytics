(function () {
  "use strict";
  const D = window.SITE_DATA;
  const LANG = document.documentElement.lang === "tr" ? "tr" : "en";
  const L = {
    en: {
      controlShare: (p) => `Türkiye would reach the ball first in <strong>${p}%</strong> of the area the camera shows.`,
      moved: (m, miss, flip) => `Players moved by <strong>${m} m</strong> (median)` +
        (miss ? `, ${miss} lost from the frame` : "") + (flip ? `, ${flip} given the wrong team` : "") + ".",
      clean: "Clean 360 frame as StatsBomb published it.",
      passerAxis: "Passer effect on completion (logit), 90% interval",
      pressAxis: "Press effect (logit): higher wins the ball back faster",
      escapeAxis: "Keeping the ball (−escape effect, logit): higher is harder to win back from",
      passes: (n) => `${n} passes`, losses: (n) => `${n} losses`,
      pcAxis: "Log loss on Metrica passes (lower is better)",
      pc: { const: "No pitch control", pc_vel: "With velocities", pc_novel: "Without velocities",
            pc_window: "Without velocities, 360 window" },
      budgetAxis: "Median position error of matched players (m), 95% interval, 49 test clips",
      scen: { A: "A: perfect calibration", B: "B: full pipeline", C: "C: true boxes, our calibration" },
      gap: "Türkiye",
      play: "Play", pause: "Pause",
      metricaEvent: (e) => ({ PASS: "pass", "BALL LOST": "ball lost", RECOVERY: "ball won", SHOT: "shot, goal",
        "SET PIECE": "set piece", "CHALLENGE": "challenge" }[e.type] || e.type.toLowerCase()) +
        (e.att ? " (red, attacking team)" : " (blue)"),
    },
    tr: {
      controlShare: (p) => `Kameranın gösterdiği alanda topa önce Türkiye'nin ulaşacağı kısım: <strong>%${p}</strong>.`,
      moved: (m, miss, flip) => `Oyuncular ortalama (medyan) <strong>${m} m</strong> kaydı` +
        (miss ? `, ${miss} oyuncu çerçeveden düştü` : "") + (flip ? `, ${flip} oyuncu yanlış takıma yazıldı` : "") + ".",
      clean: "StatsBomb'un yayımladığı temiz 360 çerçevesi.",
      passerAxis: "Pasörün başarıya etkisi (logit), %90 aralık",
      pressAxis: "Pres etkisi (logit): yüksek olan topu daha çabuk geri kazanıyor",
      escapeAxis: "Topu tutma (−kaçış etkisi, logit): yüksek olandan top zor geri alınıyor",
      passes: (n) => `${n} pas`, losses: (n) => `${n} top kaybı`,
      pcAxis: "Metrica paslarında log-kayıp (düşük olan iyi)",
      pc: { const: "Alan kontrolü yok", pc_vel: "Hızlarla", pc_novel: "Hızsız", pc_window: "Hızsız, 360 penceresi" },
      budgetAxis: "Eşleşen oyuncuların medyan konum hatası (m), %95 aralık, 49 test klibi",
      scen: { A: "A: kusursuz kalibrasyon", B: "B: tam hat", C: "C: gerçek kutular, bizim kalibrasyon" },
      gap: "Türkiye",
      play: "Oynat", pause: "Durdur",
      metricaEvent: (e) => ({ PASS: "pas", "BALL LOST": "top kaybı", RECOVERY: "top kazanıldı", SHOT: "şut, gol",
        "SET PIECE": "duran top", "CHALLENGE": "ikili mücadele" }[e.type] || e.type.toLowerCase()) +
        (e.att ? " (kırmızı, hücum eden takım)" : " (mavi)"),
    },
  }[LANG];
  const TEAM_TR = {
    "Ecuador": "Ekvador", "Spain": "İspanya", "Argentina": "Arjantin", "Mexico": "Meksika", "Morocco": "Fas",
    "Brazil": "Brezilya", "United States": "ABD", "Germany": "Almanya", "Saudi Arabia": "Suudi Arabistan",
    "Portugal": "Portekiz", "Uruguay": "Uruguay", "Tunisia": "Tunus", "Denmark": "Danimarka", "England": "İngiltere",
    "Australia": "Avustralya", "Iran": "İran", "Senegal": "Senegal", "Switzerland": "İsviçre", "Scotland": "İskoçya",
    "Japan": "Japonya", "Austria": "Avusturya", "North Macedonia": "Kuzey Makedonya", "Slovenia": "Slovenya",
    "Serbia": "Sırbistan", "Canada": "Kanada", "Italy": "İtalya", "Hungary": "Macaristan", "Netherlands": "Hollanda",
    "Croatia": "Hırvatistan", "Poland": "Polonya", "Cameroon": "Kamerun", "Czech Republic": "Çekya",
    "Georgia": "Gürcistan", "France": "Fransa", "Slovakia": "Slovakya", "Turkey": "Türkiye", "Albania": "Arnavutluk",
    "South Korea": "Güney Kore", "Romania": "Romanya", "Qatar": "Katar", "Belgium": "Belçika",
    "Costa Rica": "Kosta Rika", "Ghana": "Gana", "Russia": "Rusya", "Wales": "Galler", "Sweden": "İsveç",
    "Finland": "Finlandiya", "Ukraine": "Ukrayna",
  };
  const teamName = (t) => (t === "Turkey" ? "Türkiye" : LANG === "tr" ? TEAM_TR[t] || t : t);
  const fmt = (v, d = 2) => (LANG === "tr" ? v.toFixed(d).replace(".", ",") : v.toFixed(d));
  const SVGNS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // ---------- Alan kontrolü (Spearman 2018, hızsız; src/futbol/pitch_control.py ile aynı sabitler) ----------
  const PC = { reaction: 0.7, vmax: 5.0, sigma: 0.45, lam: 4.3, gk: 3.0, ball: 15.0, dt: 0.04, tmax: 10.0, tol: 0.01 };
  const LEN = 105, WID = 68, NX = 53, NY = 34;

  function pitchControl(players, ball) {
    const n = players.length, k = Math.PI / (Math.sqrt(3) * PC.sigma);
    const lam = players.map((p) => PC.lam * (p.gk ? PC.gk : 1));
    const out = new Float32Array(NX * NY);
    const P = new Float64Array(n);
    for (let j = 0; j < NY; j++) {
      for (let i = 0; i < NX; i++) {
        const tx = (i + 0.5) * LEN / NX, ty = (j + 0.5) * WID / NY;
        const tball = Math.hypot(tx - ball[0], ty - ball[1]) / PC.ball;
        const tau = players.map((p) => PC.reaction + Math.hypot(p.x - tx, p.y - ty) / PC.vmax);
        P.fill(0);
        let rem = 1;
        const steps = Math.round(PC.tmax / PC.dt);
        for (let s = 0; s <= steps && rem >= PC.tol; s++) {
          const T = tball + s * PC.dt;
          let sum = 0;
          for (let q = 0; q < n; q++) {
            const f = 1 / (1 + Math.exp(-k * (T - tau[q])));
            P[q] += Math.max(PC.dt * rem * f * lam[q], 0);
            sum += P[q];
          }
          rem = 1 - sum;
        }
        let a = 0, b = 0;
        for (let q = 0; q < n; q++) (players[q].att ? (a += P[q]) : (b += P[q]));
        out[j * NX + i] = a + b > 0 ? a / (a + b) : 0.5;
      }
    }
    return out;
  }

  function inPoly(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  // ---------- Gürültü (src/futbol/noise.py corrupt_frame ile aynı mantık, metre) ----------
  function makeRng(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function corrupt(frame, pool, rnd) {
    const yNear = frame.near === -1 ? 0 : WID, away = frame.near === -1 ? 1 : -1;
    const fr = pool.frames[Math.floor(rnd() * pool.frames.length)];
    const band = (d) => (d >= pool.bins[2] ? 2 : d >= pool.bins[1] ? 1 : 0);
    const out = [], moved = [];
    let miss = 0, flip = 0;
    for (const p of frame.players) {
      if (p.actor) { out.push({ ...p }); continue; }
      const b = band(Math.abs(p.y - yNear));
      if (rnd() < pool.p_miss[b]) { miss++; continue; }
      const same = fr.devs.filter((d) => d[2] === b), cand = same.length ? same : fr.devs;
      const dev = cand.length ? cand[Math.floor(rnd() * cand.length)] : [0, 0];
      const ex = fr.shared[0] + dev[0], ey = fr.shared[1] + dev[1] + pool.bias[b];
      const q = { ...p, x: Math.min(LEN, Math.max(0, p.x + ex)), y: Math.min(WID, Math.max(0, p.y + away * ey)) };
      if (!p.gk && rnd() < pool.p_flip) { q.att = !p.att; flip++; }
      moved.push(Math.hypot(q.x - p.x, q.y - p.y));
      out.push(q);
    }
    moved.sort((a, b) => a - b);
    const med = moved.length ? moved[Math.floor(moved.length / 2)] : 0;
    return { frame: { ...frame, players: out }, med, miss, flip };
  }

  // ---------- Saha çizimi ----------
  function drawPitchLines(svg) {
    const g = el("g", { fill: "none", stroke: "var(--pitch-line)", "stroke-width": 0.35 }, svg);
    el("rect", { x: 0, y: 0, width: LEN, height: WID }, g);
    el("line", { x1: LEN / 2, y1: 0, x2: LEN / 2, y2: WID }, g);
    el("circle", { cx: LEN / 2, cy: WID / 2, r: 9.15 }, g);
    for (const s of [0, 1]) {
      const x = s ? LEN : 0, d = s ? -1 : 1;
      el("rect", { x: s ? LEN - 16.5 : 0, y: WID / 2 - 20.16, width: 16.5, height: 40.32 }, g);
      el("rect", { x: s ? LEN - 5.5 : 0, y: WID / 2 - 9.16, width: 5.5, height: 18.32 }, g);
      el("circle", { cx: x + d * 11, cy: WID / 2, r: 0.35, fill: "var(--pitch-line)" }, g);
    }
  }

  function palette() {
    const parse = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    return { a: parse(css("--att")), b: parse(css("--def")), m: parse(css("--mid")) };
  }

  function colourWith(pal, p) {
    const t = Math.abs(p - 0.5) * 2, end = p >= 0.5 ? pal.a : pal.b;
    return pal.m.map((v, i) => Math.round(v + (end[i] - v) * Math.pow(t, 0.8)));
  }

  function drawPlayers(g, players, opts = {}) {
    for (const p of players) {
      const fill = p.att ? "var(--att)" : "var(--def)";
      const common = { fill, stroke: "var(--paper)", "stroke-width": 0.35 };
      if (p.att) el("circle", { cx: p.x, cy: p.y, r: 1.25, ...common }, g);
      else el("rect", { x: p.x - 1.1, y: p.y - 1.1, width: 2.2, height: 2.2, ...common }, g);
      if (p.gk) el("circle", { cx: p.x, cy: p.y, r: 2.0, fill: "none", stroke: fill, "stroke-width": 0.3 }, g);
      if (p.actor && !opts.noActor) el("circle", { cx: p.x, cy: p.y, r: 2.1, fill: "none", stroke: "var(--ink)", "stroke-width": 0.45 }, g);
    }
  }

  function arrowDefs(svg, id) {
    const defs = el("defs", {}, svg);
    const mk = el("marker", { id, viewBox: "0 0 6 6", refX: 5, refY: 3, markerWidth: 5, markerHeight: 5,
      orient: "auto" }, defs);
    el("path", { d: "M0,0 L6,3 L0,6 z", fill: "var(--ink)" }, mk);
  }

  function heroInit() {
    const box = document.getElementById("pitch");
    if (!box || !D) return;
    const canvas = box.querySelector("canvas"), svg = box.querySelector("svg");
    canvas.width = NX; canvas.height = NY;
    const ctx = canvas.getContext("2d");
    const H = D.hero, vis = H.visible;
    const readout = document.getElementById("readout");
    const again = document.getElementById("again");
    const buttons = [...document.querySelectorAll("#mode button")];
    let mode = "clean", seed = 1;

    function render() {
      let frame = H, info = null;
      if (mode !== "clean") {
        info = corrupt(H, D.noise[mode], makeRng(seed * 7919 + (mode === "A" ? 1 : 2)));
        frame = info.frame;
      }
      const pc = pitchControl(frame.players, frame.ball);
      const img = ctx.createImageData(NX, NY), pal = palette();
      let inside = 0, att = 0;
      for (let j = 0; j < NY; j++) {
        for (let i = 0; i < NX; i++) {
          const v = pc[j * NX + i], [r, g, b] = colourWith(pal, v), o = (j * NX + i) * 4;
          const x = (i + 0.5) * LEN / NX, y = (j + 0.5) * WID / NY, isIn = inPoly(x, y, vis);
          if (isIn) { inside++; if (v > 0.5) att++; }
          img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = isIn ? 235 : 0;  // kameranın görmediği yerde oyuncular bilinmiyor
        }
      }
      ctx.putImageData(img, 0, 0);
      svg.querySelectorAll(".dyn").forEach((n) => n.remove());
      const g = el("g", { class: "dyn" }, svg);
      el("polygon", { points: vis.map((p) => p.join(",")).join(" "), fill: "none", stroke: "var(--ink-2)",
        "stroke-width": 0.3, "stroke-dasharray": "1.2 0.8" }, g);
      const line = { stroke: "var(--ink)", "stroke-width": 0.45, fill: "none" };
      el("line", { x1: frame.ball[0], y1: frame.ball[1], x2: H.end[0], y2: H.end[1], ...line, "marker-end": "url(#arrow)" }, g);
      if (H.shot) {
        el("line", { x1: H.end[0], y1: H.end[1], x2: H.shot[0][0], y2: H.shot[0][1], ...line, "stroke-dasharray": "0.9 0.7" }, g);
        el("line", { x1: H.shot[0][0], y1: H.shot[0][1], x2: H.shot[1][0], y2: H.shot[1][1], ...line,
          "stroke-width": 0.6, "marker-end": "url(#arrow)" }, g);
      }
      drawPlayers(g, frame.players);
      const share = Math.round((100 * att) / Math.max(inside, 1));
      readout.innerHTML = L.controlShare(share) + " " +
        (info ? L.moved(fmt(info.med, 1), info.miss, info.flip) : L.clean);
    }

    svg.setAttribute("viewBox", `0 0 ${LEN} ${WID}`);
    arrowDefs(svg, "arrow");
    drawPitchLines(svg);
    buttons.forEach((b) => b.addEventListener("click", () => {
      mode = b.dataset.mode;
      buttons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      again.disabled = mode === "clean";
      render();
    }));
    again.addEventListener("click", () => { seed++; render(); });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
    render();
  }

  // ---------- Metrica atağı (önceden hesaplanmış alan kontrolü) ----------
  function metricaInit() {
    const box = document.getElementById("metrica");
    if (!box || !D || !D.metrica) return;
    const M = D.metrica, [nx, ny] = M.grid, cells = nx * ny;
    const dec = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const grids = { vel: dec(M.pc_vel), novel: dec(M.pc_novel) };
    const canvas = box.querySelector("canvas"), svg = box.querySelector("svg");
    canvas.width = nx; canvas.height = ny;
    const ctx = canvas.getContext("2d");
    svg.setAttribute("viewBox", `0 0 ${LEN} ${WID}`);
    drawPitchLines(svg);
    const play = document.getElementById("m-play"), range = document.getElementById("m-range");
    const label = document.getElementById("m-label"), seg = [...document.querySelectorAll("#m-mode button")];
    range.max = String(M.frames.length - 1);
    let i = 0, kind = "vel", timer = null;

    function draw() {
      const f = M.frames[i], img = ctx.createImageData(nx, ny), pal = palette(), g0 = grids[kind];
      for (let k = 0; k < cells; k++) {
        const [r, g, b] = colourWith(pal, g0[i * cells + k] / 255), o = k * 4;
        img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 235;
      }
      ctx.putImageData(img, 0, 0);
      svg.querySelectorAll(".dyn").forEach((n) => n.remove());
      const g = el("g", { class: "dyn" }, svg);
      drawPlayers(g, f.p.map(([x, y, att, gk]) => ({ x, y, att: !!att, gk: !!gk })));
      if (f.ball) el("circle", { cx: f.ball[0], cy: f.ball[1], r: 0.8, fill: "var(--paper)", stroke: "var(--ink)",
        "stroke-width": 0.35 }, g);
      const ev = M.events.filter((e) => e.t <= f.t + 1e-6).pop();
      label.innerHTML = `<strong>${fmt(f.t, 1)} s</strong> ` + (ev ? L.metricaEvent(ev) : "");
      range.value = String(i);
    }

    function stop() { clearInterval(timer); timer = null; play.textContent = L.play; }
    play.addEventListener("click", () => {
      if (timer) return stop();
      if (i >= M.frames.length - 1) i = 0;
      play.textContent = L.pause;
      timer = setInterval(() => {
        if (i >= M.frames.length - 1) return stop();
        i++; draw();
      }, 1000 / M.fps);
    });
    range.addEventListener("input", () => { stop(); i = +range.value; draw(); });
    seg.forEach((b) => b.addEventListener("click", () => {
      kind = b.dataset.kind;
      seg.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      draw();
    }));
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
    play.textContent = L.play;
    draw();
  }

  // ---------- Grafik yardımcıları ----------
  function tooltip(container) {
    const t = document.createElement("div");
    t.className = "tip";
    container.appendChild(t);
    return {
      show(html, x, y) { t.innerHTML = html; t.style.left = x + "px"; t.style.top = y + "px"; t.classList.add("on"); },
      hide() { t.classList.remove("on"); },
    };
  }

  function intervalChart(container, rows, opts) {
    // rows: {label, mean, lo, hi, hot, tip, gapBefore}
    container.innerHTML = "";
    const W = Math.max(300, container.clientWidth || 860), left = Math.min(opts.left || 220, W * 0.36), right = 14,
      rowH = 22, top = 8;
    const gaps = rows.filter((r) => r.gapBefore).length;
    const H = top + rows.length * rowH + gaps * 14 + 26;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.aria }, container);
    const lo = Math.min(0, ...rows.map((r) => r.lo)), hi = Math.max(0, ...rows.map((r) => r.hi));
    const pad = (hi - lo) * 0.04, x0 = lo - pad, x1 = hi + pad;
    const X = (v) => left + ((v - x0) / (x1 - x0)) * (W - left - right);
    const plotBottom = H - 22;
    const ticks = niceTicks(x0, x1, 6);
    for (const t of ticks) {
      el("line", { x1: X(t), x2: X(t), y1: top, y2: plotBottom, class: t === 0 ? "zero" : "grid" }, svg);
      el("text", { x: X(t), y: plotBottom + 16, "text-anchor": "middle" }, svg).textContent = fmt(t, 1);
    }
    axisCaption(container, opts.axis);
    const tip = tooltip(container);
    let y = top;
    rows.forEach((r) => {
      if (r.gapBefore) y += 14;
      const cy = y + rowH / 2, col = r.hot ? "var(--att)" : "var(--ink)";
      const lab = el("text", { x: left - 10, y: cy + 4.5, "text-anchor": "end", class: "lab" }, svg);
      lab.textContent = r.label;
      if (r.hot) lab.setAttribute("font-weight", "600");
      el("line", { x1: X(r.lo), x2: X(r.hi), y1: cy, y2: cy, stroke: col, "stroke-width": 2, "stroke-linecap": "round",
        opacity: r.hot ? 1 : 0.55 }, svg);
      el("circle", { cx: X(r.mean), cy, r: 4.5, fill: col, stroke: "var(--paper)", "stroke-width": 2 }, svg);
      const hit = el("rect", { x: 0, y, width: W, height: rowH, fill: "transparent" }, svg);
      hit.addEventListener("mouseenter", () => {
        const b = container.getBoundingClientRect(), s = svg.getBoundingClientRect();
        tip.show(r.tip, ((X(r.mean)) / W) * s.width + (s.left - b.left), (cy / H) * s.height + (s.top - b.top));
      });
      hit.addEventListener("mouseleave", tip.hide);
      y += rowH;
    });
  }

  function axisCaption(container, text) {
    const p = document.createElement("p");
    p.className = "axis-cap";
    p.textContent = text;
    container.appendChild(p);
  }

  function niceTicks(a, b, n) {
    const step0 = (b - a) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
    const out = [];
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) out.push(Math.round(t * 1e6) / 1e6);
    return out;
  }

  function barChart(container, rows, opts) {
    // rows: {label, value, lo, hi, tick, hot}
    container.innerHTML = "";
    const W = Math.max(300, container.clientWidth || 860), left = Math.min(opts.left || 250, W * 0.42), right = 48,
      rowH = 34, top = 6;
    const H = top + rows.length * rowH + 26;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.aria }, container);
    const max = Math.max(...rows.map((r) => Math.max(r.hi ?? r.value, r.tick ?? 0))) * 1.05;
    const X = (v) => left + (v / max) * (W - left - right);
    const plotBottom = H - 22;
    for (const t of niceTicks(0, max, 5)) {
      el("line", { x1: X(t), x2: X(t), y1: top, y2: plotBottom, class: t === 0 ? "zero" : "grid" }, svg);
      el("text", { x: X(t), y: plotBottom + 16, "text-anchor": "middle" }, svg).textContent = fmt(t, opts.tickDec ?? 1);
    }
    axisCaption(container, opts.axis);
    rows.forEach((r, i) => {
      const y = top + i * rowH, cy = y + rowH / 2;
      el("text", { x: left - 10, y: cy + 4.5, "text-anchor": "end", class: "lab" }, svg).textContent = r.label;
      const fill = r.hot ? "var(--ink-2)" : "var(--ink-3)";
      el("path", { d: roundedBar(X(0), y + 8, X(r.value) - X(0), rowH - 16, 3), fill }, svg);
      if (r.lo != null) el("line", { x1: X(r.lo), x2: X(r.hi), y1: cy, y2: cy, stroke: "var(--ink)", "stroke-width": 2, "stroke-linecap": "round" }, svg);
      if (r.tick != null) el("line", { x1: X(r.tick), x2: X(r.tick), y1: y + 6, y2: y + rowH - 6, stroke: "var(--ink)", "stroke-width": 2 }, svg);
      el("text", { x: X(Math.max(r.value, r.hi ?? 0, r.tick ?? 0)) + 8, y: cy + 4.5, class: "lab" }, svg).textContent =
        fmt(r.value, opts.dec ?? 2);
    });
  }

  function roundedBar(x, y, w, h, r) {
    r = Math.min(r, w / 2);
    return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
  }

  // ---------- Bölümler ----------
  function part1() {
    const c = document.getElementById("chart-passers");
    if (!c) return;
    const all = D.part1.passers;
    const top = all.slice(0, 15);
    const tr = all.filter((p) => p.team === "Turkey" && !top.includes(p));
    const row = (p, gap) => ({ label: p.player, mean: p.mean, lo: p.lo, hi: p.hi,
      hot: p.team === "Turkey", gapBefore: gap,
      tip: `${p.full}<br>${teamName(p.team)}, ${L.passes(p.n)}<br>${fmt(p.mean)} [${fmt(p.lo)}; ${fmt(p.hi)}]` });
    intervalChart(c, [...top.map((p) => row(p, false)), ...tr.map((p, i) => row(p, i === 0))],
      { axis: L.passerAxis, aria: L.passerAxis, left: 170 });
  }

  function part2() {
    const c = document.getElementById("chart-press");
    if (!c) return;
    const btns = [...document.querySelectorAll("#press-mode button")];
    const draw = (kind) => {
      const rows = D.part2.map((t) => {
        const [m, lo, hi] = kind === "press" ? t.press : t.escape.map((v) => -v);
        return { label: teamName(t.team), mean: m, lo: Math.min(lo, hi), hi: Math.max(lo, hi), hot: t.team === "Turkey",
          tip: `${teamName(t.team)}, ${L.losses(t.n)}<br>${fmt(m)} [${fmt(Math.min(lo, hi))}; ${fmt(Math.max(lo, hi))}]` };
      }).sort((a, b) => b.mean - a.mean);
      intervalChart(c, rows, { axis: kind === "press" ? L.pressAxis : L.escapeAxis, aria: L.pressAxis, left: 150 });
    };
    if (!c.dataset.bound) {
      c.dataset.bound = "1";
      btns.forEach((b) => b.addEventListener("click", () => {
        btns.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        draw(b.dataset.kind);
      }));
    }
    draw(btns.find((b) => b.getAttribute("aria-pressed") === "true").dataset.kind);
  }

  function part3() {
    const c = document.getElementById("chart-pc");
    if (!c) return;
    const P = D.part3;
    barChart(c, ["const", "pc_vel", "pc_novel", "pc_window"].map((k) => ({ label: L.pc[k], value: P[k].log_loss,
      hot: k !== "const" })), { axis: L.pcAxis, aria: L.pcAxis, dec: 3, tickDec: 1 });
  }

  function part4() {
    const c = document.getElementById("chart-budget");
    if (!c) return;
    const S = D.part4.summary;
    barChart(c, ["A", "C", "B"].map((s) => ({ label: L.scen[s], value: S[`${s}|median_error_m`][0],
      lo: S[`${s}|median_error_m`][1], hi: S[`${s}|median_error_m`][2], hot: true })), { axis: L.budgetAxis, aria: L.budgetAxis, dec: 2, tickDec: 1 });
  }

  heroInit();
  metricaInit();
  const charts = () => { part1(); part2(); part3(); part4(); };
  charts();
  let lastW = window.innerWidth, timer;
  window.addEventListener("resize", () => {
    if (window.innerWidth === lastW) return;
    lastW = window.innerWidth;
    clearTimeout(timer);
    timer = setTimeout(charts, 150);
  });
})();
