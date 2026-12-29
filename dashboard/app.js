(() => {
  const D = window.DASH;
  if (!D) {
    document.body.innerHTML =
      "<p style='padding:24px'>data.js not found. Run <code>python export_dashboard.py</code> first.</p>";
    return;
  }

  const A = D.assumptions;
  const G = D.greedy;
  const NS = "http://www.w3.org/2000/svg";

  const $ = id => document.getElementById(id);
  const eur = v => "EUR " + Math.round(v).toLocaleString("en-GB");
  const signed = v => (v >= 0 ? "+" : "−") + Math.abs(Math.round(v)).toLocaleString("en-GB");
  const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
  const fmtK = v => (Math.abs(v) >= 1000 ? (v / 1000).toLocaleString("en-GB") + "k" : String(v));

  const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s).replace(/[&<>"']/g, c => ESCAPES[c]);

  const feasible = D.plans.filter(
    p => p.p_over_budget <= A.max_violation && p.p_over_capacity <= A.max_violation
  );

  const argmax = (arr, f) => arr.reduce((best, p) => (f(p) > f(best) ? p : best));

  const knee = (() => {
    const keys = ["exp_profit_eur", "cvar10_profit_eur", "exp_capital_k_eur_days"];
    const lo = keys.map(k => Math.min(...feasible.map(p => p[k])));
    const hi = keys.map(k => Math.max(...feasible.map(p => p[k])));
    let best = feasible[0];
    let bestDist = Infinity;
    for (const p of feasible) {
      const s = keys.map((k, i) => (p[k] - lo[i]) / Math.max(hi[i] - lo[i], 1e-9));
      s[2] = 1 - s[2]; // less capital is better
      const d = Math.hypot(...s.map(v => 1 - v));
      if (d < bestDist) {
        bestDist = d;
        best = p;
      }
    }
    return best;
  })();

  const PRESETS = {
    profit: argmax(feasible, p => p.exp_profit_eur),
    safe: argmax(feasible, p => p.cvar10_profit_eur),
    knee,
  };

  let current = PRESETS.profit;
  let sortKey = 8; // default sort: expected profit, highest first
  let sortAsc = false;

  $("facts").textContent =
    `${D.lot.length} cars in this week's lot · budget ${eur(A.budget)} · ` +
    `lot space ${A.lot_capacity} cars · ${D.plans.length} Pareto-optimal plans`;

  const presetButtons = () => document.querySelectorAll(".presets button");

  const setMode = floor => {
    $("mode-preset").classList.toggle("on", !floor);
    $("mode-floor").classList.toggle("on", floor);
    $("preset-box").hidden = floor;
    $("floor-box").hidden = !floor;
    if (floor) return applyFloor();
    const on = document.querySelector(".presets .on") || document.querySelector(".presets button");
    on.classList.add("on");
    select(PRESETS[on.dataset.preset]);
  };
  $("mode-preset").onclick = () => setMode(false);
  $("mode-floor").onclick = () => setMode(true);

  presetButtons().forEach(b => {
    b.onclick = () => {
      presetButtons().forEach(x => x.classList.toggle("on", x === b));
      select(PRESETS[b.dataset.preset]);
    };
  });

  const cvars = feasible.map(p => p.cvar10_profit_eur);
  const slider = $("floor");
  slider.min = Math.floor(Math.min(...cvars) / 100) * 100;
  slider.max = Math.floor(Math.max(...cvars) / 100) * 100;
  slider.step = 100;
  slider.value = Math.round(cvars.slice().sort((a, b) => a - b)[Math.floor(cvars.length / 2)] / 100) * 100;

  const applyFloor = () => {
    const floor = +slider.value;
    const cand = feasible.filter(p => p.cvar10_profit_eur >= floor);
    $("floor-val").textContent = eur(floor);
    $("floor-note").textContent = `${cand.length} plans meet this floor; showing the most profitable.`;
    if (cand.length) select(argmax(cand, p => p.exp_profit_eur));
  };
  slider.oninput = applyFloor;

  const kpi = (label, value, delta, cls) =>
    `<div class="kpi">` +
    `<div class="lab">${label}</div>` +
    `<div class="val">${value}</div>` +
    `<div class="d ${cls}">${delta}</div>` +
    `</div>`;

  function renderKpis(p) {
    const dProfit = p.exp_profit_eur - G.exp_profit_eur;
    const dCvar = p.cvar10_profit_eur - G.cvar10_profit_eur;

    $("kpis").innerHTML =
      kpi("Expected profit / week", eur(p.exp_profit_eur),
          `${signed(dProfit)} vs greedy`, dProfit >= 0 ? "good" : "bad") +
      kpi("Worst-10% weeks (CVaR)", eur(p.cvar10_profit_eur),
          `${signed(dCvar)} vs greedy`, dCvar >= 0 ? "good" : "bad") +
      kpi("Bids placed / cars won", `${p.bids_placed} / ${p.exp_cars_won.toFixed(1)}`,
          `greedy ${G.bids_placed} / ${G.exp_cars_won.toFixed(1)}`, "neutral") +
      kpi("Weeks over budget", pct(p.p_over_budget),
          `greedy ${pct(G.p_over_budget)} · limit ${pct(A.max_violation, 0)}`,
          p.p_over_budget <= A.max_violation ? "good" : "bad");

    const capital = v => Math.round(v).toLocaleString("en-GB");
    $("plan-note").textContent =
      `Plan #${p.id} of ${D.plans.length}. ` +
      `Capital tied up: ${capital(p.exp_capital_k_eur_days)}k EUR·days ` +
      `(greedy ${capital(G.exp_capital_k_eur_days)}k). ` +
      `Loss-making weeks: ${pct(p.loss_share, 0)}.`;
  }

  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };

  const ticks = (lo, hi, n) => {
    const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
    const m = [1, 2, 5, 10].find(s => (hi - lo) / (s * step) <= n) * step;
    const out = [];
    for (let v = Math.ceil(lo / m) * m; v <= hi; v += m) out.push(v);
    return out;
  };

  const tip = $("tip");
  const showTip = (e, html) => {
    tip.innerHTML = html;
    tip.hidden = false;
    tip.style.left = e.clientX + 14 + "px";
    tip.style.top = e.clientY + 14 + "px";
  };
  const hideTip = () => (tip.hidden = true);

  function drawFront() {
    const svg = $("front");
    const W = svg.clientWidth;
    const H = svg.clientHeight;
    svg.innerHTML = "";

    const m = { l: 56, r: 14, t: 10, b: 40 };
    const pts = [...D.plans, G];
    const xs = pts.map(p => p.exp_profit_eur);
    const ys = pts.map(p => p.cvar10_profit_eur);
    const x0 = Math.min(0, ...xs);
    const x1 = Math.max(...xs) * 1.04;
    const y0 = Math.min(...ys) * 1.1;
    const y1 = Math.max(...ys) * 1.1;
    const X = v => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
    const Y = v => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);

    const g = el("g", { class: "axis" }, svg);
    ticks(x0, x1, W < 520 ? 4 : 7).forEach(v => {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: "grid-l" }, g);
      el("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, g).textContent = fmtK(v);
    });
    ticks(y0, y1, 6).forEach(v => {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid-l" }, g);
      el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, g).textContent = fmtK(v);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "#9aa1ae" }, g);

    const midY = (m.t + H - m.b) / 2;
    el("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, g)
      .textContent = "Expected profit (EUR / week)";
    el("text", { x: 14, y: midY, "text-anchor": "middle", transform: `rotate(-90 14 ${midY})` }, g)
      .textContent = "Worst-10% weeks (EUR)";

    const info = p =>
      `<b>${p.id < 0 ? "Greedy rule" : "Plan #" + p.id}</b>` +
      `<br>profit ${eur(p.exp_profit_eur)}` +
      `<br>worst-10% ${eur(p.cvar10_profit_eur)}` +
      `<br>bids ${p.bids_placed} · over budget ${pct(p.p_over_budget)}`;

    D.plans.forEach(p => {
      const isSel = p === current;
      const c = el("circle", {
        cx: X(p.exp_profit_eur),
        cy: Y(p.cvar10_profit_eur),
        r: isSel ? 8 : 4.5,
        fill: isSel ? "#2a6f97" : "#a9c3d6",
        class: "pt",
        stroke: isSel ? "#fff" : "none",
        "stroke-width": 2,
      }, svg);
      c.addEventListener("mousemove", e => showTip(e, info(p)));
      c.addEventListener("mouseleave", hideTip);
      c.addEventListener("click", () => {
        presetButtons().forEach(x => x.classList.remove("on"));
        select(p);
      });
    });

    const sel = svg.querySelector('circle[r="8"]');
    if (sel) svg.appendChild(sel);

    const gx = X(G.exp_profit_eur);
    const gy = Y(G.cvar10_profit_eur);
    const gm = el("path", {
      d: `M${gx - 7} ${gy - 7}L${gx + 7} ${gy + 7}M${gx + 7} ${gy - 7}L${gx - 7} ${gy + 7}`,
      stroke: "#c8553d",
      "stroke-width": 3.5,
      class: "pt",
    }, svg);
    gm.addEventListener("mousemove", e => showTip(e, info(G)));
    gm.addEventListener("mouseleave", hideTip);
  }

  function drawHist() {
    const svg = $("hist");
    const W = svg.clientWidth;
    const H = svg.clientHeight;
    svg.innerHTML = "";

    const m = { l: 44, r: 10, t: 6, b: 36 };
    const E = D.edges;
    const n = E.length - 1;
    const top = Math.max(...current.hist, ...G.hist) * 1.08;
    const X = v => m.l + ((v - E[0]) / (E[n] - E[0])) * (W - m.l - m.r);
    const Y = v => H - m.b - (v / top) * (H - m.t - m.b);

    const g = el("g", { class: "axis" }, svg);
    ticks(0, top, 4).forEach(v => {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid-l" }, g);
      el("text", { x: m.l - 6, y: Y(v) + 4, "text-anchor": "end" }, g).textContent = v;
    });
    ticks(E[0], E[n], W < 520 ? 4 : 7).forEach(v => {
      el("text", { x: X(v), y: H - m.b + 16, "text-anchor": "middle" }, g).textContent = fmtK(v);
    });
    el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, g)
      .textContent = "Profit in one simulated week (EUR) · bars = weeks out of 1,000";

    [[G, "#9aa1ae"], [current, "#2a6f97"]].forEach(([p, colour]) => {
      p.hist.forEach((count, i) => {
        if (!count) return;
        el("rect", {
          x: X(E[i]) + 0.5,
          y: Y(count),
          width: Math.max(X(E[i + 1]) - X(E[i]) - 1, 1),
          height: Y(0) - Y(count),
          fill: colour,
          "fill-opacity": 0.55,
        }, svg);
      });
    });

    el("line", { x1: X(0), x2: X(0), y1: m.t, y2: H - m.b, stroke: "#c8553d", "stroke-dasharray": "4 3" }, svg);

    $("hist-title").textContent =
      `Loss-making weeks: your plan ${pct(current.loss_share, 0)}, ` +
      `greedy ${pct(G.loss_share, 0)} (red line = break-even)`;
  }

  const COLS = [
    ["Car", 0],
    ["Age (y)", 1, 1],
    ["km", 2, 1],
    ["Damage", 3],
    ["Market value", 4, 1],
    ["Bid % of value", 5, 1],
    ["Max bid", 6, 1],
    ["Win chance", 7, 1],
    ["Expected profit", 8, 1],
    ["Median days to sell", 9, 1],
  ];

  const rows = p =>
    p.sheet.map(([i, lvl, bid, win, prof, days]) => {
      const c = D.lot[i];
      const car = `${c[0].replace(/_/g, " ")} ${c[1].replace(/_/g, " ")}`;
      return [car, c[2], c[3], c[4], c[5], lvl, bid, win, prof, days];
    });

  const cell = (k, v) => {
    if (k === 4 || k === 6 || k === 8) return eur(v);       
    if (k === 5 || k === 7) return pct(v, 0);               
    if (k === 2) return v.toLocaleString("en-GB");          
    if (k === 1 || k === 9) return Math.round(v);          
    return esc(v);                                          
  };

  function renderSheet() {
    const r = rows(current).sort((a, b) => {
      const va = a[sortKey];
      const vb = b[sortKey];
      return (va > vb ? 1 : va < vb ? -1 : 0) * (sortAsc ? 1 : -1);
    });
    const th = $("sheet").tHead;
    const tb = $("sheet").tBodies[0];

    th.innerHTML =
      "<tr>" +
      COLS.map((c, i) => {
        const sort = sortKey === i ? ` aria-sort="${sortAsc ? "ascending" : "descending"}"` : "";
        return `<th data-i="${i}" class="${c[2] ? "num" : ""}"${sort}>${c[0]}</th>`;
      }).join("") +
      "</tr>";

    tb.innerHTML = r
      .map(row =>
        "<tr>" +
        row.map((v, k) => {
          const cls = (COLS[k][2] ? "num" : "") + (k === 8 && v < 0 ? " neg" : "");
          return `<td class="${cls}">${cell(k, v)}</td>`;
        }).join("") +
        "</tr>")
      .join("");

    th.querySelectorAll("th").forEach(t => {
      t.onclick = () => {
        const k = +t.dataset.i;
        sortAsc = sortKey === k ? !sortAsc : false;
        sortKey = k;
        renderSheet();
      };
    });

    $("sheet-note").textContent =
      `${r.length} bids. Expected profit per car already includes the chance of losing the auction, ` +
      `the winner's curse, repairs, the buyer's fee and holding costs. Click a column to sort.`;
  }

  $("csv").onclick = () => {
    const head = COLS.map(c => c[0]).join(",");
    const quote = v => (typeof v === "string" ? `"${v.replace(/"/g, '""')}"` : v);
    const body = rows(current).map(r => r.map(quote).join(",")).join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([head + "\n" + body], { type: "text/csv" }));
    a.download = `bid_sheet_plan_${current.id}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  $("assump").innerHTML = Object.entries(A)
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num">${esc(v)}</td></tr>`)
    .join("");

  function select(p) {
    current = p;
    hideTip();
    renderKpis(p);
    drawFront();
    drawHist();
    renderSheet();
  }

  new ResizeObserver(() => {
    drawFront();
    drawHist();
  }).observe($("front-fig"));

  select(current);
})();
