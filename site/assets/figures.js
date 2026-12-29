// The moving figures. Each one fills the <figure data-fig="name"> that asks for it.

import { loop, player, range, show, softmax, still, top } from "./site.js";
import { BELIEVED, POLICIES, fetchPlan, simulate } from "./schedule.js";

const ARROW =
  '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 10 5 0 10z"/></marker></defs>';
const svg = (w, h, label, body) =>
  `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${ARROW}${body}</svg>`;
const box = (x, y, w, h, cls, text, tcls = "") =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" class="${cls}"/>` +
  (text === undefined ? "" : `<text x="${x + w / 2}" y="${y + h / 2 + 5}" class="t ${cls === "y" ? "on" : ""} ${tcls}">${text}</text>`);
const line = (x1, y1, x2, y2, cls = "", end = true) =>
  `<path d="M${x1} ${y1}L${x2} ${y2}" class="l ${cls}"${end ? ' marker-end="url(#ar)"' : ""}/>`;
// Experts whose colour is too light for white letters.
const INK = new Set([1, 2, 3, 4]);
const percent = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;

// The same "random" numbers on every visit.
function random(seed) {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
}

const FIGURES = {
  // Start page: tokens flow through a router to two of eight experts.
  hero(figure) {
    const words = ["The", "cat", "sat", "on", "a", "warm", "mat"];
    const picks = [[1, 4], [3, 6], [3, 0], [1, 7], [1, 4], [2, 5], [6, 2]];
    const x = (e) => 38 + e * 57.7;
    const stage = figure.querySelector(".stage");
    const between = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)));
    const mix = (a, b, t) => a + (b - a) * (t * t * (3 - 2 * t));
    const frame = (time) => {
      const turn = Math.floor(time / 3.4) % words.length;
      const t = (time % 3.4) / 3.4;
      const chosen = picks[turn];
      const busy = t > 0.42 && t < 0.72;
      const ink = "var(--hero-ink)";
      let s = "";
      words.forEach((w, i) => {
        s += `<text x="${30 + i * 70}" y="26" class="t" style="fill:${ink};font-size:19px;font-weight:${i === turn ? 800 : 400};opacity:${i === turn ? 1 : 0.65}">${w}</text>`;
      });
      for (const e of range(8)) {
        const on = chosen.includes(e);
        s += `<path d="M240 152L${x(e)} 226M${x(e)} 296L240 366" fill="none" stroke="${ink}" stroke-width="${on && t > 0.25 ? 3 : 1}" opacity="${on && t > 0.25 ? 1 : 0.35}"/>`;
      }
      s += `<rect x="150" y="92" width="180" height="60" rx="8" fill="${ink}"/><text x="240" y="129" class="t" style="fill:var(--hero);font-size:21px;font-weight:700">Router</text>`;
      for (const e of range(8)) {
        const on = chosen.includes(e) && busy;
        s += `<rect x="${x(e) - 25}" y="226" width="50" height="70" rx="6" fill="${on ? "#fff" : "var(--hero-box)"}" stroke="${ink}" stroke-width="2"/><text x="${x(e)}" y="268" class="t" style="fill:${on ? "#1b1a17" : ink};font-size:20px;font-weight:700">${e + 1}</text>`;
      }
      s += `<circle cx="240" cy="386" r="20" fill="${ink}"/><text x="240" y="394" class="t" style="fill:var(--hero);font-size:26px;font-weight:700">+</text>`;
      const dot = (cx, cy) => `<circle cx="${cx}" cy="${cy}" r="10" fill="#fff" stroke="#1b1a17" stroke-width="3"/>`;
      if (t < 0.25) s += dot(mix(30 + turn * 70, 240, between(t, 0.02, 0.22)), mix(40, 92, between(t, 0.02, 0.22)));
      else if (t < 0.72)
        for (const e of chosen) {
          const u = between(t, 0.25, 0.42);
          if (!busy) s += dot(mix(240, x(e), u), mix(152, 226, u));
        }
      else if (t < 0.88)
        for (const e of chosen) {
          const u = between(t, 0.72, 0.88);
          s += dot(mix(x(e), 240, u), mix(296, 366, u));
        }
      else s += dot(240, mix(406, 432, between(t, 0.88, 1)));
      stage.innerHTML = svg(480, 446, "A word goes to a router, which sends it to two of eight experts. Their results are added.", s);
    };
    loop(figure, frame, { button: figure.querySelector("button"), at: 1.9 });
  },

  // A recurrent network needs one step per word, attention one for all.
  recurrent(figure) {
    const words = ["The", "robot", "lost", "the", "blue", "cup"];
    const x = (i) => 8 + i * 79;
    player(figure, {
      steps: 7,
      start: 3,
      ms: 1000,
      render(at) {
        let s = '<text x="8" y="20" class="bold">Recurrent network</text>';
        words.forEach((w, i) => {
          s += box(x(i), 34, 66, 40, i < at ? "y" : "b", w);
          if (i < 5) s += line(x(i) + 66, 54, x(i) + 78, 54, i < at - 1 ? "" : "q");
        });
        s += '<text x="8" y="128" class="bold">Attention</text>';
        for (const i of range(6))
          for (const j of range(i + 1))
            s += `<path d="M${x(j) + 33} 182L${x(i) + 33} 236" class="l ${at ? "" : "q"}" style="stroke-width:1.5"/>`;
        words.forEach((w, i) => {
          s += box(x(i), 142, 66, 40, "b", w) + box(x(i), 236, 66, 40, at ? "y" : "b", w);
        });
        return svg(480, 284, "A recurrent network passes one state from word to word. Attention links each word to all earlier words at once.", s);
      },
      say: (at) =>
        at === 0
          ? "Six words are waiting. Press Play."
          : at === 1
            ? "After one step, the recurrent network has read one word. Attention has already compared every word with the words before it."
            : at < 6
              ? `The recurrent network is at word ${at}. It can't start on a word before the previous one is finished.`
              : "The recurrent network needed six steps, and whatever it still knows about “The” had to survive all of them.",
    });
  },

  // One attention step with real, small numbers.
  attention(figure) {
    const words = ["robot", "dropped", "cup", "it"];
    const query = [0.6, 2.0];
    const keys = [[1.0, 0.3], [0.2, -0.5], [0.4, 1.6], [0.5, 0.5]];
    const values = [[0.9, 0.1], [0.3, 0.3], [0.1, 0.8], [0.2, 0.2]];
    const score = keys.map((k) => k[0] * query[0] + k[1] * query[1]);
    const share = softmax(score.map((s) => s / Math.SQRT2));
    const result = [0, 1].map((d) => share.reduce((sum, w, i) => sum + w * values[i][d], 0));
    const pair = (v) => `(${v.map((n) => n.toFixed(1)).join(", ")})`;
    player(figure, {
      steps: 4,
      start: 2,
      ms: 3200,
      render(at) {
        const head = ["Word", "Key", "Score", "Share", "Value"];
        const rows = words
          .map(
            (w, i) =>
              `<tr><td><b>${w}</b></td><td>${pair(keys[i])}</td><td>${at > 0 ? score[i].toFixed(2) : "&nbsp;"}</td>` +
              `<td>${at > 1 ? percent(share[i]) : "&nbsp;"}<div style="height:8px;margin-top:3px;background:var(--e0);transition:width .5s;width:${at > 1 ? share[i] * 100 : 0}%"></div></td>` +
              `<td>${at > 2 ? pair(values[i]) : "&nbsp;"}</td></tr>`,
          )
          .join("");
        return (
          `<p style="margin:0 0 8px">Query of “it”: <b>${pair(query)}</b></p>` +
          `<table><thead><tr>${head.map((h) => `<th style="width:20%">${h}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>` +
          `<p style="margin:12px 0 0">New vector for “it”: <b>${at > 2 ? `(${result.map((n) => n.toFixed(2)).join(", ")})` : "not known yet"}</b></p>`
        );
      },
      say: (at) =>
        [
          "“It” asks a question, its query. Each word up to and including “it” offers a key. Both are short lists of numbers that the model learned to make.",
          "Multiply the query with each key and add up. A high score means that the key answers the question.",
          `Softmax turns the scores into shares that add up to 100%. “Cup” gets ${percent(share[2])}, so the model has linked “it” to the cup.`,
          "Each word also has a value, which is what it passes on. The new vector for “it” is the mix of all values, by their shares.",
        ][at],
    });
  },

  // Prompt first, then one token at a time, with a cache of keys and values.
  generation(figure) {
    const words = ["Where", "is", "the", "cup", "?", "On", "the", "table"];
    player(figure, {
      steps: 5,
      start: 2,
      ms: 1700,
      render(at) {
        const known = at === 0 ? 5 : 4 + at;
        const cached = at === 0 ? 0 : 4 + at;
        let s = '<text x="6" y="20" class="bold">Text</text><text x="6" y="98" class="bold">Computed in this step</text><text x="6" y="176" class="bold">Kept in the cache</text>';
        words.forEach((w, i) => {
          const x = 6 + i * 59;
          const now = at === 1 ? i < 5 : at > 1 && i === 3 + at;
          s += box(x, 30, 54, 36, i < known || (at > 0 && i === known) ? (i >= 5 ? "y" : "b") : "g", i < known || (at > 0 && i === known) ? w : "", "s");
          s += box(x, 108, 54, 36, now ? "y" : "g");
          s += box(x, 186, 54, 36, i < cached ? "b" : "g", i < cached ? "K V" : "", "s");
        });
        return svg(480, 230, "The prompt is computed in one step. After that each step computes one new token and uses the cache for the rest.", s);
      },
      say: (at) =>
        [
          "The prompt has five tokens. Nothing has been computed yet.",
          "Prompt processing: all five tokens go through the model together, and the model predicts “On”. The keys and values are kept.",
          "Generation: only the new token “On” is computed. Its query looks at the stored keys of the prompt.",
          "The same again for the next token. Each step needs the model's weights once more, for a single token.",
          "And so on, until the model predicts the end of the text.",
        ][at],
    });
  },

  // Routing one token, with real numbers.
  routing(figure) {
    const logits = [0.4, 2.1, -0.9, 0.2, 1.5, -0.3];
    const shares = softmax(logits);
    const chosen = top(logits, 2);
    const sum = chosen.reduce((a, e) => a + shares[e], 0);
    player(figure, {
      steps: 5,
      start: 3,
      ms: 2800,
      render(at) {
        const rows = range(6).map((e) => {
          const on = chosen.includes(e);
          const width = at === 0 ? 0 : at === 1 ? ((logits[e] + 1) / 3.2) * 100 : shares[e] * 140;
          const value =
            at === 0 ? "&nbsp;" : at === 1 ? logits[e].toFixed(1) : at < 4 ? percent(shares[e]) : on ? percent(shares[e] / sum) : "&nbsp;";
          const faded = at > 2 && !on;
          const state = at > 2 ? (on ? "runs" : "skipped") : "";
          return `<div style="opacity:${faded ? 0.4 : 1};transition:opacity .4s"><span><b>Expert ${e + 1}</b> ${state}</span><i style="width:${at === 4 && on ? (shares[e] / sum) * 140 : width}%;background:${at > 2 && on ? "var(--e0)" : "var(--muted)"}"></i><span>${value}</span></div>`;
        });
        return `<div class="bars">${rows.join("")}</div>`;
      },
      say: (at) =>
        [
          "One token arrives at a layer with six experts.",
          "The router is one small matrix. It gives the token a score for each expert.",
          "Softmax turns the scores into shares that add up to 100%.",
          "Top-2: only the two experts with the highest shares run. The other four cost nothing for this token.",
          "The output is the sum of both results, each multiplied by its share. Some models first rescale the shares to add up to 100%, as here. Others, OLMoE among them, use them as they are.",
        ][at],
    });
  },

  // Stored and used weights of one layer.
  calculator(figure) {
    const stage = figure.querySelector(".stage");
    const [n, k, h] = ["experts", "active", "hidden"].map((id) => figure.querySelector(`#${id}`));
    const draw = () => {
      k.max = Math.min(16, n.value);
      const one = 3 * 2048 * h.value;
      const stored = one * n.value;
      const used = one * k.value;
      for (const i of [n, k, h]) figure.querySelector(`output[for=${i.id}]`).textContent = Number(i.value).toLocaleString("en");
      const m = (v) => `${(v / 1e6).toFixed(v < 1e8 ? 1 : 0)}M`;
      show(
        stage,
        `<div class="bars"><div><span>Stored</span><i class="dim" style="width:100%"></i><span>${m(stored)}</span></div>` +
          `<div><span>Used per token</span><i style="width:${(used / stored) * 100}%"></i><span>${m(used)}</span></div></div>` +
          `<p class="say" style="min-height:0">Each token uses <b>${percent(used / stored, 1)}</b> of the layer's weights. A dense layer with the same amount of work would have only ${m(used)} weights.</p>`,
      );
    };
    figure.oninput = draw;
    draw();
  },

  // Load balancing by nudging a bias per expert, as in DeepSeek-V3.
  balance(figure) {
    const [EXPERTS, TOKENS, K, STEPS] = [8, 256, 2, 25];
    const liking = [1.9, 0.2, -0.4, 1.1, -1.0, 0.1, -0.7, 0.5]; // how popular each expert is by itself
    const bias = Array(EXPERTS).fill(0);
    const mean = (TOKENS * K) / EXPERTS;
    const next = random(7);
    const noise = range(TOKENS).map(() => range(EXPERTS).map(() => 3 * (next() + next() - 1)));
    const history = range(STEPS).map(() => {
      const load = Array(EXPERTS).fill(0);
      for (const token of noise) for (const e of top(token.map((v, i) => v + liking[i] + bias[i]), K)) load[e]++;
      load.forEach((l, e) => (bias[e] -= l > mean ? 0.1 : l < mean ? -0.1 : 0));
      return load;
    });
    const most = Math.max(...history[0]) * 1.05;
    const worst = (at) => (Math.max(...history[at]) / mean).toFixed(1);
    player(figure, {
      steps: STEPS,
      ms: 350,
      render: (at) =>
        `<div class="bars">${history[at]
          .map(
            (l, e) =>
              `<div><span>Expert ${e + 1}</span><span class="track"><i style="width:${(l / most) * 100}%"></i><u style="left:${(mean / most) * 100}%"></u></span><span>${l}</span></div>`,
          )
          .join("")}</div>`,
      say: (at) =>
        at === 0
          ? `Without balancing, the busiest expert gets ${worst(0)} times the average (dashed line).`
          : `After ${at} ${at === 1 ? "update" : "updates"} the busiest expert gets ${worst(at)} times the average. Experts above the line get a small penalty in routing, and experts below it a small bonus.`,
    });
  },

  // The same tokens and scores under different routing rules.
  rules(figure) {
    const words = ["the", "cat", "sat", "on", "the", "red", "mat", "."];
    const scores = [
      [1.6, 0.5, 0.1, 0.6], [1.0, 1.9, 0.2, 0.3], [1.3, 0.4, 1.2, 0.1], [1.7, 0.2, 0.6, 0.9],
      [1.6, 0.5, 0.1, 0.6], [0.8, 1.5, 0.3, 0.7], [1.2, 1.1, 0.4, 0.2], [1.4, 0.1, 0.3, 1.3],
    ];
    const empty = () => words.map(() => [0, 0, 0, 0]);
    const pick = (k) => {
      const grid = empty();
      scores.forEach((row, t) => top(row, k).forEach((e) => (grid[t][e] = 1)));
      return grid;
    };
    const column = (e) => scores.map((row) => row[e]);
    // The best total score with two tokens for each expert, by trying all counts.
    const balanced = () => {
      let states = new Map([["0,0,0,0", { sum: 0, path: [] }]]);
      for (const row of scores) {
        const out = new Map();
        for (const [key, { sum, path }] of states)
          for (const e of range(4)) {
            const count = key.split(",").map(Number);
            if (++count[e] > 2) continue;
            const id = count.join();
            if (!out.has(id) || out.get(id).sum < sum + row[e]) out.set(id, { sum: sum + row[e], path: [...path, e] });
          }
        states = out;
      }
      const grid = empty();
      [...states.values()][0].path.forEach((e, t) => (grid[t][e] = 1));
      return grid;
    };
    const rules = {
      top1: ["Top-1", () => pick(1), "Each token goes to its best expert. Cheapest, but expert A gets most of the tokens, and C and D none."],
      top2: ["Top-2", () => pick(2), "Each token goes to its two best experts. This is the most common family: Mixtral uses 2 of 8, OLMoE 8 of 64."],
      expert: [
        "Expert choice",
        () => {
          const grid = empty();
          for (const e of range(4)) top(column(e), 4).forEach((t) => (grid[t][e] = 1));
          return grid;
        },
        "Each expert takes its four best tokens. The load is perfectly even, but some tokens get more experts than others. An expert must see all tokens before it can choose, which doesn't fit writing text one token at a time.",
      ],
      balanced: ["Balanced", balanced, "BASE layers solve a puzzle: the best total score with the same number of tokens for each expert."],
      hash: [
        "Hash",
        () => {
          const grid = empty();
          const at = { the: 2, cat: 0, sat: 3, on: 1, red: 0, mat: 1, ".": 3 };
          words.forEach((w, t) => (grid[t][at[w]] = 1));
          return grid;
        },
        "A fixed table maps each word to an expert. Nothing to learn and nothing to compute. Both times, “the” goes to the same expert.",
      ],
      soft: [
        "Soft",
        () => {
          const cols = range(4).map((e) => softmax(column(e)));
          return words.map((_, t) => cols.map((c) => c[t]));
        },
        "No choice at all: each expert gets a weighted mix of all tokens. The numbers are the shares in each mix. Easy to train, but it mixes in later tokens, so it is used for images more than for writing text.",
      ],
    };
    const stage = figure.querySelector(".stage");
    const ctl = document.createElement("div");
    ctl.className = "ctl";
    ctl.style.margin = "0 0 16px";
    ctl.innerHTML = Object.entries(rules).map(([id, r]) => `<button data-id="${id}">${r[0]}</button>`).join("");
    stage.before(ctl);
    const say = document.createElement("p");
    say.className = "say";
    say.setAttribute("aria-live", "polite");
    stage.after(say);
    const draw = (id) => {
      const [, make, text] = rules[id];
      const grid = make();
      const soft = id === "soft";
      const cells = grid
        .map(
          (row, t) =>
            `<span class="name">${words[t]}</span>` +
            row
              .map((v, e) =>
                soft
                  ? `<span class="cell" style="background:color-mix(in srgb, var(--sun) ${Math.min(100, Math.round(v * 330))}%, var(--bg));color:${v > 0.2 ? "#1b1a17" : "var(--ink)"}">${percent(v)}</span>`
                  : `<span class="cell${v ? " on" : ""}">${scores[t][e].toFixed(1)}</span>`,
              )
              .join(""),
        )
        .join("");
      const total = range(4)
        .map((e) => `<b>${soft ? "mix" : grid.reduce((a, row) => a + row[e], 0)}</b>`)
        .join("");
      show(
        stage,
        `<div class="grid" style="grid-template-columns:78px repeat(4,1fr)"><span class="name">Token</span>${[..."ABCD"].map((c) => `<b>${c}</b>`).join("")}${cells}<b class="name">Tokens</b>${total}</div>`,
      );
      say.textContent = text;
      for (const b of ctl.children) b.setAttribute("aria-pressed", b.dataset.id === id);
    };
    ctl.onclick = (event) => event.target.dataset.id && draw(event.target.dataset.id);
    draw("top2");
  },

  // 64 weights in the registers of both kinds of core.
  registers(figure) {
    const parts = [
      ["64 weights, 8 bits each", 512],
      ["Products, 16 bits each", 1024],
      ["Sums, 32 bits each", 2048],
    ];
    player(figure, {
      steps: 3,
      ms: 2600,
      render(at) {
        const bits = parts[at][1];
        const draw = (y, vlen, name) => {
          const width = (vlen / 1024) * 210;
          const need = Math.max(1, bits / vlen);
          let s = `<text x="6" y="${y}" class="bold">${name}</text>`;
          for (const i of range(8)) {
            const [x, yy] = vlen === 1024 ? [6 + (i % 2) * 226, y + 12 + Math.floor(i / 2) * 28] : [6 + (i % 8) * 58, y + 12];
            const fill = Math.max(0, Math.min(1, bits / vlen - i));
            s += `<rect x="${x}" y="${yy}" width="${width}" height="22" rx="3" class="${i < need ? "b" : "g"}"/>`;
            s += `<rect x="${x + 2}" y="${yy + 2}" width="${Math.max(0, (width - 4) * fill)}" height="18" rx="2" style="fill:var(--${vlen === 256 ? "narrow" : "wide"})"/>`;
          }
          return s;
        };
        return svg(
          480,
          262,
          `${parts[at][0]} need ${bits / 256} registers of 256 bits, or ${bits / 1024} of 1024 bits.`,
          `<text x="240" y="20" class="t bold">${parts[at][0]} = ${bits} bits</text>` +
            draw(58, 256, `VLEN 256: ${bits / 256} registers`) +
            draw(130, 1024, `VLEN 1024: ${bits / 1024 === 0.5 ? "half a register" : bits / 1024 === 1 ? "1 register" : `${bits / 1024} registers`}`),
        );
      },
      say: (at) =>
        [
          "One panel row has 64 weights. A VLEN 256 core reads it into 2 registers, a VLEN 1024 core into half of one.",
          "Multiplying two 8-bit numbers needs 16 bits, so the products take twice the space.",
          "The sums need 32 bits. The narrow core now uses a group of 8 registers, the largest that RVV allows. That is why a panel isn't wider than 64.",
        ][at],
    });
  },

  // Copying and computing blocks of weights.
  fetch(figure) {
    const stage = figure.querySelector(".stage");
    const slider = figure.querySelector("input");
    const names = { demand: "Copy, then compute", ahead: "Copy the next block during this one", rows: "Prefetch a few rows ahead" };
    const draw = () => {
      const copy = Number(slider.value);
      figure.querySelector("output").textContent = `${copy.toFixed(1)}x`;
      const all = Object.entries(names).map(([id, name]) => [name, fetchPlan(id, 5, copy)]);
      const longest = all[0][1].end;
      const bar = (s, i, color) =>
        `<i style="left:${(s.start / longest) * 100}%;width:${((s.end - s.start) / longest) * 100}%;background:var(${color})">${i + 1}</i>`;
      show(
        stage,
        all
          .map(
            ([name, p]) =>
              `<p style="margin:12px 0 4px"><b>${name}</b>: ${p.end.toFixed(1)}</p><div class="gantt">` +
              `<div class="row"><span>Copy</span><div class="lane" style="height:22px">${p.copies.map((s, i) => bar(s, i, "--muted")).join("")}</div></div>` +
              `<div class="row"><span>Compute</span><div class="lane" style="height:22px">${p.work.map((s, i) => bar(s, i, "--e6")).join("")}</div></div></div>`,
          )
          .join(""),
      );
    };
    slider.oninput = draw;
    draw();
  },

  // Tasks of one layer on narrow and wide cores.
  schedule(figure) {
    const systems = {
      "2n": "2 narrow cores",
      "1n1w": "1 narrow, 1 wide",
      "2n2w": "2 narrow, 2 wide",
      "4n4w": "4 narrow, 4 wide",
    };
    const loads = {
      skewed: ["Uneven prompt", [40, 22, 12, 8, 6, 4, 3, 1]],
      even: ["Even prompt", Array(8).fill(12)],
      single: ["One token", [0, 1, 0, 0, 0, 1, 0, 0]],
    };
    const stage = figure.querySelector(".stage");
    const find = (id) => figure.querySelector(`#${id}`);
    const fill = (id, list) => (find(id).innerHTML = list.map(([v, name]) => `<option value="${v}">${name}</option>`).join(""));
    fill("system", Object.entries(systems));
    fill("load", Object.entries(loads).map(([id, [name]]) => [id, name]));
    fill("policy", Object.entries(POLICIES));
    find("system").value = "2n2w";
    find("policy").value = "equal";
    find("ratio").value = BELIEVED.toFixed(1);
    const button = figure.querySelector("button.go");
    let playing = 0;
    let done = 1;
    const draw = () => {
      const id = find("system").value;
      const cores = [
        ...Array(Number(id[0])).fill("narrow"),
        ...Array(id.length > 2 ? Number(id[2]) : 0).fill("wide"),
      ];
      const ratio = Number(find("ratio").value);
      const tokens = loads[find("load").value][1];
      const policy = find("policy").value;
      figure.querySelector("output[for=ratio]").textContent = `${ratio.toFixed(1)}x`;
      const runs = Object.keys(POLICIES).map((p) => [p, simulate(p, cores, tokens, ratio)]);
      const run = runs.find(([p]) => p === policy)[1];
      const longest = run.end;
      const lanes = cores
        .map((kind, c) => {
          const tasks = run.spans
            .filter((s) => s.core === c)
            .map((s) => {
              const width = ((s.end - s.start) / longest) * 100;
              const name = "ABCDEFGH"[s.expert];
              return `<i class="${s.stage === 2 ? "down" : ""}" title="Expert ${name}, ${s.stage === 1 ? "gate and up" : "down"} task" style="left:${(s.start / longest) * 100}%;width:${width}%;background:var(--e${s.expert});color:${INK.has(s.expert) ? "#1b1a17" : "#fff"}">${width > 3.5 ? name : ""}</i>`;
            })
            .join("");
          return `<div class="row"><span>${kind === "wide" ? "Wide" : "Narrow"} ${kind === "wide" ? c - Number(id[0]) + 1 : c + 1}</span><div class="lane" style="height:${kind === "wide" ? 40 : 22}px">${tasks}<span class="shade" style="width:${(1 - done) * 100}%"></span><span class="mark" style="left:${(run.ideal / longest) * 100}%"></span></div></div>`;
        })
        .join("");
      const worst = Math.max(...runs.map(([, r]) => r.end / r.ideal));
      const bars = runs
        .map(
          ([p, r]) =>
            `<div><span>${p === policy ? `<b>${POLICIES[p]}</b>` : POLICIES[p]}</span><i class="${p === policy ? "" : "dim"}" style="width:${(r.end / r.ideal / worst) * 100}%"></i><span>${(r.end / r.ideal).toFixed(2)}</span></div>`,
        )
        .join("");
      const html =
        `<p style="margin:0 0 10px"><b>${(longest / 1e6).toFixed(longest < 1e6 ? 3 : 2)} million cycles</b>, ${(longest / run.ideal).toFixed(2)} times the best possible (dashed line)</p>` +
        (find("load").value === "single"
          ? `<p><b>Careful:</b> with one token, cores mostly wait for memory, which this model leaves out. On a real system the schedules are then much closer together.</p>`
          : "") +
        `<div class="gantt">${lanes}</div>` +
        `<h3 style="margin-top:20px">Time compared with the best possible, 1.00</h3><div class="bars">${bars}</div>`;
      if (playing) show(stage, html);
      else stage.innerHTML = html;
    };
    const stop = () => {
      cancelAnimationFrame(playing);
      playing = 0;
      button.textContent = "Play";
    };
    button.onclick = () => {
      if (playing) return stop();
      if (done >= 1) done = 0;
      if (still.matches) return (done = 1), draw();
      button.textContent = "Pause";
      let last = performance.now();
      const tick = (now) => {
        done = Math.min(1, done + (now - last) / 6000);
        last = now;
        draw();
        if (done < 1) playing = requestAnimationFrame(tick);
        else stop();
      };
      playing = requestAnimationFrame(tick);
    };
    figure.oninput = () => (stop(), (done = 1), draw());
    draw();
  },
};

for (const figure of document.querySelectorAll("[data-fig]")) FIGURES[figure.dataset.fig](figure);
