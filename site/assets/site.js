// Menu, links to the next page, and the parts that figures share.

export const PAGES = [
  ["index.html", "Start"],
  ["transformers.html", "Transformers"],
  ["moe.html", "Mixture of experts"],
  ["kinds.html", "Kinds of MoE"],
  ["hardware.html", "MoE on hardware"],
  ["moev.html", "MoeV"],
  ["schedules.html", "Schedules"],
  ["papers.html", "Papers and terms"],
];

export const still = matchMedia("(prefers-reduced-motion: reduce)");

function menu() {
  const here = location.pathname.split("/").pop() || "index.html";
  const at = PAGES.findIndex(([file]) => file === here);
  const link = ([file, name], i) =>
    `<a href="${file}"${i === at ? ' aria-current="page"' : ""}>${i ? name : "MoE guide"}</a>`;
  const top = document.querySelector(".top");
  if (top) {
    top.innerHTML = PAGES.map(link).join("");
    const now = top.querySelector("[aria-current]");
    if (now) top.scrollLeft = now.offsetLeft - 60;
  }
  const next = document.querySelector(".next");
  if (next && at >= 0) {
    const [before, after] = [PAGES[at - 1], PAGES[at + 1]];
    next.innerHTML =
      (before ? `<a href="${before[0]}">Back: ${before[1]}</a>` : "<span></span>") +
      (after ? `<a href="${after[0]}"><b>Next: ${after[1]}</b></a>` : "");
  }
}

// Makes `old` look like `now`, keeping elements so that changes can fade.
export function morph(old, now) {
  if (old.nodeType !== now.nodeType || old.nodeName !== now.nodeName) return old.replaceWith(now);
  if (old.nodeType === 3) {
    if (old.data !== now.data) old.data = now.data;
    return;
  }
  for (const { name } of [...old.attributes]) if (!now.hasAttribute(name)) old.removeAttribute(name);
  for (const { name, value } of now.attributes) if (old.getAttribute(name) !== value) old.setAttribute(name, value);
  const [a, b] = [[...old.childNodes], [...now.childNodes]];
  if (a.length !== b.length) old.replaceChildren(...b);
  else a.forEach((node, i) => morph(node, b[i]));
}

export function show(stage, html) {
  const now = stage.cloneNode(false);
  now.innerHTML = html;
  morph(stage, now);
}

// A figure that is stepped through. render(i) gives the picture of step i, and
// say(i) one or two sentences about it. It opens at step `start`, and the first
// press of Play begins at step 0.
export function player(figure, { steps, render, say, ms = 2200, start = 0 }) {
  const stage = figure.querySelector(".stage");
  const text = document.createElement("p");
  text.className = "say";
  text.setAttribute("aria-live", "polite");
  const ctl = document.createElement("div");
  ctl.className = "ctl";
  ctl.innerHTML = `<button class="go">Play</button><button>Back</button><button>Next</button><span class="count"></span>`;
  stage.after(text, ctl);
  const [go, back, next] = ctl.querySelectorAll("button");
  let at = start;
  let fresh = true;
  let timer = 0;
  const draw = () => {
    show(stage, render(at));
    text.textContent = say(at);
    back.disabled = at === 0;
    next.disabled = at === steps - 1;
    ctl.querySelector(".count").textContent = `${at + 1} of ${steps}`;
  };
  const stop = () => {
    clearInterval(timer);
    timer = 0;
    go.textContent = "Play";
    text.setAttribute("aria-live", "polite");
  };
  const move = (to) => {
    at = Math.max(0, Math.min(steps - 1, to));
    draw();
    if (at === steps - 1) stop();
  };
  go.onclick = () => {
    if (timer) return stop();
    if (fresh || at === steps - 1) move(0);
    fresh = false;
    timer = setInterval(() => move(at + 1), ms);
    go.textContent = "Pause";
    text.setAttribute("aria-live", "off"); // or a screen reader never stops
  };
  back.onclick = () => ((fresh = false), stop(), move(at - 1));
  next.onclick = () => ((fresh = false), stop(), move(at + 1));
  draw();
}

// Calls frame(t) with the seconds played so far, while the figure is visible.
export function loop(figure, frame, { button, at = 0 }) {
  let time = at;
  let last = 0;
  let id = 0;
  let seen = false;
  let on = !still.matches;
  const tick = (now) => {
    if (last) time += Math.min(0.1, (now - last) / 1000);
    last = now;
    frame(time);
    id = requestAnimationFrame(tick);
  };
  const update = () => {
    cancelAnimationFrame(id);
    last = 0;
    if (on && seen) id = requestAnimationFrame(tick);
    button.textContent = on ? "Pause" : "Play";
  };
  button.onclick = () => ((on = !on), update());
  const watch = new IntersectionObserver(([entry]) => ((seen = entry.isIntersecting), update()));
  watch.observe(figure);
  frame(time);
  update();
}

export const range = (n) => Array.from({ length: n }, (_, i) => i);
export const softmax = (list) => {
  const e = list.map((v) => Math.exp(v - Math.max(...list)));
  const sum = e.reduce((a, b) => a + b);
  return e.map((v) => v / sum);
};
// Indices of the k largest, largest first.
export const top = (list, k) =>
  range(list.length).sort((a, b) => list[b] - list[a]).slice(0, k);

menu();
