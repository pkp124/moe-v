// A small model of one MoE layer on several cores. It counts arithmetic only: no
// memory, no time to take a task. The study in docs/studies/scheduling has the
// model that MoeV's decisions rest on.

export const SPEED = { narrow: 4.8, wide: 11.3 }; // int8 multiply-adds per cycle, gem5, weights in L1
export const BELIEVED = SPEED.wide / SPEED.narrow;

const WIDTH = 512; // numbers per token
const HIDDEN = 256; // numbers inside an expert
const PANEL = 64;

// One task per weight panel: 8 gate and up panels, then 8 down panels.
export function makeTasks(tokens) {
  const tasks = [];
  for (const stage of [1, 2])
    tokens.forEach((count, expert) => {
      if (!count) return;
      const depth = stage === 1 ? WIDTH : HIDDEN;
      const panels = stage === 1 ? (2 * HIDDEN) / PANEL : WIDTH / PANEL;
      for (let p = 0; p < panels; p++) tasks.push({ expert, stage, work: count * depth * PANEL });
    });
  return tasks;
}

const largestFirst = (tasks) => [...tasks].sort((a, b) => a.stage - b.stage || b.work - a.work);

// Alternates large and small tasks within each stage.
function mixed(tasks) {
  const out = [];
  for (const stage of [1, 2]) {
    const sorted = largestFirst(tasks.filter((t) => t.stage === stage));
    const half = Math.ceil(sorted.length / 2);
    const [large, small] = [sorted.slice(0, half), sorted.slice(half).reverse()];
    large.forEach((t, i) => out.push(t, ...(small[i] ? [small[i]] : [])));
  }
  return out;
}

const least = (list) => list.indexOf(Math.min(...list));

// Divides the tasks in advance. `believed` are the speeds that the plan assumes.
function plan(tasks, believed) {
  const lists = believed.map(() => []);
  for (const stage of [1, 2]) {
    const load = believed.map(() => 0);
    for (const task of largestFirst(tasks.filter((t) => t.stage === stage))) {
      const core = least(load.map((l, c) => (l + task.work) / believed[c]));
      load[core] += task.work;
      lists[core].push(task);
    }
  }
  return lists;
}

export const POLICIES = {
  experts: "Whole experts, the same number for each core",
  equal: "The same amount of work for each core",
  planned: "Planned from measured speeds",
  shared: "Shared list",
};

// `cores` are "narrow" or "wide". `ratio` is how fast a wide core turns out to be,
// compared with a narrow one. Returns when each task ran on which core.
export function simulate(policy, cores, tokens, ratio) {
  const tasks = makeTasks(tokens);
  const speed = cores.map((kind) => SPEED.narrow * (kind === "wide" ? ratio : 1));
  const free = cores.map(() => 0);
  const ready = tokens.map(() => 0); // when all gate and up tasks of the expert are done
  const spans = [];
  const run = (task, core) => {
    const start = task.stage === 1 ? free[core] : Math.max(free[core], ready[task.expert]);
    const end = start + task.work / speed[core];
    if (task.stage === 1) ready[task.expert] = Math.max(ready[task.expert], end);
    free[core] = end;
    spans.push({ ...task, core, start, end });
  };

  if (policy === "shared") {
    // The first stage comes first in the list, so `ready` is known in time.
    for (const task of mixed(tasks)) run(task, least(free));
  } else {
    let lists;
    if (policy === "experts") {
      const active = tokens.map((_, e) => e).filter((e) => tokens[e]);
      lists = cores.map((_, c) => tasks.filter((t) => active.indexOf(t.expert) % cores.length === c));
    } else {
      const believed = cores.map((kind) => (policy === "planned" && kind === "wide" ? BELIEVED : 1));
      lists = plan(tasks, believed);
    }
    for (const stage of [1, 2])
      lists.forEach((list, core) => list.filter((t) => t.stage === stage).forEach((t) => run(t, core)));
  }

  const total = tasks.reduce((sum, t) => sum + t.work, 0);
  const ideal = total / speed.reduce((a, b) => a + b);
  return { spans, end: Math.max(...free), ideal };
}

// Weights for `blocks` blocks. Computing a block takes 1, copying it takes `copy`.
export function fetchPlan(method, blocks, copy) {
  const copies = [];
  const work = [];
  for (let i = 0; i < blocks; i++) {
    const before = work[i - 1] || { start: 0, end: 0 };
    if (method === "rows") {
      // Rows arrive while earlier rows are used, so the slower of the two decides.
      const end = before.end + Math.max(1, copy);
      copies.push({ start: before.end, end: before.end + copy });
      work.push({ start: before.end, end });
      continue;
    }
    const engine = copies[i - 1] ? copies[i - 1].end : 0;
    const start = method === "ahead" ? Math.max(engine, before.start) : before.end;
    copies.push({ start, end: start + copy });
    const begin = Math.max(before.end, start + copy);
    work.push({ start: begin, end: begin + 1 });
  }
  return { copies, work, end: work[blocks - 1].end };
}
