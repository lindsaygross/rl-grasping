// Does the browser simulator agree with PyBullet?   node web_test.mjs
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { GraspSim, Policy, dist } from "./docs/sim.js";

const load = (name) => JSON.parse(readFileSync(new URL(`./docs/data/${name}.json`, import.meta.url)));
const robot = load("robot"), policies = load("policies"), reference = load("reference");
const sim = new GraspSim(robot);
const nets = policies.stages.map((s) => new Policy(s.weights, policies.layers));
const best = nets.at(-1);

function play(net, cube, cameraError) {
  sim.reset(cube);
  while (!sim.done) sim.step(net.act(sim.observe(cameraError)));
}

// Small deterministic generator so runs are repeatable
let seed = 1;
const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const spawn = () => [0, 1].map((i) => robot.spawnLow[i] + rand() * (robot.spawnHigh[i] - robot.spawnLow[i]));
const rate = (net, offset, n = 200) => {
  let wins = 0;
  for (let i = 0; i < n; i++) {
    const a = rand() * 2 * Math.PI;
    play(net, spawn(), [offset * Math.cos(a), offset * Math.sin(a)]);
    wins += sim.success;
  }
  return wins / n;
};
const pct = (v) => `${Math.round(v * 100)}%`.padStart(4);

// Compare paths up to the grasp. After it the hand reverses, so finishing one step
// sooner or later would show up as a big gap that says nothing about accuracy.
let worst = 0, total = 0, count = 0, stepGap = 0;
for (const { cube, hand } of reference.paths) {
  sim.reset(cube);
  while (!sim.done) {
    const i = sim.steps;
    sim.step(best.act(sim.observe()));
    if (sim.held || !hand[i]) continue;
    const gap = dist(sim.hand, hand[i]);
    worst = Math.max(worst, gap);
    total += gap;
    count++;
  }
  stepGap = Math.max(stepGap, Math.abs(sim.steps - hand.length));
}
console.log(`hand position gap while reaching: mean ${(total / count * 1000).toFixed(1)} mm, `
  + `worst ${(worst * 1000).toFixed(1)} mm; episodes differ by at most ${stepGap} step(s)`);

let agree = 0;
let map = "";
for (const [x, y, ok] of reference.grid) {
  play(best, [x, y]);
  agree += +sim.success === ok;
  map += +sim.success === ok ? (ok ? "#" : ".") : (ok ? "-" : "+");
}
console.log(`whole-table grid: same outcome on ${agree}/${reference.grid.length} cells (- PyBullet only, + browser only)`);
console.log(map.match(/.{11}/g).join("\n"));

console.log("\ntraining steps  PyBullet  browser");
const gaps = policies.stages.map((s, i) => {
  const mine = rate(nets[i], 0);
  console.log(`${String(s.steps).padStart(14)}  ${pct(s.success)}      ${pct(mine)}`);
  return Math.abs(mine - s.success);
});
console.log("\ncamera offset   PyBullet  browser");
for (const [o, r] of policies.offsets) {
  const mine = rate(best, o);
  console.log(`${`${o * 100} cm`.padStart(14)}  ${pct(r)}      ${pct(mine)}`);
  gaps.push(Math.abs(mine - r));
}

assert(worst < 0.01, "hand path strays more than 1 cm from PyBullet");
assert(agree / reference.grid.length > 0.85, "outcomes disagree across the table");
assert(Math.max(...gaps) < 0.2, "success rates disagree");
console.log("\nok");
