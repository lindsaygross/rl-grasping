// The grasping environment from env.py, rebuilt without a physics engine.
//
// PyBullet's position motors close 10% of the remaining joint error on every
// 1/240 s tick, so the arm's motion can be reproduced from kinematics alone.
// Contact is reduced to two rules: a finger coming down on top of the cube stops
// there, and a finger moving sideways into the cube pushes it along.
// web_test.mjs checks the result against real PyBullet rollouts.

const TICKS = 10; // simulation ticks per action
const MOTOR_GAIN = 0.1;
// Largest change in joint speed per tick, in radians per tick. Only the shoulder
// (joint 1) hits its torque limit, so only it lags. Fitted to PyBullet rollouts.
const MAX_SPEEDUP = [9, 0.0012, 9, 9, 9, 9, 9];

// ---------- vectors, quaternions [x, y, z, w], rigid transforms {p, q} ----------

const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

const qmul = ([ax, ay, az, aw], [bx, by, bz, bw]) => [
  aw * bx + ax * bw + ay * bz - az * by,
  aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw,
  aw * bw - ax * bx - ay * by - az * bz];
const qinv = ([x, y, z, w]) => [-x, -y, -z, w];
const rotate = (q, v) => {
  const t = cross(q, v).map((c) => 2 * c);
  return add(add(v, t.map((c) => c * q[3])), cross(q, t));
};
const axisAngle = (axis, angle) => {
  const s = Math.sin(angle / 2);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
const compose = (a, b) => ({ p: add(a.p, rotate(a.q, b.p)), q: qmul(a.q, b.q) });

// Solve A x = b for a small dense system
function solve(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let best = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[best][c])) best = r;
    [M[c], M[best]] = [M[best], M[c]];
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

// ---------- policy ----------

export class Policy {
  constructor(base64, layers) {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const flat = new Float32Array(bytes.buffer);
    let at = 0;
    this.layers = layers.slice(1).map((out, i) => {
      const inp = layers[i];
      const w = flat.subarray(at, (at += out * inp));
      const b = flat.subarray(at, (at += out));
      return { inp, out, w, b };
    });
  }

  act(obs) {
    let x = obs;
    this.layers.forEach(({ inp, out, w, b }, l) => {
      const y = new Array(out);
      for (let r = 0; r < out; r++) {
        let s = b[r];
        for (let c = 0; c < inp; c++) s += w[r * inp + c] * x[c];
        y[r] = l < this.layers.length - 1 ? Math.tanh(s) : clamp(s, -1, 1);
      }
      x = y;
    });
    return x;
  }
}

// ---------- environment ----------

export class GraspSim {
  constructor(robot) {
    this.robot = robot;
    this.reset([0.64, 0]);
  }

  reset([x, y]) {
    const r = this.robot;
    this.q = [...r.home];
    this.qTarget = [...r.home];
    this.qStep = r.home.map(() => 0); // joint motion during the last tick
    this.fingers = [...r.fingersOpen];
    this.cube = { p: [x, y, r.cubeHalf], q: [0, 0, 0, 1] };
    this.held = null;
    this.steps = 0;
    this.done = false;
    this.success = false;
    this.hand = this.graspFrame().p;
  }

  // World frames of all links for the given arm and finger joint angles
  frames(q = this.q, fingers = this.fingers) {
    const { links, gripperJoints } = this.robot;
    const out = [];
    links.forEach((link, i) => {
      const angle = i < 7 ? q[i] : fingers[gripperJoints.indexOf(i)] ?? 0;
      const local = { p: link.pos, q: qmul(link.quat, axisAngle(link.axis, angle)) };
      out.push(link.parent < 0 ? local : compose(out[link.parent], local));
    });
    return out;
  }

  armFrames(q) {
    const out = [];
    for (let i = 0; i < 7; i++) {
      const link = this.robot.links[i];
      const local = { p: link.pos, q: qmul(link.quat, axisAngle(link.axis, q[i])) };
      out.push(i ? compose(out[i - 1], local) : local);
    }
    return out;
  }

  graspFrame(q = this.q) {
    return compose(this.armFrames(q)[6], { p: this.robot.graspOffset, q: [0, 0, 0, 1] });
  }

  // Damped least squares, starting from the current pose, gripper pointing down
  solveIK(target) {
    const q = [...this.q];
    for (let iter = 0; iter < 30; iter++) {
      const frames = this.armFrames(q);
      const tip = compose(frames[6], { p: this.robot.graspOffset, q: [0, 0, 0, 1] });
      let dq = qmul(this.robot.down, qinv(tip.q));
      if (dq[3] < 0) dq = dq.map((c) => -c);
      const err = [...sub(target, tip.p), 2 * dq[0], 2 * dq[1], 2 * dq[2]];
      if (Math.hypot(...err) < 1e-5) break;
      const J = frames.map((f, i) => {
        const axis = rotate(f.q, this.robot.links[i].axis);
        return [...cross(axis, sub(tip.p, f.p)), ...axis];
      });
      const A = err.map((_, r) => err.map((__, c) =>
        J.reduce((s, col) => s + col[r] * col[c], r === c ? 1e-4 : 0)));
      const y = solve(A, err);
      J.forEach((col, i) => { q[i] += col.reduce((s, v, r) => s + v * y[r], 0); });
    }
    return q;
  }

  // What the policy sees. cameraError shifts the cube's reported position.
  observe(cameraError = [0, 0]) {
    const c = this.cube.p;
    return [...this.q, ...this.hand, this.held ? 1 : 0,
      c[0] + cameraError[0], c[1] + cameraError[1], c[2]];
  }

  // Begin an action, then call tick() TICKS times, then finish()
  begin(action) {
    const r = this.robot;
    const target = this.hand.map((h, i) =>
      clamp(h + clamp(action[i], -1, 1) * r.actionScale, r.workspaceLow[i], r.workspaceHigh[i]));
    this.qTarget = this.solveIK(target);
  }

  tick() {
    const { links, fingersOpen, fingersClosed } = this.robot;
    this.qStep = this.qStep.map((last, i) => clamp(
      MOTOR_GAIN * (this.qTarget[i] - this.q[i]), last - MAX_SPEEDUP[i], last + MAX_SPEEDUP[i]));
    const q = this.q.map((v, i) => clamp(v + this.qStep[i], links[i].low, links[i].high));
    const tip = this.graspFrame(q);
    if (!this.held && this.landsOnCube(tip.p)) {
      this.qStep = this.qStep.map(() => 0);
      return;
    }
    this.q = q;
    this.hand = tip.p;
    const goal = this.held ? fingersClosed : fingersOpen;
    this.fingers = this.fingers.map((f, i) => f + MOTOR_GAIN * (goal[i] - f));
    if (this.held) this.cube = compose(tip, this.held);
    else this.pushCube();
  }

  finish() {
    const r = this.robot;
    if (!this.held && this.distance() < r.graspDistance) {
      const tip = this.graspFrame();
      const inv = qinv(tip.q);
      this.held = { p: rotate(inv, sub(this.cube.p, tip.p)), q: qmul(inv, this.cube.q) };
    }
    this.steps++;
    this.success = !!this.held && this.cube.p[2] > r.liftHeight;
    this.done = this.success || this.steps >= r.maxSteps;
    return this.done;
  }

  step(action) {
    this.begin(action);
    for (let i = 0; i < TICKS; i++) this.tick();
    return this.finish();
  }

  distance() { return dist(this.hand, this.cube.p); }

  // The elbow is pinned at its limit, so the arm cannot go lower or closer
  elbowAtLimit() { return Math.abs(this.q[3]) > this.robot.links[3].high - 0.02; }

  // Open fingers are two boxes beside the grasp point. Returns how deep the cube
  // sits in each one, seen from above.
  fingerOverlaps(hand) {
    const h = this.robot.cubeHalf;
    return [-1, 1].map((side) => {
      const dx = this.cube.p[0] - (hand[0] + side * 0.068);
      const dy = this.cube.p[1] - hand[1];
      return { dx, dy, x: 0.018 + h - Math.abs(dx), y: 0.0125 + h - Math.abs(dy) };
    }).filter((o) => o.x > 0 && o.y > 0);
  }

  fingersBelowCubeTop(hand) { return hand[2] - 0.007 < 2 * this.robot.cubeHalf; }

  landsOnCube(hand) {
    return this.fingersBelowCubeTop(hand) && !this.fingersBelowCubeTop(this.hand)
      && this.fingerOverlaps(hand).length > 0;
  }

  pushCube() {
    if (!this.fingersBelowCubeTop(this.hand)) return;
    for (const o of this.fingerOverlaps(this.hand)) {
      if (o.x < o.y) this.cube.p[0] += Math.sign(o.dx || 1) * o.x;
      else this.cube.p[1] += Math.sign(o.dy || 1) * o.y;
    }
  }
}

export { TICKS };
