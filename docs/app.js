import * as THREE from "./vendor/three.js";
import { GraspSim, Policy, TICKS } from "./sim.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), canvas = $("view"), statusLine = $("status");

const TICKS_PER_SECOND = 90; // the simulation runs at 240, so this is slow motion
const FAST_AFTER = 35; // steps; a run that is still going by now is usually lost
const TABLE = { x: [-0.25, 1.25], y: [-0.5, 0.5] };
const PLACE = { x: [0.3, 0.88], y: [-0.44, 0.44] }; // where the cube may go
const CAMERA_ERROR_DIR = [Math.cos(1.1), Math.sin(1.1)];
const DRIVE_STEPS = 600;

const getJSON = async (path) => {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return res.json();
};

main().catch((error) => {
  console.error(error);
  statusLine.textContent = "The 3D view couldn't start. It needs WebGL, so try another browser or turn on hardware acceleration.";
});

async function main() {
  const [robot, data] = await Promise.all([getJSON("data/robot.json"), getJSON("data/policies.json")]);
  const sim = new GraspSim(robot);
  const nets = data.stages.map((s) => new Policy(s.weights, data.layers));
  const view = await buildView(robot);

  const state = {
    mode: "idle", // idle, homing, running, dragging
    driving: false,
    stage: nets.length - 1,
    offset: 0,
    cube: [0.6, 0.06],
    ticksLeft: 0,
    clock: 0,
    homing: null,
  };

  // ---------- running ----------

  const cameraError = () => CAMERA_ERROR_DIR.map((c) => c * state.offset);

  // Ease the arm back to its start pose, then go
  function start(cube = state.cube) {
    state.cube = cube;
    const from = { q: [...sim.q], fingers: [...sim.fingers] };
    sim.reset(cube);
    state.homing = { from, to: { q: [...sim.q], fingers: [...sim.fingers] }, t: 0 };
    state.mode = "homing";
    state.ticksLeft = 0;
    state.clock = 0;
    view.newTrail();
    view.extendTrail(sim.hand);
    say(state.driving ? "Your turn." : "Reaching…");
  }

  function nextAction() {
    return state.driving ? driveAction() : nets[state.stage].act(sim.observe(cameraError()));
  }

  function advance(dt) {
    if (state.mode === "homing") {
      const h = state.homing;
      h.t = Math.min(1, h.t + dt / 0.35);
      const e = h.t * h.t * (3 - 2 * h.t);
      const mix = (a, b) => a.map((v, i) => v + (b[i] - v) * e);
      view.pose(sim.frames(mix(h.from.q, h.to.q), mix(h.from.fingers, h.to.fingers)), sim.cube);
      if (h.t === 1) state.mode = "running";
      return;
    }
    if (state.mode !== "running") return;

    const rush = !state.driving && sim.steps > FAST_AFTER ? 5 : 1;
    state.clock += dt * TICKS_PER_SECOND * rush;
    while (state.clock >= 1 && state.mode === "running") {
      if (state.ticksLeft === 0) {
        const action = nextAction();
        if (!action) { state.clock = 0; break; } // driving, no key held
        sim.begin(action);
        state.ticksLeft = TICKS;
      }
      sim.tick();
      state.clock--;
      if (--state.ticksLeft === 0) {
        sim.finish();
        view.extendTrail(sim.hand);
        const over = state.driving ? sim.success || sim.steps >= DRIVE_STEPS : sim.done;
        if (over) finish();
      }
    }
    view.pose(sim.frames(), sim.cube);
  }

  function finish() {
    state.mode = "idle";
    const tick = document.createElement("i");
    if (sim.success) tick.className = "ok";
    $("runs").append(tick);
    while ($("runs").children.length > 36) $("runs").firstChild.remove();

    if (state.driving) {
      if (sim.success) {
        const best = policySteps(state.cube);
        say(`<b>You lifted it</b> in ${sim.steps} steps. ${best ? `The trained policy takes ${best} from the same spot.` : "The trained policy can't get this one."}`);
      } else say("Out of steps. Try a random spot.");
    } else if (sim.success) say(`<b>Lifted</b> in ${sim.steps} steps.`);
    else say(explainMiss());
  }

  // How the finished policy does on this cube, worked out off screen
  function policySteps(cube) {
    const trial = new GraspSim(robot);
    trial.reset(cube);
    while (!trial.done) trial.step(nets.at(-1).act(trial.observe()));
    return trial.success ? trial.steps : null;
  }

  function explainMiss() {
    const last = state.stage === nets.length - 1;
    const steps = data.stages[state.stage].steps;
    if (steps === 0) return "Missed. It hasn't practiced at all yet, so the moves are close to random.";
    if (!last) return `Missed. ${steps.toLocaleString("en-US")} steps of practice wasn't enough for this one.`;
    if (sim.elbowAtLimit()) return "Missed. The elbow is bent as far as it goes, so the fingers can't get down there.";
    if (state.offset > 0) return "Missed. It went to where the camera said the cube was.";
    return "Missed. This spot is too far from where it practiced.";
  }

  function say(html) { statusLine.innerHTML = html; }

  // ---------- bar controls ----------

  const percent = (v) => `${Math.round(v * 100)}%`;

  function bars(id, items, selected, onPick, describe) {
    const box = $(id), row = box.querySelector(".bar-row"), readout = box.querySelector(".readout");
    items.forEach((item, i) => {
      const label = document.createElement("label");
      label.className = "bar";
      label.innerHTML = `<input type="radio" name="${id}" value="${i}" aria-label="${item.long}, lifts ${percent(item.rate)}">`
        + `<span class="track"><span class="fill" style="height:${item.rate * 100}%"></span></span>`
        + `<span class="name" aria-hidden="true">${item.short}</span>`;
      const input = label.firstChild;
      input.checked = i === selected;
      input.addEventListener("change", () => {
        readout.textContent = describe(item);
        onPick(i);
      });
      row.append(label);
    });
    readout.textContent = describe(items[selected]);
  }

  bars("training", data.stages.map((s) => ({
    rate: s.success,
    short: s.steps ? `${Math.round(s.steps / 1000)}k` : "0",
    long: `${s.steps.toLocaleString("en-US")} steps`,
  })), state.stage, (i) => { state.stage = i; start(); },
  (s) => `${s.long}. Lifts ${percent(s.rate)} of cubes in the dashed square.`);

  bars("camera", data.offsets.map(([offset, rate]) => ({
    rate, offset, short: `${Math.round(offset * 100)}cm`, long: `${Math.round(offset * 100)} cm off`,
  })), 0, (i) => {
    state.offset = data.offsets[i][0];
    view.showGhost(state.offset > 0 ? cameraError() : null);
    start();
  }, (s) => (s.offset ? `${s.long}. ` : "Camera is spot on. ") + `Fully trained, it lifts ${percent(s.rate)}.`);

  $("again").addEventListener("click", () => {
    const pick = (i) => robot.spawnLow[i] + Math.random() * (robot.spawnHigh[i] - robot.spawnLow[i]);
    start([pick(0), pick(1)]);
  });

  // ---------- driving by hand ----------

  const held = new Set();
  const KEYS = {
    ArrowUp: "forward", ArrowDown: "back", ArrowLeft: "left", ArrowRight: "right",
    KeyW: "up", KeyS: "down",
  };

  function driveAction() {
    if (!held.size) return null;
    const axis = (plus, minus) => held.has(plus) - held.has(minus);
    const { right, forward } = view.screenAxes();
    const side = axis("right", "left"), ahead = axis("forward", "back");
    return [
      right[0] * side + forward[0] * ahead,
      right[1] * side + forward[1] * ahead,
      axis("up", "down"),
    ].map((v) => v * 0.5);
  }

  function hold(move, on) {
    held[on ? "add" : "delete"](move);
    document.querySelector(`[data-move="${move}"]`).classList.toggle("on", on);
  }
  const releaseAll = () => [...held].forEach((move) => hold(move, false));

  addEventListener("keydown", (e) => {
    if (!state.driving || !KEYS[e.code] || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    hold(KEYS[e.code], true);
  });
  addEventListener("keyup", (e) => { if (KEYS[e.code]) hold(KEYS[e.code], false); });
  addEventListener("blur", releaseAll);

  document.querySelectorAll("[data-move]").forEach((button) => {
    const move = button.dataset.move;
    button.addEventListener("pointerdown", (e) => {
      button.setPointerCapture(e.pointerId);
      hold(move, true);
    });
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      button.addEventListener(type, () => hold(move, false));
    }
    button.addEventListener("contextmenu", (e) => e.preventDefault());
    // Enter and space on a focused button
    button.addEventListener("keydown", (e) => {
      if (e.code === "Enter" || e.code === "Space") { e.preventDefault(); hold(move, true); }
    });
    button.addEventListener("keyup", (e) => {
      if (e.code === "Enter" || e.code === "Space") hold(move, false);
    });
    button.addEventListener("blur", () => hold(move, false));
  });

  $("drive").addEventListener("click", () => {
    state.driving = !state.driving;
    releaseAll();
    $("drive").setAttribute("aria-pressed", state.driving);
    $("drive").textContent = state.driving ? "Give it back" : "Drive it yourself";
    $("policy-controls").hidden = state.driving;
    $("drive-controls").hidden = !state.driving;
    document.body.classList.toggle("driving", state.driving);
    // Stacked layout: bring the arm and the pad into view together
    if (matchMedia("(max-width: 860px)").matches) scrollTo({ top: 0 });
    view.showGhost(!state.driving && state.offset > 0 ? cameraError() : null);
    start();
  });

  // ---------- placing the cube ----------

  let press = null;
  const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));
  const place = (point) => [clamp(point[0], PLACE.x), clamp(point[1], PLACE.y)];

  function dragTo(cube) {
    sim.reset(cube);
    state.cube = cube;
    view.pose(sim.frames(), sim.cube);
  }

  canvas.addEventListener("pointerdown", (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    press = { x: e.clientX, y: e.clientY, moved: false, onCube: view.hitsCube(e) };
    if (press.onCube) {
      canvas.setPointerCapture(e.pointerId);
      view.controls.enabled = false;
    }
  }, { capture: true });

  canvas.addEventListener("pointermove", (e) => {
    if (!press) {
      if (e.pointerType === "mouse") canvas.style.cursor = view.hitsCube(e) ? "grab" : "";
      return;
    }
    if (Math.hypot(e.clientX - press.x, e.clientY - press.y) > 6) press.moved = true;
    if (!press.onCube || !press.moved) return;
    canvas.style.cursor = "grabbing";
    const point = view.tablePoint(e);
    if (!point) return;
    if (state.mode !== "dragging") { state.mode = "dragging"; view.newTrail(); say("Let go to run it."); }
    dragTo(place(point));
  });

  const release = (e) => {
    if (!press) return;
    const { moved, onCube } = press;
    press = null;
    view.controls.enabled = true;
    canvas.style.cursor = "";
    if (state.mode === "dragging") { $("hint").hidden = true; start(); return; }
    if (moved || onCube || e.type === "pointercancel") return;
    const point = view.tablePoint(e);
    if (point) { $("hint").hidden = true; start(place(point)); }
  };
  canvas.addEventListener("pointerup", release);
  canvas.addEventListener("pointercancel", release);
  // Let a finger scroll the page unless it starts on the cube
  canvas.addEventListener("touchstart", (e) => {
    if (e.touches.length === 1 && view.hitsCube(e.touches[0])) e.preventDefault();
  }, { passive: false });

  if (matchMedia("(pointer: coarse)").matches) $("hint").textContent = "Tap the table to put the cube somewhere else.";

  // ---------- go ----------

  sim.reset(state.cube);
  view.pose(sim.frames(), sim.cube);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) say("Ready. Pick a spot on the table.");
  else start();

  let last = performance.now();
  (function frame(now) {
    advance(Math.min(0.05, Math.max(0, (now - last) / 1000)));
    last = now;
    view.render();
    requestAnimationFrame(frame);
  })(last);
}

// ---------- 3D view ----------

async function buildView(robot) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;

  const scene = new THREE.Scene();
  const world = new THREE.Group(); // robot coordinates: z is up
  world.rotation.x = -Math.PI / 2;
  scene.add(world);

  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 20);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.target.set(0.5, 0.17, 0);
  controls.enablePan = false;
  controls.enableZoom = false; // the wheel scrolls the page
  controls.minPolarAngle = 0.35;
  controls.maxPolarAngle = 1.42;
  controls.touches.ONE = null;
  controls.touches.TWO = THREE.TOUCH.DOLLY_ROTATE;
  canvas.style.touchAction = "pan-y";

  const hemi = new THREE.HemisphereLight(0xffffff, 0x9a9a92, 1.55);
  const sun = new THREE.DirectionalLight(0xffffff, 1.9);
  sun.position.set(1.4, 2.4, 1.2);
  sun.target.position.set(0.5, 0, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.radius = 5;
  sun.shadow.normalBias = 0.01;
  Object.assign(sun.shadow.camera, { left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: 0.5, far: 5 });
  scene.add(hemi, sun, sun.target);

  const mat = {
    arm: new THREE.MeshStandardMaterial({ roughness: 0.55 }),
    dark: new THREE.MeshStandardMaterial({ roughness: 0.6 }),
    table: new THREE.MeshStandardMaterial({ roughness: 0.95 }),
    cube: new THREE.MeshStandardMaterial({ roughness: 0.6 }),
    zone: new THREE.LineDashedMaterial({ dashSize: 0.012, gapSize: 0.009 }),
    ghost: new THREE.LineBasicMaterial(),
    trail: new THREE.LineBasicMaterial({ transparent: true }),
    oldTrail: new THREE.LineBasicMaterial({ transparent: true, opacity: 0.28 }),
  };
  function paint() {
    const css = getComputedStyle(document.documentElement);
    const color = (name) => css.getPropertyValue(name).trim();
    mat.arm.color.set(color("--arm"));
    mat.dark.color.set(color("--arm-dark"));
    mat.table.color.set(color("--table"));
    mat.cube.color.set(color("--mark"));
    for (const m of [mat.zone, mat.oldTrail]) m.color.set(color("--muted"));
    for (const m of [mat.ghost, mat.trail]) m.color.set(color("--ink"));
  }
  paint();
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);

  // Table
  const table = new THREE.Mesh(new THREE.BoxGeometry(TABLE.x[1] - TABLE.x[0], TABLE.y[1] - TABLE.y[0], 0.03), mat.table);
  table.position.set((TABLE.x[0] + TABLE.x[1]) / 2, 0, -0.0155);
  table.receiveShadow = true;
  world.add(table);

  const [x0, y0] = robot.spawnLow, [x1, y1] = robot.spawnHigh;
  const flat = (points) => new THREE.BufferGeometry().setFromPoints(points.map(([x, y]) => new THREE.Vector3(x, y, 0.0015)));
  const zone = new THREE.Line(flat([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]), mat.zone);
  zone.computeLineDistances();
  world.add(zone);

  // Arm: one group per link, posed from the simulator every frame
  const loader = new THREE.STLLoader();
  const meshes = new Map();
  const names = [robot.base, ...robot.links].flatMap((l) => l.visuals.map((v) => v.mesh)).filter(Boolean);
  await Promise.all([...new Set(names)].map(async (name) => meshes.set(name, THREE.toCreasedNormals(await loader.loadAsync(`meshes/${name}`), 0.6))));

  const pose = (object, { p, q }) => { object.position.set(...p); object.quaternion.set(...q); };
  const buildLink = (link, material) => {
    const group = new THREE.Group();
    for (const v of link.visuals) {
      const mesh = new THREE.Mesh(v.mesh ? meshes.get(v.mesh) : new THREE.BoxGeometry(...v.box), material);
      pose(mesh, { p: v.pos, q: v.quat });
      mesh.castShadow = mesh.receiveShadow = true;
      group.add(mesh);
    }
    world.add(group);
    return group;
  };
  buildLink(robot.base, mat.dark);
  const links = robot.links.map((link, i) => buildLink(link, i < 6 ? mat.arm : mat.dark));

  const size = robot.cubeHalf * 2;
  const cube = new THREE.Mesh(new THREE.BoxGeometry(size, size, size), mat.cube);
  cube.castShadow = cube.receiveShadow = true;
  world.add(cube);

  // Outline of the cube where the camera reports it
  const ghost = new THREE.LineSegments(new THREE.EdgesGeometry(cube.geometry), mat.ghost);
  ghost.visible = false;
  world.add(ghost);
  let ghostShift = null;

  // Paths of the hand: the current one, plus the last few faded
  const trails = [];
  const newTrail = () => {
    trails.forEach((t) => { t.material = mat.oldTrail; });
    while (trails.length > 5) { const t = trails.shift(); world.remove(t); t.geometry.dispose(); }
    const line = new THREE.Line(new THREE.BufferGeometry(), mat.trail);
    line.userData.points = [];
    line.frustumCulled = false;
    trails.push(line);
    world.add(line);
  };

  const place = (tag, x, y, z, dx = 0, dy = 0) => {
    const v = world.localToWorld(new THREE.Vector3(x, y, z)).project(camera);
    const w = stage.clientWidth;
    const px = Math.min(w - tag.offsetWidth - 8, Math.max(8, ((v.x + 1) / 2) * w + dx));
    tag.style.transform = `translate(${px}px, ${((1 - v.y) / 2) * stage.clientHeight + dy}px)`;
  };

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Keep the whole table in frame on narrow screens
    const direction = camera.position.clone().sub(controls.target);
    if (direction.lengthSq() < 0.01) direction.set(0.95, 0.72, 1);
    const distance = 2.75 * Math.max(1, 1.15 / camera.aspect);
    camera.position.copy(controls.target).addScaledVector(direction.normalize(), distance);
    camera.updateProjectionMatrix();
    controls.update();
  }
  camera.position.copy(controls.target);
  resize();
  new ResizeObserver(resize).observe(stage);

  const ray = new THREE.Raycaster();
  const aim = (e) => {
    const box = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(
      ((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), camera);
  };
  const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  // A bigger invisible target, so the cube is easy to grab with a finger
  const handle = new THREE.Mesh(new THREE.SphereGeometry(0.05), new THREE.MeshBasicMaterial({ visible: false }));
  cube.add(handle);

  return {
    controls,
    pose(frames, cubeFrame) {
      frames.forEach((f, i) => pose(links[i], f));
      pose(cube, cubeFrame);
      if (ghostShift) {
        const { p, q } = cubeFrame;
        pose(ghost, { p: [p[0] + ghostShift[0], p[1] + ghostShift[1], p[2]], q });
      }
    },
    showGhost(shift) {
      ghostShift = shift;
      ghost.visible = !!shift;
      $("ghost-tag").hidden = !shift;
      $("zone-tag").hidden = !!shift; // the two labels would overlap
    },
    newTrail,
    extendTrail(point) {
      const line = trails.at(-1);
      line.userData.points.push(new THREE.Vector3(...point));
      line.geometry.dispose();
      line.geometry = new THREE.BufferGeometry().setFromPoints(line.userData.points);
    },
    // Table directions that look like "right" and "away" on screen
    screenAxes() {
      const away = camera.getWorldDirection(new THREE.Vector3()).setY(0).normalize();
      return { forward: [away.x, -away.z], right: [-away.z, -away.x] };
    },
    hitsCube(e) { aim(e); return ray.intersectObject(handle).length > 0; },
    tablePoint(e) {
      aim(e);
      const hit = ray.ray.intersectPlane(ground, new THREE.Vector3());
      if (!hit) return null;
      const x = hit.x, y = -hit.z;
      const on = x > TABLE.x[0] && x < TABLE.x[1] && y > TABLE.y[0] && y < TABLE.y[1];
      return on || !e.type?.includes("up") ? [x, y] : null;
    },
    render() {
      controls.update();
      renderer.render(scene, camera);
      place($("zone-tag"), x1 + 0.012, y1, 0);
      if (ghostShift) place($("ghost-tag"), ghost.position.x, ghost.position.y, 0, 24, 8);
    },
  };
}
