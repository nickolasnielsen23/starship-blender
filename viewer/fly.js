// First-person flying, walking and running for the viewer. F, G or T, or their buttons, start them; the same key or Esc goes back to orbiting.
// Mouse and keyboard, a gamepad, or two thumbs on a touch screen.
import * as THREE from "three";
import { makeRunner } from "./run.js";
import { makeWalker } from "./walk.js";

// Right, up, forward
const KEYS = {
  KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyD: [1, 0, 0], KeyA: [-1, 0, 0],
  KeyE: [0, 1, 0], KeyQ: [0, -1, 0], Space: [0, 1, 0], ShiftLeft: [0, -1, 0], ShiftRight: [0, -1, 0],
  KeyC: [0, 0, 0],   // slides when running
};
const SHIFT = ["ShiftLeft", "ShiftRight"], DUCK = [...SHIFT, "KeyC"];
const FOV = 60, LOOK = 0.0022, TOUCH_LOOK = 0.005;   // degrees; radians per pixel of mouse or finger
const PAD_LOOK = 3.5, DEAD = 0.15;   // radians/s with the stick pushed all the way; how far a stick may be off centre at rest
const STICK = 45;     // pixels: how far the left thumb moves for full speed
const CLOSE = 0.05;   // nearest thing drawn when on foot (m), so a wall you stand against is not cut open
const SAVED = "starship-on-foot";   // in the browser's storage: { mouse, lens }
const RETRY = 250, GIVE_UP = 3000;   // ms: how often, and for how long, to ask again for a mouse the browser refused

// lens: { get, set } the vertical angle of a 16:9 picture, in degrees, and widen(by) for a passing change to it. floor(): the lowest camera height.
// pick(raycaster): the nearest visible hit. solids(): the visible meshes, to walk on. onChange(): called after a mode starts or stops.
export function makeFly({ camera, controls, dom, pick, solids, lens, floor, onChange }) {
  const walker = makeWalker(solids), runner = makeRunner(walker), FAR_NEAR = camera.near;
  const held = new Set(), velocity = new THREE.Vector3(), wish = new THREE.Vector3(), euler = new THREE.Euler(0, 0, 0, "YXZ");
  let mode = "", dragging = false, speed = 30, last = 0;   // mode: "fly", "walk", "run", or "" when orbiting
  let releasing = false, retryUntil = 0, retry = 0, raw = true;   // raw: ask for the mouse without the system's acceleration
  const fingers = new Map(), stick = { right: 0, ahead: 0 };   // fingers: pointer id -> { x, y, from: where it went down if it steers }
  let padJump = false;
  const settings = { mouse: 1, lens: FOV };   // times LOOK; degrees when running
  try {
    const saved = JSON.parse(localStorage.getItem(SAVED)) ?? {};
    for (const name in settings) if (Number.isFinite(saved[name])) settings[name] = saved[name];
  } catch { /* the browser keeps nothing: use the defaults */ }
  const onFoot = () => mode === "walk" || mode === "run";
  const forward = () => new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);

  // Distance to whatever is in the middle of the view
  function viewDistance() {
    const hit = pick(new THREE.Raycaster(camera.position, forward(), 1, 3000));
    return hit ? hit.distance : camera.position.distanceTo(controls.target);
  }

  // Drop the momentum OrbitControls keeps after a drag, so it cannot carry over into another view
  function settle() {
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
  }

  const locked = () => document.pointerLockElement === dom;

  // Hide the cursor and capture the mouse, so looking needs no dragging. If the browser refuses, dragging still works.
  function capture() {
    clearTimeout(retry);
    if (!mode || locked() || releasing) return;   // a release still under way captures again when it is done
    dom.requestPointerLock?.(raw ? { unadjustedMovement: true } : undefined)?.catch?.(e => {   // a refusal also fires pointerlockerror
      if (e.name !== "NotSupportedError" || !raw) return;
      raw = false;
      capture();
    });
  }

  // The browser lets go a moment later, and reports it with pointerlockchange
  function release() {
    clearTimeout(retry);
    if (!locked() || releasing) return;
    releasing = true;
    document.exitPointerLock();
  }

  // Leave the air for the ground, still looking at the same thing. Tried again every frame until the ground has loaded.
  function land() {
    const hit = pick(new THREE.Raycaster(camera.position, forward(), 1, 5000));
    if (!walker.land(camera.position, hit?.point ?? null)) return;
    if (hit && hit.point.distanceTo(camera.position) > 2) camera.lookAt(hit.point);
    euler.setFromQuaternion(camera.quaternion);
    euler.x = THREE.MathUtils.clamp(euler.x, -0.35, 0.35);   // keep the horizon in view
    euler.z = 0;
    runner.begin();
  }

  function setNear(near) {
    camera.near = near;
    camera.updateProjectionMatrix();
  }

  // touch: started with a finger, so there is no mouse to capture
  function start(next = "fly", touch = false) {
    if (mode === next) return;
    if (!mode) settle();
    const looking = onFoot() ? euler.clone() : null;
    mode = next;
    controls.enabled = false;
    letGo();
    lens.widen(0);
    setNear(onFoot() ? CLOSE : FAR_NEAR);
    if (onFoot()) {
      if (mode === "run") lens.set(settings.lens);
      else if (lens.get() < 40) lens.set(FOV);
    } else if (lens.get() < 40) {
      // The video's lens is a long telephoto. Widen it and move closer, so the subject stays the same size.
      const far = viewDistance();
      const near = far * Math.tan(THREE.MathUtils.degToRad(lens.get() / 2)) / Math.tan(THREE.MathUtils.degToRad(FOV / 2));
      camera.position.addScaledVector(forward(), far - near);
      lens.set(FOV);
    }
    euler.setFromQuaternion(camera.quaternion);
    euler.z = 0;
    if (onFoot()) {
      land();
      if (looking) euler.copy(looking);   // from walking to running or back: nothing to turn for
    }
    velocity.set(0, 0, 0);
    last = performance.now();
    document.activeElement?.blur();   // the keys now move you, so the clicked button must not keep the focus
    retryUntil = last + GIVE_UP;
    if (!touch) capture();
    onChange();
  }

  function stop() {
    if (!mode) return;
    mode = "";
    dragging = false;
    lens.widen(0);
    setNear(FAR_NEAR);
    letGo();
    release();
    controls.target.copy(camera.position).addScaledVector(forward(), viewDistance());   // orbit what you are looking at
    controls.enabled = true;
    onChange();
  }

  function letGo() {
    held.clear();
    fingers.clear();
    dragging = false;
    stick.right = stick.ahead = 0;
  }

  function turn(right, down) {   // radians
    euler.y -= right;
    euler.x = THREE.MathUtils.clamp(euler.x - down, -1.55, 1.55);
  }

  function look(e) {
    const finger = fingers.get(e.pointerId);
    if (finger?.from) {
      const dx = (e.clientX - finger.from.x) / STICK, dy = (e.clientY - finger.from.y) / STICK, far = Math.max(Math.hypot(dx, dy), 1);
      stick.right = dx / far;
      stick.ahead = -dy / far;
    } else if (finger) {
      turn((e.clientX - finger.x) * TOUCH_LOOK * settings.mouse, (e.clientY - finger.y) * TOUCH_LOOK * settings.mouse);
      finger.x = e.clientX;
      finger.y = e.clientY;
    } else if (mode && (dragging || locked())) turn(e.movementX * LOOK * settings.mouse, e.movementY * LOOK * settings.mouse);
  }

  function lift(e) {
    if (fingers.get(e.pointerId)?.from) stick.right = stick.ahead = 0;
    fingers.delete(e.pointerId);
    dragging = false;
  }

  function jump() { (mode === "run" ? runner : walker).jump(); }

  function press(code, down, again = false) {
    if (!down) held.delete(code);
    else if (mode) {
      held.add(code);
      if (onFoot() && code === "Space" && !again) jump();
    }
  }

  // Everything that is held or pushed now. right, up, ahead: -1 to 1. Also turns the view with a gamepad's right stick.
  function input(dt) {
    const sum = axis => [...held].reduce((n, k) => n + KEYS[k][axis], 0);
    const keys = {
      right: sum(0) + stick.right, up: sum(1), ahead: sum(2) + stick.ahead,
      jump: held.has("Space"), duck: DUCK.some(k => held.has(k)), fast: SHIFT.some(k => held.has(k)),
    };
    const pad = gamepad();
    if (pad) {
      const tilt = (x, y) => {
        const far = Math.hypot(x, y), by = far > DEAD ? Math.min((far - DEAD) / (1 - DEAD - 0.05), 1) / far : 0;
        return [x * by, y * by];
      };
      const [x, y] = tilt(pad.axes[0], pad.axes[1]), [lx, ly] = tilt(pad.axes[2], pad.axes[3]), most = PAD_LOOK * settings.mouse * dt * Math.hypot(lx, ly);
      turn(lx * most, 0.7 * ly * most);   // slow near the centre, for aiming at things
      const down = i => !!pad.buttons[i]?.pressed;
      keys.right += x;
      keys.ahead -= y;
      keys.up += down(0) - down(1);
      keys.jump ||= down(0);
      keys.duck ||= down(1) || down(6);
      keys.fast ||= down(1) || down(6);
      if (onFoot() && down(0) && !padJump) jump();
      padJump = down(0);
      if (down(9)) stop();
    }
    for (const axis of ["right", "up", "ahead"]) keys[axis] = THREE.MathUtils.clamp(keys[axis], -1, 1);
    return keys;
  }
  const gamepad = () => [...navigator.getGamepads?.() ?? []].find(p => p?.connected && p.mapping === "standard");

  addEventListener("keydown", e => {
    if (!mode || e.ctrlKey || e.metaKey || e.altKey || !KEYS[e.code]) return;
    press(e.code, true, e.repeat);
    e.preventDefault();
  });
  addEventListener("keyup", e => {
    press(e.code, false);
    if (mode && e.code === "Space") e.preventDefault();   // do not press the last clicked button
  });
  // The browser keeps Esc for itself while it holds the mouse, so releasing the mouse is what ends the flight
  document.addEventListener("pointerlockchange", () => {
    if (locked()) {
      if (mode) onChange();
      else release();
    } else if (releasing) {
      // Our own release, perhaps of an earlier flight: it must not end one that has started since
      releasing = false;
      capture();
    } else stop();
  });
  // Browsers refuse the mouse for about a second after Esc, so keep asking for a moment
  document.addEventListener("pointerlockerror", () => {
    clearTimeout(retry);
    if (mode && performance.now() < retryUntil) retry = setTimeout(capture, RETRY);
  });
  addEventListener("blur", letGo);
  dom.addEventListener("pointerdown", e => {
    if (!mode || locked()) return;
    dom.setPointerCapture(e.pointerId);
    if (e.pointerType === "touch") {   // the left thumb moves you, the right one looks around
      const at = { x: e.clientX, y: e.clientY }, steers = onFoot() && at.x < dom.clientWidth * 0.45 && ![...fingers.values()].some(f => f.from);
      fingers.set(e.pointerId, { ...at, from: steers ? at : null });
      return;
    }
    dragging = true;
    capture();
  });
  dom.addEventListener("pointerup", lift);
  dom.addEventListener("pointercancel", lift);
  dom.addEventListener("pointermove", look);
  dom.addEventListener("wheel", e => {
    if (!mode) return;
    e.preventDefault();
    if (onFoot()) return;
    // Browsers turn Shift+wheel into sideways scrolling, so read either direction
    speed = THREE.MathUtils.clamp(speed * ((e.deltaY || e.deltaX) < 0 ? 1.15 : 1 / 1.15), 2, 400);
  }, { passive: false });

  return {
    start,
    stop,
    settle,
    // The page stops calling update() when nothing happens. Call this first when it starts again, or the pause counts as flying time.
    resume() { last = performance.now(); },
    get mode() { return mode; },
    get locked() { return locked(); },
    get climbing() { return mode === "run" && runner.climbing; },
    get awake() { return !!mode && !!gamepad(); },   // a gamepad sends no events, so someone has to keep looking
    press,   // for buttons on the screen: a key's code, and whether it is down
    settings,
    // name: "mouse" or "lens"
    set(name, value) {
      settings[name] = value;
      if (name === "lens" && mode === "run") lens.set(value);
      try {
        localStorage.setItem(SAVED, JSON.stringify(settings));
      } catch { /* the browser keeps nothing: it holds until the page closes */ }
    },
    get speed() { return mode === "run" ? runner.speed : speed; },   // m/s: when flying, the one you set
    // Call once per frame. Returns true unless orbiting.
    update() {
      if (!mode) return false;
      const now = performance.now(), dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      if (onFoot() && !walker.landed) land();
      const keys = input(dt);
      if (!mode) return false;   // stopped with a gamepad's button
      camera.quaternion.setFromEuler(euler);
      wish.set(0, 0, 0);
      if (mode === "run") {
        if (walker.landed) runner.move(camera, keys, euler.y, dt, euler.x);
        lens.widen(runner.wider);
        controls.target.copy(camera.position).addScaledVector(forward(), 50);
        return true;
      }
      if (mode === "walk") {
        const ahead = new THREE.Vector3(-Math.sin(euler.y), 0, -Math.cos(euler.y));   // level, wherever you look
        const right = new THREE.Vector3(-ahead.z, 0, ahead.x);
        wish.addScaledVector(right, keys.right).addScaledVector(ahead, keys.ahead).clampLength(0, 1);
        wish.multiplyScalar(walker.speed(keys.fast));
        velocity.lerp(wish, 1 - Math.exp(-10 * dt));
        if (velocity.lengthSq() < 1e-6) velocity.set(0, 0, 0);
        if (walker.landed) walker.move(camera.position, velocity, dt);
        controls.target.copy(camera.position).addScaledVector(forward(), 50);
        if (walker.landed) walker.bob(camera, dt);
        return true;
      }
      wish.set(1, 0, 0).applyQuaternion(camera.quaternion).multiplyScalar(keys.right).addScaledVector(forward(), keys.ahead);
      wish.y += keys.up;
      wish.clampLength(0, 1).multiplyScalar(speed);
      velocity.lerp(wish, 1 - Math.exp(-10 * dt));   // ease in and out
      camera.position.addScaledVector(velocity, dt);
      camera.position.y = Math.max(camera.position.y, floor());
      controls.target.copy(camera.position).addScaledVector(forward(), 50);
      return true;
    },
  };
}
