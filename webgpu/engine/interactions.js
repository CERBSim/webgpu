// Interactions — GUI controls that update uniform buffers and trigger compute/render

// Fixed order of the top-level panel folders; others follow in creation order.
const FOLDER_ORDER = ['Function', 'Time', 'Colormap', 'Display', 'Clipping', 'View', 'Settings'];

function _folderRank(title) {
  const i = FOLDER_ORDER.indexOf(title);
  return i < 0 ? FOLDER_ORDER.length : i;
}

/**
 * Get an existing folder by title, or create it. `title` may be a path
 * ('Display/Isolines') of nested folders.
 */
function getOrCreateFolder(pane, title, { open = false } = {}) {
  const parts = title.split('/');
  let parent = pane;
  parts.forEach((part, depth) => {
    const leaf = depth === parts.length - 1;
    let folder = parent.children.find((f) => f.title === part && typeof f.addBinding === 'function');
    if (!folder) {
      const params = { title: part, expanded: leaf && open };
      if (depth === 0) {
        const rank = _folderRank(part);
        params.index = parent.children.filter((f) => _folderRank(f.title) <= rank).length;
      }
      folder = parent.addFolder(params);
    }
    parent = folder;
  });
  return parent;
}

// ---------------------------------------------------------------------------
// Interaction handlers
// ---------------------------------------------------------------------------

const interactionHandlers = {};

// --- Time Animation ---
// config: { frames: [frame_buf_id_for_target_0, frame_buf_id_for_target_1, ...] }
// buffer_id: the live GPU buffer to overwrite when the slider moves.
// On change, copies the selected frame's bytes into the GPU buffer.

interactionHandlers.time_animation = function (engine, interaction, gui) {
  const cfg = interaction.config;
  const targets = cfg.targets || [
    { buffer_id: interaction.buffer_id, frames: cfg.frames || [] },
  ];
  const nFrames = targets.length > 0 ? targets[0].frames.length : 0;
  if (nFrames === 0) return;

  const state = {
    time: Math.max(0, Math.min(nFrames - 1, cfg.t || 0)),
    animate: !!cfg.animate,
    speed: cfg.speed ?? 2,
    interpolate: !!cfg.interpolate,
    loop: cfg.loop !== false,
  };

  const floats = new Map();  // frame id -> Float32Array copy (for blending)
  function frameFloats(id) {
    let f = floats.get(id);
    if (!f) {
      const data = engine.frameBuffers.get(id);
      const u8 = data instanceof ArrayBuffer
        ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
      f = new Float32Array(u8.byteLength / 4);
      new Uint8Array(f.buffer).set(u8);
      floats.set(id, f);
    }
    return f;
  }

  function applyFrame() {
    const t = Math.max(0, Math.min(nFrames - 1, state.time));
    const i = Math.floor(t);
    const frac = state.interpolate && i + 1 < nFrames ? t - i : 0;
    for (const tgt of targets) {
      const buf = engine.buffers.get(tgt.buffer_id);
      if (!buf) continue;
      let data;
      if (frac > 1e-6) {
        const a = frameFloats(tgt.frames[i]), b = frameFloats(tgt.frames[i + 1]);
        data = new Float32Array(a.length);
        for (let k = 0; k < a.length; k++) data[k] = a[k] + (b[k] - a[k]) * frac;
      } else {
        data = engine.frameBuffers.get(tgt.frames[i]);
      }
      if (!data) continue;
      engine.device.queue.writeBuffer(buf, 0, data);
      // compute passes reading the data (clipping, vectors) re-run
      if (engine.computeDAG) engine.computeDAG.markDirty(tgt.buffer_id);
    }
    engine.render();
  }

  let ticking = false;
  const folder = getOrCreateFolder(gui, cfg.label || 'Time', { open: !!cfg.open });
  const frameCtl = folder.addBinding(state, 'time', { label: 'Frame', min: 0, max: nFrames - 1, step: 0.01 })
    .on('change', () => { if (!ticking) applyFrame(); });

  let raf = null, last = 0;
  function tick(now) {
    if (!state.animate) { raf = null; return; }
    state.time += (now - last) / 1000 * state.speed;
    last = now;
    // without interpolation the last frame is shown for a full frame duration too
    const end = state.interpolate ? nFrames - 1 : nFrames;
    if (state.time >= end) {
      if (state.loop) state.time = state.time % end;
      else { state.time = nFrames - 1; state.animate = false; updatePlay(); }
    }
    ticking = true;
    frameCtl.refresh();
    ticking = false;
    applyFrame();
    raf = requestAnimationFrame(tick);
  }
  function startLoop() {
    if (raf == null && state.animate) {
      last = performance.now();
      raf = requestAnimationFrame(tick);
    }
  }

  const playBtn = folder.addButton({ title: 'Play', index: 0 });
  function updatePlay() { playBtn.title = state.animate ? 'Pause' : 'Play'; }
  playBtn.on('click', () => {
    state.animate = !state.animate;
    // restart from the beginning after a run without loop ended on the last frame
    if (state.animate && !state.loop && state.time >= nFrames - 1) state.time = 0;
    updatePlay();
    startLoop();
  });
  updatePlay();
  const ctls = [frameCtl,
    folder.addBinding(state, 'speed', { label: 'Speed', min: 0.1, max: 20, step: 0.1 }),
    folder.addBinding(state, 'interpolate', { label: 'Interpolate' }).on('change', applyFrame),
    folder.addBinding(state, 'loop', { label: 'Loop' })];

  const initial = { ...state };
  function load(s) {
    for (const k of Object.keys(initial)) if (k in s) state[k] = s[k];
    ticking = true;
    for (const c of ctls) c.refresh();
    ticking = false;
    updatePlay();
    applyFrame();
    startLoop();
  }
  _registerPanelState(engine, {
    key: 'time:' + (cfg.label || 'Time'),
    save: () => ({ ...state }),
    load,
    reset: () => load(initial),
    settings(put) {
      if (!cfg.settings) return;
      for (const k of ['animate', 'speed', 'interpolate', 'loop'])
        if (state[k] !== initial[k]) put([cfg.settings, k], state[k]);
      if (state.time !== initial.time) put([cfg.settings, 't'], Math.round(state.time * 100) / 100);
    },
  });

  // Apply the initial frame so the canvas matches `t` on load.
  applyFrame();
  startLoop();
};

// --- Generic GUI ---
// config: {
//   label: string,
//   vars: { name: defaultValue, ... },
//   controls: [{kind, var, name, visible_if?, ...kindOpts}],
//     kind: 'checkbox'|'slider'|'number'|'dropdown'|'button'|'buttons'|'interval'|'point3d'|'color'|'monitor'
//   visible_if?: string,    // JS expr over vars; hides the folder if falsy
//   writes: [{
//     targets: [{buffer_id, offset, dtype: 'f32'|'u32'|'i32'} | {var}],
//     expr?: string,        // JS expr over vars + t (seconds since loop start) + engine
//                           // May return a TypedArray/ArrayBuffer for bulk writes.
//     value?: any,          // constant (used if expr absent)
//     when?: string,        // JS expr; if falsy, skip
//     trigger?: string,     // var name or '*' (any); one-shot on change
//   }, ...]
// }
//
// Per-frame writes (no `trigger`) run inside a requestAnimationFrame loop
// while at least one of them has a truthy `when`. Trigger writes fire once
// whenever the named var changes, via the GUI or a `{var}` target.

interactionHandlers.gui = function (engine, interaction, gui) {
  const cfg = interaction.config;
  const vars = structuredClone(cfg.vars || {});
  const controls = cfg.controls || [];
  const writes = cfg.writes || [];

  function compile(expr) {
    if (expr == null) return null;
    const keys = Object.keys(vars);
    const decl = keys.length
      ? `const {${keys.join(',')}} = __v;`
      : '';
    return new Function('__v', 't', 'engine', `${decl} return (${expr});`);
  }

  const compiled = writes.map(w => ({
    targets: w.targets || [],
    exprFn: compile(w.expr),
    whenFn: compile(w.when),
    value: w.value,
    trigger: w.trigger,
    init: !!w.init,
  }));

  function dtypeArray(dtype, v) {
    if (dtype === 'u32') return new Uint32Array([v]);
    if (dtype === 'i32') return new Int32Array([v]);
    return new Float32Array([v]);
  }

  // Returns the names of vars set by `{var}` targets.
  function executeWrite(w, t) {
    const changed = [];
    if (w.whenFn && !w.whenFn(vars, t, engine)) return changed;
    const v = w.exprFn ? w.exprFn(vars, t, engine) : w.value;
    if (v == null) return changed;
    for (const tgt of w.targets) {
      if (tgt.folder !== undefined && tgt.folder !== cfg.label) {
        const folder = engine.guiFolders && engine.guiFolders[tgt.folder];
        if (folder) folder.set({ [tgt.var]: v });
        continue;
      }
      if (tgt.var !== undefined) {
        vars[tgt.var] = (typeof v === 'object') ? structuredClone(v) : v;
        changed.push(tgt.var);
        continue;
      }
      if (tgt.dtype === 'pass_enable') {
        const pass = engine.renderPassObjects.find(p => p.id === tgt.buffer_id);
        if (pass) pass.enabled = !!v;
        continue;
      }
      if (tgt.dtype === 'instance_count' || tgt.dtype === 'vertex_count') {
        const pass = engine.renderPassObjects.find(p => p.id === tgt.buffer_id);
        if (pass) pass[tgt.dtype === 'vertex_count' ? 'vertexCount' : 'instanceCount'] = v;
        continue;
      }
      if (tgt.texture_id !== undefined) {
        const tex = engine.textures.get(tgt.texture_id);
        if (tex) engine.device.queue.writeTexture({ texture: tex }, v, { bytesPerRow: 4 * tgt.width }, [tgt.width, tgt.height]);
        continue;
      }
      const buf = engine.buffers.get(tgt.buffer_id);
      if (!buf) continue;
      // If the expr returned a typed array or ArrayBuffer, write it directly.
      const data = (v.buffer instanceof ArrayBuffer || v instanceof ArrayBuffer)
        ? v : dtypeArray(tgt.dtype || 'f32', v);
      engine.device.queue.writeBuffer(buf, tgt.offset || 0, data);
      // Mark the buffer dirty so compute passes that depend on it re-run.
      if (engine.computeDAG) engine.computeDAG.markDirty(tgt.buffer_id);
    }
    return changed;
  }

  const perFrame = compiled.filter(w => !w.trigger);
  const triggers = compiled.filter(w => w.trigger);

  const bindings = new Map();  // var -> [binding api]
  const visibility = [];       // [{api, fn}]
  let refreshing = false;

  function refreshVars(names) {
    refreshing = true;
    try {
      for (const name of names) {
        for (const api of bindings.get(name) || []) api.refresh();
      }
    } finally {
      refreshing = false;
    }
  }

  function updateVisibility() {
    for (const { api, fn } of visibility) api.hidden = !fn(vars, 0);
  }

  let raf = null;
  let t0 = 0;

  function needsLoop() {
    for (const w of perFrame) {
      if (!w.whenFn || w.whenFn(vars, 0)) return true;
    }
    return false;
  }

  function loop(now) {
    const t = (now - t0) / 1000;
    const seen = new Set();
    for (const w of perFrame) {
      for (const name of executeWrite(w, t)) runTriggers(name, seen);
    }
    afterChange(seen);
    engine.render();
    raf = needsLoop() ? requestAnimationFrame(loop) : null;
  }

  function ensureLoop() {
    if (raf == null && needsLoop()) {
      t0 = performance.now();
      raf = requestAnimationFrame(loop);
    }
  }

  // `seen` stops cycles between writes that set each other's vars.
  function runTriggers(varName, seen) {
    if (seen.has(varName)) return;
    seen.add(varName);
    for (const w of triggers) {
      if (w.trigger === '*' || w.trigger === varName) {
        for (const name of executeWrite(w, 0)) runTriggers(name, seen);
      }
    }
  }

  function afterChange(names) {
    if (names.size) refreshVars(names);
    if (visibility.length) updateVisibility();
  }

  function onVarChange(varName) {
    if (refreshing) return;
    const seen = new Set();
    runTriggers(varName, seen);
    seen.delete(varName);
    afterChange(seen);
    if (triggers.length) engine.render();
    ensureLoop();
  }

  const container = getOrCreateFolder(gui, cfg.label || 'Controls', { open: !!cfg.open });
  if (cfg.visible_if) visibility.push({ api: container, fn: compile(cfg.visible_if) });

  for (const c of controls) {
    const label = c.name || c.var;
    let api;
    if (c.kind === 'separator') {
      container.addBlade({ view: 'separator' });
      continue;
    } else if (c.kind === 'buttons') {
      // row of buttons; the var is set to the clicked index (triggers also on repeated clicks)
      vars[c.var] = Number(vars[c.var] ?? -1);
      api = container.addBlade({ view: 'buttongrid', size: [c.options.length, 1], label: label,
        cells: (x) => ({ title: c.options[x] }) });
      api.on('click', (ev) => {
        vars[c.var] = ev.index[0];
        onVarChange(c.var);
      });
    } else if (c.kind === 'button') {
      vars[c.var] = Number(vars[c.var] ?? 0);
      api = container.addButton({ title: label });
      api.on('click', () => {
        vars[c.var] += 1;
        onVarChange(c.var);
      });
    } else {
      let params;
      if (c.kind === 'checkbox') {
        vars[c.var] = !!vars[c.var];
        params = { label };
      } else if (c.kind === 'slider') {
        vars[c.var] = Number(vars[c.var] ?? c.min);
        params = { label, min: c.min, max: c.max, step: c.step || 0.01 };
      } else if (c.kind === 'number') {
        // unbounded text field; no step, Tweakpane would round typed values to it
        vars[c.var] = Number(vars[c.var] ?? 0);
        params = { label, format: (v) => String(Number(Number(v).toPrecision(6))) };
        if (c.step) params.keyScale = params.pointerScale = c.step;
      } else if (c.kind === 'dropdown') {
        params = { label, options: c.options };
      } else if (c.kind === 'interval') {
        vars[c.var] = vars[c.var] ?? { min: c.min, max: c.max };
        params = { label, min: c.min, max: c.max, step: c.step || 0.01 };
      } else if (c.kind === 'point3d') {
        vars[c.var] = vars[c.var] ?? { x: 0, y: 0, z: 0 };
        const axis = c.axis || {};
        params = { label, x: axis, y: axis, z: axis };
      } else if (c.kind === 'color') {
        vars[c.var] = vars[c.var] ?? { r: 1, g: 1, b: 1 };
        params = { label, color: { type: 'float' } };
      } else if (c.kind === 'monitor') {
        params = { label, readonly: true, interval: 0 };
        if (c.digits != null) params.format = (v) => Number(v).toFixed(c.digits);
      } else {
        console.warn('Unknown control kind:', c.kind);
        continue;
      }
      api = container.addBinding(vars, c.var, params);
      if (c.kind !== 'monitor') api.on('change', () => {
        // `clears`: a manual edit switches that checkbox var off (e.g. autoscale)
        if (!refreshing && c.clears && vars[c.clears]) {
          vars[c.clears] = false;
          refreshVars([c.clears]);
        }
        onVarChange(c.var);
      });
      if (!bindings.has(c.var)) bindings.set(c.var, []);
      bindings.get(c.var).push(api);
    }
    if (c.visible_if) visibility.push({ api, fn: compile(c.visible_if) });
  }
  updateVisibility();
  for (const w of compiled) if (w.init) executeWrite(w, 0);
  ensureLoop();  // per-frame writes active from the start (e.g. animation on)

  // lets the engine (e.g. ctrl gestures on the clipping plane) set vars like the panel does
  const api = (engine.guiFolders ??= {})[cfg.label] = {
    vars,
    set(updates) {
      Object.assign(vars, updates);
      const seen = new Set();
      for (const name of Object.keys(updates)) runTriggers(name, seen);
      for (const name of Object.keys(updates)) seen.add(name);
      afterChange(seen);
      engine.render();
      ensureLoop();
    },
  };

  // Settings folder: only vars of value controls are state (buttons count clicks)
  const stateVars = controls.filter(c => _VALUE_KINDS.has(c.kind)).map(c => c.var);
  const pick = (src) => Object.fromEntries(
    stateVars.filter(k => k in src).map(k => [k, structuredClone(src[k])]));
  const initial = pick(vars);
  const settingFns = controls.filter(c => c.setting).map(c => ({
    path: c.setting,
    fn: c.setting_expr ? compile(c.setting_expr) : (v) => _settingValue(v[c.var]),
  }));
  for (const s of settingFns) s.initial = s.fn(vars, 0, engine);
  _registerPanelState(engine, {
    key: 'gui:' + cfg.label,
    save: () => pick(vars),
    load: (s) => api.set(pick(s)),
    reset: () => api.set(structuredClone(initial)),
    // only changed controls override the Draw settings
    settings(put) {
      for (const s of settingFns) {
        const v = s.fn(vars, 0, engine);
        if (!_deepEqual(v, s.initial)) put(s.path, v);
      }
    },
  });
};

// --- Settings ---
// config: { label, base: Draw settings (non-default), defaults: all settings,
//           center?, radius?: camera framing of the bounding box }
// "Copy as Python" puts `settings={...}` reproducing the view on the clipboard.

const _VALUE_KINDS = new Set(['checkbox', 'slider', 'number', 'dropdown', 'interval', 'point3d', 'color']);

function _registerPanelState(engine, state) {
  (engine.panelStates ??= []).push(state);
}

function _settingValue(v) {
  if (v == null || typeof v !== 'object') return v;
  if ('x' in v) return [v.x, v.y, v.z];
  // the color picker stores 8 bit
  if ('r' in v) return ('a' in v ? [v.r, v.g, v.b, v.a] : [v.r, v.g, v.b]).map(x => Math.round(x * 1000) / 1000);
  if ('min' in v) return [v.min, v.max];
  return v;
}

function _deepEqual(a, b) {
  if (typeof a === 'number' && typeof b === 'number')
    return Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));
  if (a === b) return true;
  if (a == null || b == null || typeof a !== 'object' || typeof b !== 'object') return false;
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every(k => _deepEqual(a[k], b[k]));
}

function _pyRepr(v) {
  if (v == null) return 'None';
  if (v === true) return 'True';
  if (v === false) return 'False';
  if (typeof v === 'number') return String(Number(v.toPrecision(6)));
  if (typeof v === 'string') return JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(_pyRepr).join(', ') + ']';
  return '{' + Object.entries(v).map(([k, x]) => `${JSON.stringify(k)}: ${_pyRepr(x)}`).join(', ') + '}';
}

/** CameraSettings reproducing transform `t`: M = move(d) * R / radius * translate(-center). */
function _cameraSettings(t, center0, radius0) {
  const m = t._mat;
  const s = Math.hypot(m[0], m[4], m[8]);
  const r = (i, j) => m[i * 4 + j] / s;
  // R = Rx(a) Ry(b) Rz(c), CameraSettings euler order "XYZ"
  const b = Math.asin(Math.max(-1, Math.min(1, r(0, 2))));
  let a, c;
  if (Math.abs(r(0, 2)) < 0.9999999) {
    a = Math.atan2(-r(1, 2), r(2, 2));
    c = Math.atan2(-r(0, 1), r(0, 0));
  } else {
    a = Math.atan2(r(2, 1), r(1, 1));
    c = 0;
  }
  const cam = { euler_angles: [a, b, c].map(x => x / DEG2RAD) };
  const center = t._center;
  if (center0 == null || Math.hypot(...center.map((x, i) => x - center0[i])) > 1e-6 * radius0)
    cam.center = [...center];
  if (radius0 == null || Math.abs(1 / s - radius0) > 1e-6 * radius0) cam.radius = 1 / s;
  const d = t.mapPoint(center).map(x => Math.abs(x) < 1e-9 ? 0 : x);
  if (Math.hypot(...d) > 1e-6) cam.transformations = [{ type: 'move', dir: d, dist: 1 }];
  return cam;
}

async function _copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  }
}

interactionHandlers.settings = function (engine, interaction, gui) {
  const cfg = interaction.config;
  const t0 = engine.camera.transform;
  const snapshot = { mat: new Float64Array(t0._mat), center: [...t0._center] };
  // the toolbar's reset view is the Draw camera also after a panel rebuild
  const initialCamera = () => engine.toolbar?._initial ?? snapshot;

  function setCamera(c) {
    const t = engine.camera.transform;
    t._mat = Float64Array.from(c.mat);
    t._center = [...c.center];
    engine.camera._notify();
    engine._notifyCameraChanged?.(true, true);
  }

  function settings() {
    const out = structuredClone(cfg.base || {});
    const put = (path, v) => {
      if (v === undefined) return;
      const keys = Array.isArray(path) ? path : path.split('.');
      let o = out;
      for (const k of keys.slice(0, -1)) o = (o[k] ??= {});
      if (v === null) delete o[keys[keys.length - 1]];
      else o[keys[keys.length - 1]] = v;
    };
    for (const s of engine.panelStates || []) s.settings?.(put);
    const t = engine.camera.transform, init = initialCamera();
    if (!_deepEqual(Array.from(t._mat), Array.from(init.mat)) || !_deepEqual(t._center, init.center)) {
      const cam = (out.camera ??= {});
      for (const k of ['euler_angles', 'transformations', 'center', 'radius']) delete cam[k];
      Object.assign(cam, _cameraSettings(t, cfg.center, cfg.radius));
    }
    const defaults = cfg.defaults || {};
    for (const [section, values] of Object.entries(out)) {
      for (const k of Object.keys(values))
        if (_deepEqual(values[k], (defaults[section] || {})[k])) delete values[k];
      if (!Object.keys(values).length) delete out[section];
    }
    return out;
  }
  engine.settingsDict = settings;
  engine.settingsPython = () => {
    const lines = Object.entries(settings()).map(([k, v]) => `    ${JSON.stringify(k)}: ${_pyRepr(v)},`);
    return lines.length ? `settings={\n${lines.join('\n')}\n}` : 'settings={}';
  };

  const storageKey = () => 'webgpu-panel:' + (engine.panelStates || [])
    .map(s => s.key + '=' + Object.keys(s.save()).join(',')).join('|');
  function save() {
    const t = engine.camera.transform;
    const states = Object.fromEntries((engine.panelStates || []).map(s => [s.key, s.save()]));
    const camera = { mat: Array.from(t._mat), center: [...t._center] };
    try { localStorage.setItem(storageKey(), JSON.stringify({ states, camera })); }
    catch (e) { console.warn('[settings] save failed:', e); }
  }
  function load() {
    let data = null;
    try { data = JSON.parse(localStorage.getItem(storageKey())); }
    catch (e) { console.warn('[settings] load failed:', e); }
    if (!data) return false;
    for (const s of engine.panelStates || []) if (s.key in data.states) s.load(data.states[s.key]);
    setCamera(data.camera);
    return true;
  }
  function reset() {
    for (const s of engine.panelStates || []) s.reset();
    setCamera(initialCamera());
  }
  engine.panelSettings = { save, load, reset };

  const folder = getOrCreateFolder(gui, cfg.label || 'Settings');
  const copy = folder.addButton({ title: 'Copy as Python' });
  let timer = null;
  function flash(btn, title, text) {
    btn.title = text;
    clearTimeout(timer);
    timer = setTimeout(() => { btn.title = title; }, 1500);
  }
  copy.on('click', async () => {
    const text = engine.settingsPython();
    const ok = await _copyText(text);
    if (!ok) console.log(text);
    flash(copy, 'Copy as Python', ok ? 'Copied' : 'Copy failed (see console)');
  });
  const actions = ['Save', 'Load', 'Reset'];
  folder.addBlade({ view: 'buttongrid', size: [actions.length, 1], cells: (x) => ({ title: actions[x] }) })
    .on('click', (ev) => {
      const i = ev.index[0];
      if (i === 0) { save(); flash(copy, 'Copy as Python', 'Saved'); }
      else if (i === 1) { if (!load()) flash(copy, 'Copy as Python', 'Nothing saved'); }
      else reset();
    });
};

// ---------------------------------------------------------------------------

class Interactions {
  constructor(engine, guiContainer) {
    this.engine = engine;
    this.guiContainer = guiContainer;
    this.gui = null;
  }

  async setup(interactions) {
    // Unchanged interactions keep the current panel and its control values.
    const key = JSON.stringify(interactions || []);
    if (this.gui && key === this._key) return;
    const expanded = this._expandedState();
    this.dispose();
    this.engine.guiFolders = {};
    this.engine.panelStates = [];
    if (!interactions || interactions.length === 0) return;
    this._key = key;

    this.gui = new Tweakpane.Pane({
      container: this.guiContainer || undefined,
      title: 'Controls',
      expanded: false,
    });
    this.gui.registerPlugin(TweakpaneEssentials);
    this.gui.element.style.width = '256px';

    for (const interaction of interactions) {
      const handler = interactionHandlers[interaction.type];
      if (handler) {
        handler(this.engine, interaction, this.gui);
      } else {
        console.warn('Unknown interaction type:', interaction.type);
      }
    }
    if (expanded) {
      this.gui.expanded = expanded.root;
      for (const f of this.gui.children) {
        if (f.title in expanded.folders) f.expanded = expanded.folders[f.title];
      }
    }
  }

  _expandedState() {
    if (!this.gui) return null;
    const folders = {};
    for (const f of this.gui.children) {
      if (f.title !== undefined && f.expanded !== undefined) folders[f.title] = f.expanded;
    }
    return { root: this.gui.expanded, folders };
  }

  dispose() {
    if (this.gui) {
      this.gui.dispose();
      this.gui = null;
    }
    this._key = null;
  }
}

export { Interactions };
