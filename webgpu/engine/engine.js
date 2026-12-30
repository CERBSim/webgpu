// RenderEngine — core WebGPU renderer for exported scene blobs.
// Depends on: parseSceneBlob (format.js), Camera (camera.js),
//             ComputeDAG (compute.js), InputHandler (input.js)
// All are concatenated into the same scope by the Python loader — no imports.

const SAMPLE_COUNT = 4;
const LIGHT_CLEAR_COLOR = Object.freeze({ r: 1.0, g: 1.0, b: 1.0, a: 1.0 });
const DARK_CLEAR_COLOR  = Object.freeze({ r: 0.8078, g: 0.8392, b: 0.8667, a: 1.0 });
const LIGHT_CANVAS_BG = '#ffffff';
const DARK_CANVAS_BG  = '#ced6dd';

// Toolbar and panel (Tweakpane reads its --tp-* variables from any ancestor) follow the
// notebook theme: the engine puts wgpu-light / wgpu-dark on the canvas parent.
const _THEME_CSS = `
.wgpu-dark {
  --wgpu-button-bg: rgba(40, 41, 46, 0.75); --wgpu-button-fg: #e8e8ea;
  --wgpu-button-hover: rgba(70, 72, 80, 0.9); --wgpu-button-shadow: none;
  --wgpu-popup-bg: rgba(40, 41, 46, 0.85); --wgpu-page-bg: #ced6dd;
}
.wgpu-light {
  --wgpu-button-bg: rgba(250, 250, 252, 0.85); --wgpu-button-fg: #3a3c44;
  --wgpu-button-hover: rgba(222, 225, 232, 0.95); --wgpu-button-shadow: 0 0 0 1px rgba(0, 0, 0, 0.12);
  --wgpu-popup-bg: rgba(250, 250, 252, 0.92); --wgpu-page-bg: #fff;
  --tp-base-background-color: hsl(230, 5%, 94%);
  --tp-base-shadow-color: hsla(0, 0%, 0%, 0.15);
  --tp-button-background-color: hsl(230, 7%, 78%);
  --tp-button-background-color-active: hsl(230, 7%, 63%);
  --tp-button-background-color-focus: hsl(230, 7%, 68%);
  --tp-button-background-color-hover: hsl(230, 7%, 73%);
  --tp-button-foreground-color: hsl(230, 10%, 25%);
  --tp-container-background-color: hsla(230, 15%, 30%, 0.12);
  --tp-container-background-color-active: hsla(230, 15%, 30%, 0.24);
  --tp-container-background-color-focus: hsla(230, 15%, 30%, 0.20);
  --tp-container-background-color-hover: hsla(230, 15%, 30%, 0.16);
  --tp-container-foreground-color: hsl(230, 10%, 25%);
  --tp-groove-foreground-color: hsla(230, 15%, 30%, 0.12);
  --tp-input-background-color: hsla(230, 15%, 30%, 0.08);
  --tp-input-background-color-active: hsla(230, 15%, 30%, 0.20);
  --tp-input-background-color-focus: hsla(230, 15%, 30%, 0.16);
  --tp-input-background-color-hover: hsla(230, 15%, 30%, 0.12);
  --tp-input-foreground-color: hsl(230, 10%, 25%);
  --tp-label-foreground-color: hsla(230, 10%, 25%, 0.75);
  --tp-monitor-background-color: hsla(230, 15%, 30%, 0.08);
  --tp-monitor-foreground-color: hsla(230, 10%, 25%, 0.6);
}
`;
const LIGHT_LABEL_COLOR = Object.freeze([0.0, 0.0, 0.0]);
const DARK_LABEL_COLOR  = Object.freeze([0.9, 0.9, 0.9]);
const DEPTH_FORMAT = 'depth24plus';
// Object-id / pick texture format. Matches Python canvas.select_format. The
// select pass renders into a host-owned texture of this format (non-MSAA).
const SELECT_FORMAT = 'rgba32uint';
// Quiet time (ms) after the last camera change before the host gets a
// settled camera notification.
const CAMERA_SETTLE_MS = 300;

const PREMULTIPLIED_BLEND = {
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

const STRAIGHT_ALPHA_BLEND = {
  color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
};

function blendFor(rp) {
  if (rp.blend === 'straight') return STRAIGHT_ALPHA_BLEND;
  if (rp.blend === 'premultiplied') return PREMULTIPLIED_BLEND;
  // Blobs written before `blend` existed inferred it from depth_write.
  return rp.depth_write ? PREMULTIPLIED_BLEND : STRAIGHT_ALPHA_BLEND;
}

// ---------------------------------------------------------------------------
// Helper: buffer usage flags from usage string
// ---------------------------------------------------------------------------

function bufferUsageFlags(usage) {
  const U = GPUBufferUsage;
  switch (usage) {
    case 'uniform':       return U.UNIFORM | U.COPY_DST | U.COPY_SRC;
    case 'storage':       return U.STORAGE | U.COPY_DST | U.COPY_SRC;
    case 'storage-write': return U.STORAGE | U.COPY_DST | U.COPY_SRC;
    case 'vertex':        return U.VERTEX | U.COPY_DST;
    case 'index':         return U.INDEX | U.COPY_DST;
    case 'indirect':      return U.INDIRECT | U.STORAGE | U.COPY_DST | U.COPY_SRC;
    default:              return U.STORAGE | U.COPY_DST | U.COPY_SRC;
  }
}

// ---------------------------------------------------------------------------
// Helper: find the sampler resource ID that is co-located with a texture
//
// Convention: for a texture at binding N, the sampler is at binding N+1
// and its ID starts with "sampler_". We look it up in the bindings dict.
// ---------------------------------------------------------------------------

function findSamplerIdForTexture(bindings, textureBindingNum) {
  const nextBinding = String(textureBindingNum + 1);
  const id = bindings[nextBinding];
  if (id && id.startsWith('sampler_')) return { binding: textureBindingNum + 1, id };
  return null;
}

// ---------------------------------------------------------------------------
// Helper: draw-a-triangle init probe + adapter acquisition
//
// Some adapters accept requestDevice() but then fail to import the canvas
// swapchain image memory, producing errors that only surface once we actually
// render to the canvas, e.g.:
//   "Requested allocation size (946176) is smaller than the image requires
//    (1007616). at ImportMemory (.../vulkan/external_memory/...)"
//   "[Invalid Texture] is invalid due to a previous error."
// This is typically seen on a discrete "high-performance" GPU behind certain
// Vulkan drivers, while the integrated "low-power" adapter works fine. There
// is no way to fix the broken adapter, so the only reliable test is to really
// draw a triangle to the canvas and watch for device errors — if it fails we
// fall back to the other power preference and try again.
// ---------------------------------------------------------------------------

// Total time budget for one probe. Drawing a single triangle completes within
// a frame or two, and a broken adapter normally reports an error rather than
// stalling — but one that stalls anyway must not take startup down with it.
// Keep it short: this is time the user spends staring at nothing before we
// fall back to the other adapter.
const PROBE_TIMEOUT_MS = 750;

// Resolve to true if `promise` settles within `ms`, false if it times out.
// A rejection propagates so the caller's catch can classify it.
async function raceWithTimeout(promise, ms) {
  let timer;
  const timeout = new Promise((resolve) => { timer = setTimeout(() => resolve(false), ms); });
  try {
    return await Promise.race([promise.then(() => true), timeout]);
  } finally {
    clearTimeout(timer);
  }
}

const TRIANGLE_PROBE_WGSL = `
@vertex
fn vs(@builtin(vertex_index) i : u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(0.0, 0.5), vec2f(-0.5, -0.5), vec2f(0.5, -0.5));
  return vec4f(p[i], 0.0, 1.0);
}
@fragment
fn fs() -> @location(0) vec4f {
  return vec4f(0.0, 0.0, 0.0, 1.0);
}
`;

// Draw a single triangle to the canvas and return any device error it provoked.
// Resolves to an Error on failure, or null if the triangle rendered cleanly.
async function probeDeviceByDrawingTriangle(device, context, format) {
  // The swapchain-import failure can land in any error class, and may also
  // arrive asynchronously as an uncaptured error — watch for all of them.
  let captured = null;
  let settled = false;
  const trail = [];
  const deadline = Date.now() + PROBE_TIMEOUT_MS;
  const remaining = () => Math.max(0, deadline - Date.now());
  const onUncaptured = (e) => { captured = captured || e.error; };
  device.addEventListener('uncapturederror', onUncaptured);
  // a failed swapchain import can also just lose the device, which no error
  // scope reports and which resolves onSubmittedWorkDone() anyway
  let lost = null;
  device.lost.then((info) => { lost = info; });
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('internal');
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({ code: TRIANGLE_PROBE_WGSL });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex:   { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    // Render into the real canvas texture — this is what exercises the
    // swapchain image import that breaks on the bad adapter.
    const view = context.getCurrentTexture().createView();
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    pass.setPipeline(pipeline);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
    // Bound the wait: an adapter that stalls here instead of reporting an
    // error would block startup indefinitely. Timing out means "no verdict",
    // which is not the same as blaming the adapter.
    trail.push('submitted');
    settled = await raceWithTimeout(device.queue.onSubmittedWorkDone(), remaining());
    trail.push(settled ? 'workDone' : 'workDone:timeout');
  } catch (e) {
    captured = captured || e;
    trail.push(`threw:${e.message || e}`);
  }
  // Pop scopes in reverse push order; keep the first non-null error. These are
  // awaits too, so they draw on the same budget.
  const scoped = [];
  for (let i = 0; i < 3; i++) {
    let popped = null;
    const done = await raceWithTimeout(
      device.popErrorScope().then((e) => { popped = e; }), remaining())
      .catch((e) => { popped = e; return true; });
    trail.push(done ? 'pop' : 'pop:timeout');
    scoped.push(popped);
  }
  device.removeEventListener('uncapturederror', onUncaptured);
  // the loss is reported shortly after the work is done
  if (!lost) await raceWithTimeout(device.lost, Math.min(remaining(), 100));
  if (lost) {
    trail.push('lost');
    return { ok: false, inconclusive: false, trail, error: new Error(`device lost: ${lost.message}`) };
  }
  const err = captured || scoped.find(Boolean);
  if (err) {
    return { ok: false, inconclusive: !settled, trail,
             error: err instanceof Error ? err : new Error(err.message || String(err)) };
  }
  // No error, but the draw never confirmably completed: we cannot vouch for
  // this adapter, yet we have no reason to reject it either.
  return { ok: settled, inconclusive: !settled, error: null, trail };
}

// ---------------------------------------------------------------------------
// Power-preference persistence
//
// The preferred GPU adapter ('high-performance' vs 'low-power') is remembered
// across page loads in the browser's localStorage. Users can change it from the
// JS console via the global webgpuSetLowPower() / webgpuSetHighPerformance()
// helpers (exposed at the bottom of this file).
// ---------------------------------------------------------------------------

const WEBGPU_POWER_PREF_KEY = 'webgpuPowerPreference';

// Read the persisted choice, if any. Returns 'low-power', 'high-performance',
// or null when nothing valid is stored / localStorage is unavailable.
function storedPowerPreference() {
  try {
    if (typeof localStorage !== 'undefined') {
      const stored = localStorage.getItem(WEBGPU_POWER_PREF_KEY);
      if (stored === 'low-power' || stored === 'high-performance') return stored;
    }
  } catch (e) {
    // localStorage can throw (private mode, disabled cookies) — ignore.
  }
  return null;
}

// Write the power preference to localStorage (silently; no-op if unavailable).
function persistPowerPreference(pref) {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(WEBGPU_POWER_PREF_KEY, pref);
    }
  } catch (e) {
    console.warn('[engine] could not persist power preference:', e);
  }
}

// Resolve the GPU power preference to request. An explicit choice persisted in
// localStorage wins; otherwise fall back to the value injected by the host
// (window.__webgpuPowerPreference), then to 'high-performance'.
function resolvePowerPreference() {
  return storedPowerPreference()
    || (typeof window !== 'undefined' && window.__webgpuPowerPreference)
    || 'high-performance';
}

// Persist a power preference from the console helpers. Takes effect on reload.
function setPowerPreference(pref) {
  if (pref !== 'low-power' && pref !== 'high-performance') {
    throw new Error(`Invalid power preference "${pref}"`);
  }
  persistPowerPreference(pref);
  console.info(`[engine] WebGPU power preference set to "${pref}". Reload the page to apply.`);
}

function webgpuSetLowPower() { setPowerPreference('low-power'); }
function webgpuSetHighPerformance() { setPowerPreference('high-performance'); }

// Configure a canvas context on `device` and probe it. Split out from
// webgpuSelectDevice so the probe can also run against a device created
// elsewhere.
async function webgpuProbeDevice(device, canvas) {
  if (!navigator.gpu) return 'WebGPU not supported';
  const format = navigator.gpu.getPreferredCanvasFormat();
  const scratch = !canvas || !canvas.width || !canvas.height;
  const target = scratch ? document.createElement('canvas') : canvas;
  if (scratch) {
    target.width = 64;
    target.height = 64;
  }
  try {
    const context = target.getContext('webgpu');
    context.configure({
      device,
      format,
      alphaMode: 'premultiplied',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const res = await probeDeviceByDrawingTriangle(device, context, format);
    // Leave the host's canvas alone — it configures the context itself once a
    // device has been picked; only the throwaway one is torn down here.
    if (scratch) context.unconfigure();
    return { ok: res.ok, inconclusive: res.inconclusive,
             trail: (res.trail || []).join(','),
             error: res.error ? (res.error.message || String(res.error)) : null };
  } catch (e) {
    return { ok: false, inconclusive: false, trail: 'setup',
             error: e.message || String(e) };
  }
}

// ---------------------------------------------------------------------------
// The single device-selection entry point.
//
// Tries each power preference in turn, probing each candidate, and returns the
// first adapter that passes. Used by RenderEngine in the browser and by the
// Python host (webgpu.utils.init_device_sync) so both follow identical rules.
//
// `canvas` may be null — the probe then renders into a throwaway canvas.
// `explicit` pins a preference (e.g. from WEBGPU_POWER_PREFERENCE). A choice
// persisted in localStorage by an earlier successful probe is trusted the same
// way, so the probe only runs when we have nothing confirmed to go on.
// Returns { device, powerPreference, verdict, messages }, where verdict is
// 'probed' (confirmed good), 'unprobed' (probe skipped) or 'unverified'
// (no adapter could be confirmed; the preferred one is returned anyway).
// ---------------------------------------------------------------------------
async function webgpuSelectDevice(canvas, explicit) {
  if (!navigator.gpu) throw new Error('WebGPU not supported');

  const messages = [];
  // Probing means drawing into a canvas swapchain and waiting for the draw to
  // complete, so it needs a real canvas and a host that runs a frame loop. A
  // headless host (the docs exporter) says so via __webgpuHeadless: there the
  // probe can never reach a verdict, and merely attempting it leaves the device
  // with submitted work that never completes, wedging the next buffer readback.
  // In both cases pick by preference alone rather than testing.
  const headless = globalThis.__webgpuHeadless === true;
  const canProbe = !headless && !!(canvas && canvas.width && canvas.height);
  const trusted = explicit || storedPowerPreference() || (canProbe ? null : 'high-performance');
  const preferred = trusted || resolvePowerPreference();
  const order = [preferred].concat(
    ['high-performance', 'low-power'].filter((p) => p !== preferred));

  // Kept as a last resort when no adapter can be confirmed (e.g. the probe
  // itself cannot run) — a suspect device still beats no device at all.
  let unverified = null;
  let unverifiedPref = null;

  for (const powerPreference of order) {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference });
    if (!adapter) {
      messages.push(`no WebGPU adapter for '${powerPreference}'`);
      continue;
    }
    let device;
    try {
      device = await adapter.requestDevice({
        requiredLimits: {
          maxBufferSize: adapter.limits.maxBufferSize,
          maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        },
      });
    } catch (e) {
      messages.push(`no WebGPU device for '${powerPreference}': ${e.message || e}`);
      continue;
    }
    device.lost.then((info) => {
      console.error(`[engine] device lost: ${info.reason}: ${info.message}`);
    });

    if (trusted) {
      if (!canProbe && !explicit) {
        messages.push(headless
          ? 'headless host, selecting by preference only'
          : 'no canvas to probe, selecting by preference only');
      }
      return { device, powerPreference, verdict: 'unprobed', messages };
    }

    const res = await webgpuProbeDevice(device, canvas);
    if (res.ok) {
      if (powerPreference !== preferred) {
        messages.push(`'${preferred}' adapter unusable, using '${powerPreference}'`);
      }
      persistPowerPreference(powerPreference);
      return { device, powerPreference, verdict: 'probed', messages };
    }
    if (res.inconclusive) {
      // The draw never confirmably finished, so there is no verdict — and no
      // grounds to blame this adapter. Whatever stalled it would stall the
      // other one just as long for the same non-answer, so stop here and keep
      // this device, without persisting a choice we never confirmed.
      messages.push(`probe inconclusive for '${powerPreference}' [${res.trail}]`
                    + (res.error ? `: ${res.error}` : ''));
      unverified = device;
      unverifiedPref = powerPreference;
      break;
    }
    messages.push(`'${powerPreference}' adapter failed the triangle probe [${res.trail}]: ${res.error}`);
    device.destroy();
  }

  if (unverified) {
    return { device: unverified, powerPreference: unverifiedPref,
             verdict: 'unverified', messages };
  }
  throw new Error(`No working WebGPU adapter (${messages.join('; ')})`);
}

// Acquire a working GPU device and configure the canvas context on it.
// Device selection itself lives in webgpuSelectDevice() so the browser and the
// Python host pick adapters by exactly the same rules.
// Returns { device, context, canvasFormat, powerPreference }.
async function acquireWebGpuDevice(canvas) {
  const format = navigator.gpu.getPreferredCanvasFormat();
  const { device, powerPreference, messages } = await webgpuSelectDevice(canvas, null);
  for (const m of messages) console.warn(`[engine] ${m}`);
  const context = canvas.getContext('webgpu');
  context.configure({
    device,
    format,
    alphaMode: 'premultiplied',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  return { device, context, canvasFormat: format, powerPreference };
}

// ---------------------------------------------------------------------------
// RenderEngine
// ---------------------------------------------------------------------------

class RenderEngine {

  /**
   * Create and initialize from a canvas element and a base64-encoded blob.
   */
  static async create(canvasId, base64Blob) {
    const binary = atob(base64Blob);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);

    const engine = new RenderEngine();
    await engine.init(document.getElementById(canvasId), bytes.buffer);
    return engine;
  }

  /**
   * Live entry point: bind the engine to GPU resources owned by an external
   * runtime (e.g. Pyodide). The descriptor provides already-allocated
   * GPUBuffer / GPUTexture / GPUSampler proxies.
   *
   * descriptor = {
   *   device: GPUDevice,
   *   context: GPUCanvasContext,           // already configure()d
   *   canvasFormat?: string,
   *   buffers:  Map<string, GPUBuffer>  | object,
   *   textures: Map<string, GPUTexture> | object,
   *   samplers: Map<string, GPUSampler> | object,
   *   render_passes:  ExportRenderPass[],
   *   compute_passes: ExportComputePass[],
   *   interactions?:  ExportInteraction[],
   *   camera?: { matrix?, center?, orthographic?, buffer_id? },
   *   light?:  { buffer_id?, data? },
   * }
   */
  static async createLive(canvas, descriptor) {
    try {
      const engine = new RenderEngine();
      await engine.initLive(canvas, descriptor);
      canvas.__engine = engine;
      return engine;
    } catch (err) {
      console.error('[engine] createLive failed:', err && (err.stack || err.message || err));
      throw err;
    }
  }

  async init(canvas, arrayBuffer) {
    this.canvas = canvas;
    this.mode = 'blob';

    // --- Parse blob ---
    this.scene = parseSceneBlob(arrayBuffer);

    // --- WebGPU device + canvas context ---
    // An explicit choice persisted in localStorage is trusted and skips the
    // probe; otherwise webgpuSelectDevice() probes each power preference in
    // turn and remembers the first one that really renders.
    const acquired = await acquireWebGpuDevice(canvas);
    this.device = acquired.device;
    this.context = acquired.context;
    this.canvasFormat = acquired.canvasFormat;

    // --- Create GPU resources ---
    this.buffers = new Map();   // id → GPUBuffer
    this.textures = new Map();  // id → GPUTexture
    this.samplers = new Map();  // id → GPUSampler (keyed by the sampler_ id)
    this.texViews = new Map();  // id → GPUTextureView
    this.frameBuffers = new Map(); // id → ArrayBuffer (CPU-only frame snapshots)

    this._createBuffers();
    this._createTextures();
    this._createDepthAndMSAA();

    // --- Camera ---
    this.camera = new Camera();
    if (this.scene.camera) {
      const c = this.scene.camera;
      if (c.matrix) this.camera.transform._mat = Float64Array.from(c.matrix);
      if (c.center) this.camera.transform._center = [...c.center];
      this.camera.orthographic = !!c.orthographic;
    }
    this._updateCameraBuffer();

    // --- Light ---
    this._applyLight();

    await this._finishInit();
  }

  async initLive(canvas, descriptor) {
    this.canvas = canvas;
    this.mode = 'live';

    if (!descriptor.device)  throw new Error('createLive: descriptor.device required');
    if (!descriptor.context) throw new Error('createLive: descriptor.context required');

    this.device = descriptor.device;
    this.context = descriptor.context;
    this.canvasFormat = descriptor.canvasFormat
      || (navigator.gpu && navigator.gpu.getPreferredCanvasFormat())
      || 'bgra8unorm';

    // Synthesize a scene-shaped object so the rest of the engine stays generic.
    // No raw bytes — every GPU resource is supplied by the host.
    this.scene = {
      buffers: {},
      textures: {},
      compute_passes: descriptor.compute_passes || [],
      render_passes:  descriptor.render_passes  || [],
      interactions:   descriptor.interactions   || [],
      camera: descriptor.camera || {},
      light:  descriptor.light  || {},
      theme: descriptor.theme || {},
    };

    // Live-mode host callbacks (optional).
    this._onEvent = descriptor.on_event || null;
    this._onCameraChanged = descriptor.on_camera_changed || null;
    this._toolbarEnabled = descriptor.toolbar !== false;
    // Host clear color [r,g,b,a] overriding the built-in light/dark color.
    this._clearColorOverride = descriptor.clear_color || null;

    this.buffers  = _toMap(descriptor.buffers);
    this.textures = _toMap(descriptor.textures);
    this.samplers = new Map();
    this.texViews = new Map();
    this.frameBuffers = new Map();

    // Frame buffers (CPU-only blobs for animation snapshots)
    if (descriptor.frame_buffers) {
      for (const [id, data] of Object.entries(descriptor.frame_buffers)) {
        this.frameBuffers.set(id, data);
      }
    }

    for (const [id, buf] of this.buffers) {
      this.scene.buffers[id] = { usage: _usageFromId(id), size: buf.size };
    }
    for (const [id, tex] of this.textures) {
      this.scene.textures[id] = { format: tex.format, width: tex.width, height: tex.height };
      this.texViews.set(id, tex.createView());
    }

    // Sampler lookup is supplied directly by the host.
    this._samplerLookup = _toMap(descriptor.samplers || {});

    this._createDepthAndMSAA();

    // --- Camera ---
    this.camera = new Camera();
    if (this.scene.camera) {
      const c = this.scene.camera;
      if (c.matrix) this.camera.transform._mat = Float64Array.from(c.matrix);
      if (c.center) this.camera.transform._center = [...c.center];
      this.camera.orthographic = !!c.orthographic;
    }
    this._updateCameraBuffer();

    // In live mode the host typically writes the light buffer directly.
    if (this.scene.light && this.scene.light.data) this._applyLight();

    await this._finishInit();
  }

  /** Translate a serialized compute pass (snake_case) into ComputeDAG.addPass args. */
  _translateComputePass(cp) {
    const indirectSetup = cp.indirect_setup ? {
      counterId: cp.indirect_setup.counter_id,
      indirectId: cp.indirect_setup.indirect_id,
      vertexCount: cp.indirect_setup.vertex_count,
    } : null;
    const countThenFill = cp.count_then_fill ? {
      counterId: cp.count_then_fill.counter_id,
      outputId: cp.count_then_fill.output_id,
      elementSize: cp.count_then_fill.element_size,
      indirectId: cp.count_then_fill.indirect_id || null,
      vertexCount: cp.count_then_fill.vertex_count || 0,
      // indexed: indirect buffer is the 5-u32 drawIndexedIndirect layout
      // (indexCount, instanceCount, firstIndex, baseVertex, firstInstance)
      // instead of the 4-u32 drawIndirect layout.
      indexed: !!cp.count_then_fill.indexed,
      initialCount: cp.count_then_fill.initial_count || 0,
      // siblings: extra output buffers resized in lockstep with the primary
      // from the same counter (e.g. a vector's positions/directions/values
      // arrays). Each: { id, elementSize }. The primary (outputId) still
      // drives the instanceCount cap.
      siblings: (cp.count_then_fill.siblings || []).map(s => ({
        id: s.id,
        elementSize: s.element_size,
      })),
    } : null;
    return {
      shader: cp.shader,
      bindings: this._intKeyBindings(cp.bindings),
      workgroups: cp.workgroups,
      triggers: cp.triggers,
      resetBuffers: cp.reset_buffers,
      entryPoint: cp.entry_point || 'main',
      repeat: cp.repeat || 1,
      indirectSetup,
      countThenFill,
    };
  }

  /** Build the compute DAG from scratch (first install). */
  async _buildComputeDAG() {
    this.computeDAG = new ComputeDAG();
    for (const cp of this.scene.compute_passes) {
      this.computeDAG.addPass(cp.id, this._translateComputePass(cp));
    }
    await this.computeDAG.initPipelines(this.device, this.buffers, () => this._stepCompileProgress());
    for (const cp of this.scene.compute_passes) {
      for (const t of cp.triggers) this.computeDAG.markDirty(t);
    }
  }

  /**
   * Incrementally reconcile the compute DAG with this.scene.compute_passes
   * (called from update() when a renderer with a compute pass is toggled).
   * Adds newly-present passes and removes vanished ones, leaving UNCHANGED
   * passes — and their already-converged JS-owned buffers and in-flight
   * readbacks — completely untouched. A wholesale rebuild here instead would
   * discard those buffers and invalidate references the host/bridge still
   * holds (observed as "mapAsync: external Instance reference no longer exists").
   */
  async _syncComputeDAG() {
    if (!this.computeDAG) { await this._buildComputeDAG(); return; }
    const want = new Map(this.scene.compute_passes.map(cp => [cp.id, cp]));
    // Remove passes that are gone.
    for (const id of [...this.computeDAG.passes.keys()]) {
      if (!want.has(id)) this.computeDAG.removePass(id);
    }
    // Kept passes take the new triggers (a pass writing their inputs came or went).
    for (const [id, cp] of want) {
      const pass = this.computeDAG.passes.get(id);
      if (pass) pass.triggers = cp.triggers || [];
    }
    // Add passes that are new; init + trigger only those.
    const added = [...want].filter(([id]) => !this.computeDAG.passes.has(id));
    for (const [id, cp] of added) this.computeDAG.addPass(id, this._translateComputePass(cp));
    this.computeDAG.prefetch(this.device);
    for (const [id, cp] of added) {
      await this.computeDAG._initPass(this.device, this.buffers, id);
      for (const t of cp.triggers) this.computeDAG.markDirty(t);
    }
  }

  async _finishInit() {
    const canvas = this.canvas;

    this._beginCompileProgress(this.scene.compute_passes.length + this.scene.render_passes.length);
    try {
      this._prefetchRenderPipelines();
      // --- Compute ---
      await this._buildComputeDAG();

      // --- Render pipelines ---
      this.renderPassObjects = [];
      await this._createRenderPipelines();
    } finally {
      this._endCompileProgress();
    }

    // --- Input + camera ---
    // The JS engine owns the camera and input loop in both modes. In live mode
    // it also forwards non-camera events to the host and syncs settled camera
    // transforms back.
    this.camera.registerObserver(() => {
      this._updateCameraBuffer();
      if (this._cameraBufferId) {
        this.computeDAG.markDirty(this._cameraBufferId);
      }
      this.render();
      this._notifyCameraChanged();
      this._scheduleCameraSettle();
    });
    this.input = new InputHandler(canvas, this.camera, () => this.render());
    this.input.ctrlGesture = (type, data) => this._clippingGesture(type, data);
    if (this._onEvent) {
      this.input.setEventSink((ev) => {
        try {
          const r = this._onEvent(ev);
          if (r && typeof r.then === 'function') {
            r.catch((e) => console.warn('[engine] on_event failed:', e && (e.message || e)));
          }
        }
        catch (e) { console.warn('[engine] on_event failed:', e && (e.message || e)); }
      });
    }
    if (this._onCameraChanged) {
      this.input.onGestureEnd = () => this._notifyCameraChanged(true, true);
    }

    // --- Interactions (Tweakpane) ---
    const guiContainerId = canvas.id.replace('canvas', 'lilgui');
    const guiContainer = document.getElementById(guiContainerId);
    this.interactions = new Interactions(this, guiContainer);
    if (this.scene.interactions && this.scene.interactions.length > 0) {
      try {
        await Promise.race([
          this.interactions.setup(this.scene.interactions),
          new Promise((_, reject) => setTimeout(() => reject(new Error('interactions setup timed out')), 5000)),
        ]);
      } catch (e) {
        console.warn('[engine] interactions setup failed:', e.message || e);
      }
    }

    const parent = canvas.parentElement;
    if (this._toolbarEnabled !== false && parent && parent !== document.body) {
      this.toolbar = new Toolbar(this, canvas);
      if (this.input) this.input.onReset = () => this.toolbar.resetView();
    }

    // --- Resize handling ---
    // Live mode: the host owns the canvas and drives resize via its own
    // observer; it tells us when to react via engine.handleResize().
    if (this.mode !== 'live') {
      this._resizeObserver = new ResizeObserver(() => this._onResize());
      this._resizeObserver.observe(canvas);
    }

    // --- Theme handling ---
    this._applyTheme();
    this._setupThemeObserver();

    // --- First frame ---
    // In live mode, the host decides when to render. Don't auto-render.
    if (this.mode !== 'live') this.render();
  }

  /**
   * Capture the next rendered frame as a CPU-readable Uint8Array.
   * Resolves with { data, width, height, format } after the next render.
   * Used by screenshots and headless tests.
   */
  captureNextFrame() {
    return new Promise((resolve) => {
      (this._frameCaptureRequests = this._frameCaptureRequests || []).push(resolve);
      this._renderNow();
    });
  }

  /**
   * Capture the next rendered frame and return just the raw ArrayBuffer.
   * Unlike captureNextFrame(), the ArrayBuffer is returned at the top level
   * (not nested in an object) so it transfers correctly through the bridge.
   * Width/height/format should be read from the canvas separately.
   */
  /**
   * Drive count-then-fill passes to convergence. Each pass starts with a tiny
   * output buffer and grows it from a GPU-read atomic counter over several
   * frames; in the live GUI that happens across animation frames, but a one-shot
   * capture (screenshot, headless test) has no such loop — so we render and
   * await processReadbacks() in a loop here until no pass resizes any more. This
   * is what makes count-then-fill fields (e.g. clipping/surface vectors) appear
   * in screenshots and headless renders instead of coming out blank.
   */
  async settle(maxIterations = 32) {
    if (!this.computeDAG) return 0;
    // Force the count-then-fill passes to (re)run so they can converge.
    this.notifyDirty(null);
    let i = 0;
    for (; i < maxIterations; i++) {
      this._renderNow(null, /*autoReadback=*/false);
      const resized = await this.computeDAG.processReadbacks(
        this.device, this.buffers, () => this._rebuildRenderBindGroups()
      );
      if (!resized) break;
    }
    return i;
  }

  async captureFrameBuffer() {
    await this.settle();
    return new Promise((resolve) => {
      (this._frameCaptureRequests = this._frameCaptureRequests || []).push(
        ({ data }) => resolve(data)
      );
      this._renderNow();
    });
  }

  /**
   * Like captureFrameBuffer(), but renders at an arbitrary width×height
   * (e.g. for high-resolution screenshots) instead of the on-screen canvas
   * size. We render into a throwaway offscreen target with matching MSAA/depth
   * attachments and a camera aspect for width×height, then restore engine state
   * in finally(). The visible canvas (swapchain) is never touched, so the
   * on-screen view is unaffected.
   */
  async captureFrameBufferAt(width, height) {
    // Settle at the current size — count-then-fill is resolution-independent.
    await this.settle();

    const prevW = this.width, prevH = this.height;
    const prevDepth = this.depthTexture, prevMsaa = this.msaaTexture;

    const captureTex = this.device.createTexture({
      size: [width, height], format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      label: 'capture-custom',
    });
    // Size MSAA/depth + camera to width×height so the render pass is
    // self-consistent and _renderNow's reconciliation branch is a no-op
    // (its attachments already match the target size).
    this.width = width; this.height = height;
    this.depthTexture = this.device.createTexture({
      size: [width, height], format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT, sampleCount: SAMPLE_COUNT,
      label: 'depth-capture',
    });
    this.msaaTexture = this.device.createTexture({
      size: [width, height], format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT, sampleCount: SAMPLE_COUNT,
      label: 'msaa-capture',
    });
    this._updateCameraBuffer(width, height);

    try {
      return await new Promise((resolve) => {
        (this._frameCaptureRequests = this._frameCaptureRequests || []).push(
          ({ data }) => resolve(data)
        );
        this._renderNow(captureTex);            // render to offscreen width×height target
      });
    } finally {
      captureTex.destroy();
      this.depthTexture.destroy(); this.msaaTexture.destroy();
      this.depthTexture = prevDepth; this.msaaTexture = prevMsaa;
      this.width = prevW; this.height = prevH;
      this._updateCameraBuffer();               // restore on-screen camera aspect
    }
  }

  _ensureCaptureTexture() {
    const w = this.width, h = this.height;
    if (!this._captureTex || this._captureTex.width !== w || this._captureTex.height !== h) {
      if (this._captureTex) this._captureTex.destroy();
      this._captureTex = this.device.createTexture({
        size: [w, h],
        format: this.canvasFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        label: 'capture-target',
      });
    }
    return this._captureTex;
  }

  enableHeadlessCapture() {
    this._headless = true;
    this._ensureCaptureTexture();
    return this._captureTex;
  }

  captureTexture() {
    return this._ensureCaptureTexture();
  }

  /**
   * Push updated render/compute pass descriptors and rebuild pipelines.
   * Used by the host (Python) when the renderer set or its options change.
   */
  update(args) {
    const p = this._update(args);
    const idle = Promise.all([this._pendingUpdate, p]).catch(() => {})
      .finally(() => { if (this._pendingUpdate === idle) this._pendingUpdate = null; });
    this._pendingUpdate = idle;
    return p;
  }

  /** Resolves once no update() is running (renders during one are dropped). */
  async whenIdle() {
    while (this._pendingUpdate) await this._pendingUpdate;
  }

  async _update({ render_passes, compute_passes, interactions, buffers, textures, samplers, frame_buffers, camera } = {}) {
    if (render_passes)  this.scene.render_passes  = render_passes;
    if (render_passes)  this._prefetchRenderPipelines();
    if (compute_passes) this.scene.compute_passes = compute_passes;
    if (interactions)   this.scene.interactions   = interactions;
    if (camera) {
      // The buffer registry can reassign the camera's string id when the
      // render-object set changes, so a cached _cameraBufferId would point at
      // whatever buffer now holds that id (e.g. the 4-byte "subdivision"
      // uniform). Refresh the camera and force _updateCameraBuffer to
      // re-resolve the id from the new descriptor.
      this.scene.camera = camera;
      this._cameraBufferId = (camera && camera.buffer_id) || null;
    }
    // Update live buffer/texture/sampler maps when the host recreates GPU resources.
    // Preserve buffers that the JS engine has resized via countThenFill —
    // Python doesn't know about JS-side resizes, so its references are stale
    // for those buffers. The JS engine is the authority for output buffer sizing.
    if (buffers) {
      const incoming = _toMap(buffers);
      const resized = this.computeDAG ? this.computeDAG._resizedBufferIds : new Set();
      // Rebuild this.buffers to exactly (engine-resized ∪ incoming host set).
      // Any id previously held that is neither is dropped, so the engine stops
      // referencing host buffers whose Python wrappers were freed — the host
      // then destroys them at its render-safe flush. Without this prune the map
      // grows forever and freed buffers would still be bound in a frame. We do
      // NOT destroy host buffers here (the host owns them); engine-owned
      // (resized) buffers are kept and freed in dispose().
      const next = new Map();
      for (const [id, buf] of this.buffers) {
        if (resized.has(id)) next.set(id, buf);
      }
      for (const [id, buf] of incoming) {
        if (!resized.has(id)) next.set(id, buf);
      }
      this.buffers = next;
    }
    if (textures) {
      this.textures = _toMap(textures);
      this.texViews = new Map();
      for (const [id, tex] of this.textures) {
        this.texViews.set(id, tex.createView());
      }
    }
    if (samplers) {
      this._samplerLookup = _toMap(samplers);
    }
    if (frame_buffers) {
      for (const [id, data] of Object.entries(frame_buffers)) {
        this.frameBuffers.set(id, data);
      }
    }
    // Re-setup interactions if they changed (e.g. new animation frames)
    if (interactions && this.interactions) {
      try {
        await this.interactions.setup(this.scene.interactions);
      } catch (e) {
        console.warn('[engine] interactions setup in update() failed:', e.message || e);
      }
      if (this.toolbar) this.toolbar.updatePanelButton();
    }
    // Reconcile the compute DAG with the new pass set (a renderer with a
    // compute pass was toggled on/off, e.g. clip vectors). Without this, a
    // newly-added pass lives in scene.compute_passes but is never built into
    // the DAG and never runs. Done incrementally so unchanged passes keep their
    // converged buffers and in-flight readbacks.
    if (compute_passes) {
      const have = this.computeDAG ? this.computeDAG.passes : new Map();
      const want = this.scene.compute_passes.map(p => p.id);
      const changed = have.size !== want.length || want.some(id => !have.has(id));
      if (changed) {
        this._updating = true;
        try {
          await this._syncComputeDAG();
        } catch (e) {
          console.error('[engine] _syncComputeDAG failed in update():', e.message || e);
        }
        this._updating = false;
      }
    }

    // Rebuild render pipelines from scratch — cheap relative to a full reload.
    this._updating = true;
    this.renderPassObjects = [];
    this._beginCompileProgress(this.scene.render_passes.length);
    try {
      await this._createRenderPipelines();
    } catch (e) {
      console.error('[engine] _createRenderPipelines failed in update():', e.message || e);
    } finally {
      this._endCompileProgress();
    }
    this._updating = false;
    // The host dispatches this async update() WITHOUT awaiting it and then
    // immediately calls notifyDirty()+render(); those ran while _updating was
    // still true (pipelines mid-rebuild) and were dropped by _renderNow's guard.
    // Now that pipelines are ready, trigger the post-update frame ourselves.
    // notifyDirty() first so compute passes re-run — their output feeds the
    // render pass within the same command encoder, so the frame isn't stale.
    // (Previously this was masked whenever another renderer's compute kept a
    // continuous render loop alive; with a compute-only renderer like clip
    // vectors as the sole content, nothing else re-triggered a frame.)
    this.notifyDirty();
    this.render();
  }

  /**
   * Live-mode hook: the host has resized the canvas. Recreate depth + MSAA
   * targets and re-render. The host is also responsible for updating the
   * camera uniform (aspect ratio change).
   */
  handleResize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width > 0 ? Math.round(rect.width * dpr) : this.canvas.width;
    const h = rect.height > 0 ? Math.round(rect.height * dpr) : this.canvas.height;
    if (w === this.width && h === this.height) return;
    if (w === 0 || h === 0) return;
    if (this.depthTexture) this.depthTexture.destroy();
    if (this.msaaTexture)  this.msaaTexture.destroy();
    this._createDepthAndMSAA();
    // Refresh the camera uniform (aspect/width/height) for the new size.
    this._updateCameraBuffer();
    this.render();
  }

  /** Live-mode hook: host sets the camera transform (reset/view/bookmark). */
  setCameraTransform(matrix, center) {
    if (!this.camera) return;
    this._suppressCameraNotify = true;
    try {
      if (matrix) this.camera.transform._mat = Float64Array.from(matrix);
      if (center) this.camera.transform._center = Array.from(center);
      this._updateCameraBuffer();
      if (this._cameraBufferId) this.computeDAG.markDirty(this._cameraBufferId);
      this.render();
    } finally {
      this._suppressCameraNotify = false;
    }
  }

  /**
   * Live-mode hook: recenter the camera on a world-space point (double-click).
   *
   * Applied to the engine's OWN (authoritative) camera using its current
   * matrix, so the view-translate and the rotation pivot (_center) update
   * together and can't desync. Doing this host-side instead — pushing a
   * Python-computed matrix+center via setCameraTransform — risks the pivot and
   * the matrix disagreeing, which makes the next rotate orbit the old center
   * and visibly snap the view back. The move is notified to the host so its
   * camera mirror (used for picking/bookmarks) stays in sync.
   */
  setCenter(point) {
    if (!this.camera || !point) return;
    this.camera.transform.setCenter(Array.from(point));
    this._updateCameraBuffer();
    if (this._cameraBufferId) this.computeDAG.markDirty(this._cameraBufferId);
    this.render();
    this._notifyCameraChanged(true, true);
  }

  /** Live-mode hook: host switches between orthographic and perspective. */
  setProjection(orthographic) {
    if (!this.camera) return;
    this.camera.orthographic = !!orthographic;
    this._updateCameraBuffer();
    if (this._cameraBufferId) this.computeDAG.markDirty(this._cameraBufferId);
    this.render();
  }

  /** Live-mode hook: host sets the background clear color [r,g,b,a] (0..1). */
  setClearColor(rgba) {
    this._clearColorOverride = rgba || null;
    this._applyTheme();
    this.render();
  }

  /**
   * Live-mode hook: the host acks that it finished processing the last input
   * event, releasing the input handler's move backpressure so the next
   * coalesced move can be sent.
   */
  ackInput() {
    if (this.input && this.input._releaseMove) this.input._releaseMove();
  }

  /**
   * Report the current camera transform to the host (debounced). `settled`
   * marks the end of a camera interaction, so the host can recompute
   * view-dependent data (e.g. LIC) once instead of on every move.
   */
  _notifyCameraChanged(immediate = false, settled = false) {
    if (!this._onCameraChanged || this._suppressCameraNotify) return;
    if (settled && this._camSettleTimer) {
      clearTimeout(this._camSettleTimer);
      this._camSettleTimer = null;
    }
    const send = () => {
      this._camNotifyTimer = null;
      try {
        this._onCameraChanged({
          matrix: Array.from(this.camera.transform._mat),
          center: Array.from(this.camera.transform._center),
          orthographic: this.camera.orthographic,
          settled,
        });
      } catch (e) {
        console.warn('[engine] on_camera_changed failed:', e && (e.message || e));
      }
    };
    if (immediate) {
      if (this._camNotifyTimer) { clearTimeout(this._camNotifyTimer); }
      send();
      return;
    }
    if (this._camNotifyTimer) return;  // trailing-edge debounce already scheduled
    this._camNotifyTimer = setTimeout(send, 100);
  }

  /** (Re)arm the settle timer: fires once the camera was still for CAMERA_SETTLE_MS. */
  _scheduleCameraSettle() {
    if (!this._onCameraChanged || this._suppressCameraNotify) return;
    if (this._camSettleTimer) clearTimeout(this._camSettleTimer);
    this._camSettleTimer = setTimeout(() => {
      this._camSettleTimer = null;
      this._notifyCameraChanged(true, true);
    }, CAMERA_SETTLE_MS);
  }

  /**
   * Live-mode hook: mark a buffer (or a list of them) as dirty so any
   * compute pass triggered by it re-runs on the next render. Pass no args
   * to mark every compute trigger dirty (used after pipeline rebuilds).
   */
  notifyDirty(bufferIds) {
    if (!bufferIds) {
      for (const cp of this.scene.compute_passes) {
        for (const t of cp.triggers) this.computeDAG.markDirty(t);
      }
      return;
    }
    const ids = Array.isArray(bufferIds) ? bufferIds : [bufferIds];
    for (const id of ids) this.computeDAG.markDirty(id);
  }

  // =========================================================================
  // GPU resource creation
  // =========================================================================

  _createBuffers() {
    const device = this.device;
    // Create GPU buffers (skip CPU-only frame snapshots)
    for (const [id, info] of Object.entries(this.scene.buffers)) {
      if (info.usage === 'frame') {
        // CPU-only blob (e.g. animation frame snapshot). Keep raw bytes
        // available via this.frameBuffers for interactions to upload later.
        this.frameBuffers.set(id, info.data);
        continue;
      }
      const buf = device.createBuffer({
        size: info.size,
        usage: bufferUsageFlags(info.usage),
        label: id,
      });
      if (info.data && info.data.byteLength > 0) {
        device.queue.writeBuffer(buf, 0, info.data);
      }
      this.buffers.set(id, buf);
    }
  }

  _createTextures() {
    const device = this.device;
    // Create textures
    for (const [id, info] of Object.entries(this.scene.textures)) {
      const tex = device.createTexture({
        size: [info.width, info.height],
        format: info.format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        label: id,
      });
      if (info.data && info.data.byteLength > 0) {
        const bytesPerRow = _bytesPerPixel(info.format) * info.width;
        device.queue.writeTexture(
          { texture: tex },
          info.data,
          { bytesPerRow },
          [info.width, info.height],
        );
      }
      this.textures.set(id, tex);
      this.texViews.set(id, tex.createView());

      // Create sampler if descriptor present
      if (info.sampler) {
        // The sampler is stored on the texture info; we need to associate it
        // with the sampler_* id used in bindings. Find it by scanning render passes.
        const sampler = device.createSampler(info.sampler);
        // Store under tex id — we'll resolve sampler_ ids below
        this.samplers.set(id, sampler);
      }
    }

    // Build sampler_id → GPUSampler mapping by finding which texture each sampler references.
    // Convention: sampler and texture are co-located (sampler at binding N+1 of texture at N).
    this._samplerLookup = new Map(); // sampler_id → GPUSampler
    const allPasses = [...this.scene.render_passes, ...this.scene.compute_passes];
    for (const pass of allPasses) {
      for (const [bStr, resId] of Object.entries(pass.bindings)) {
        if (resId.startsWith('sampler_')) {
          // Find the texture at binding - 1
          const bNum = parseInt(bStr);
          const texResId = pass.bindings[String(bNum - 1)];
          if (texResId && this.samplers.has(texResId)) {
            this._samplerLookup.set(resId, this.samplers.get(texResId));
          } else {
            console.warn(`[engine] sampler lookup failed: ${resId}`);
          }
        }
      }
    }
  }

  _createDepthAndMSAA() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = rect.width > 0 ? Math.round(rect.width * dpr) : this.canvas.width;
    const h = rect.height > 0 ? Math.round(rect.height * dpr) : this.canvas.height;
    // Set canvas backing resolution
    this.canvas.width = w;
    this.canvas.height = h;
    this.width = w;
    this.height = h;

    this.depthTexture = this.device.createTexture({
      size: [w, h],
      format: DEPTH_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
      sampleCount: SAMPLE_COUNT,
      label: 'depth',
    });

    this.msaaTexture = this.device.createTexture({
      size: [w, h],
      format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
      sampleCount: SAMPLE_COUNT,
      label: 'msaa',
    });
  }

  // =========================================================================
  // Render pipeline creation
  // =========================================================================

  /** Start compiling all render pipelines, Chrome compiles them in parallel. */
  _prefetchRenderPipelines() {
    for (const rp of this.scene.render_passes) this._renderPipeline(rp).catch(() => {});
  }

  async _createRenderPipelines() {
    this._prefetchRenderPipelines();
    for (const rp of this.scene.render_passes) {
      const obj = await this._buildRenderPassObject(rp);
      this.renderPassObjects.push(obj);
      this._stepCompileProgress();
    }
  }

  // The first compile of a shader can take seconds (Chrome compiles pipelines one
  // after another), show the progress over the canvas.
  _beginCompileProgress(total) {
    this._compileDone = 0;
    this._compileTotal = total;
    this._updateCompileProgress();
  }

  _stepCompileProgress() {
    this._compileDone = (this._compileDone || 0) + 1;
    this._updateCompileProgress();
  }

  _endCompileProgress() {
    webgpuHideProgress(this.canvas);
  }

  _updateCompileProgress() {
    const done = Math.min(this._compileDone, this._compileTotal);
    webgpuShowProgress(this.canvas, 'Compiling shaders',
      `${done} of ${this._compileTotal} pipelines, first use only, cached afterwards`,
      this._compileTotal ? done / this._compileTotal : 0);
  }



  /** Compiled pipeline and layout of a render pass, shared by equal passes. */
  _renderPipeline(rp) {
    const device = this.device;
    const bindings = this._intKeyBindings(rp.bindings);

    const blend = blendFor(rp);

    // Build explicit layout — avoids layout:"auto" which strips unreachable bindings
    const vis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const layoutEntries = buildLayoutEntries(bindings, vis, null);

    // Build vertex buffer layouts from export data
    const vertexBufferLayouts = (rp.vertex_buffers || []).map(vb => ({
      arrayStride: vb.arrayStride,
      stepMode: vb.stepMode || 'vertex',
      attributes: vb.attributes.map(a => ({
        format: a.format,
        offset: a.offset,
        shaderLocation: a.shaderLocation,
      })),
    }));

    const vertex = { entryPoint: rp.vertex_entry_point || 'vertex_main', buffers: vertexBufferLayouts };
    const fragment = {
      entryPoint: rp.fragment_entry_point || 'fragment_main',
      targets: [{ format: this.canvasFormat, blend }],
    };
    const state = {
      primitive: { topology: rp.topology || 'triangle-list' },
      depthStencil: {
        format: DEPTH_FORMAT,
        depthWriteEnabled: rp.depth_write,
        depthCompare: 'less',
        depthBias: rp.depth_bias || 0,
        depthBiasSlopeScale: rp.depth_bias_slope_scale || 0,
      },
      multisample: { count: SAMPLE_COUNT },
    };
    const key = JSON.stringify(['render', rp.shader, layoutEntries, vertex, fragment, state]);
    return cachedPipeline(device, key, async () => {
      const module = device.createShaderModule({ code: rp.shader, label: rp.id });
      const bindGroupLayout = device.createBindGroupLayout({ entries: layoutEntries });
      const pipeline = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
        vertex: { ...vertex, module },
        fragment: { ...fragment, module },
        ...state,
        label: rp.id,
      });
      return { pipeline, bindGroupLayout, layoutEntries, vertexBufferLayouts };
    });
  }

  async _buildRenderPassObject(rp) {
    const device = this.device;
    const bindings = this._intKeyBindings(rp.bindings);
    const { pipeline, bindGroupLayout, layoutEntries, vertexBufferLayouts } =
      await this._renderPipeline(rp);

    // Build bind group entries
    const entries = this._buildBindGroupEntries(bindings);
    const bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries,
      label: rp.id,
    });

    // Indirect draw buffer reference
    let indirectBuffer = null;
    if (rp.draw_indirect) {
      indirectBuffer = this.buffers.get(rp.draw_indirect);
    }

    const vertexBufferRefs = (rp.vertex_buffers || []).map(vb => this.buffers.get(vb.buffer_id));

    let indexBuffer = null;
    let indexFormat = null;
    if (rp.index_buffer_id) {
      indexBuffer = this.buffers.get(rp.index_buffer_id);
      indexFormat = rp.index_format || 'uint32';
    }

    return {
      id: rp.id,
      enabled: true,
      pipeline,
      bindGroup,
      // Kept so the select pipeline can reuse the exact same explicit layout
      // (→ the same bind group is valid for both render and select pipelines)
      // and so _rebuildRenderBindGroups rebuilds against a stable layout.
      bindGroupLayout,
      layoutEntries,
      vertexBufferLayouts,
      vertexCount: rp.vertex_count,
      instanceCount: rp.instance_count,
      drawIndirect: !!rp.draw_indirect,
      indirectBuffer,
      vertexBufferRefs,
      indexBuffer,
      indexFormat,
      // Select (object-id/pick) pass metadata; pipeline built lazily in
      // _ensureSelectPipelines(). null shader → this pass is not pickable.
      selectShader: rp.select_shader || null,
      selectEntryPoint: rp.select_entry_point || null,
      vertexEntryPoint: rp.vertex_entry_point || 'vertex_main',
      topology: rp.topology || 'triangle-list',
      depthBias: rp.depth_bias || 0,
      depthBiasSlopeScale: rp.depth_bias_slope_scale || 0,
      selectPipeline: null,
    };
  }

  _buildBindGroupEntries(bindings) {
    const entries = [];
    for (const [bindingNum, resId] of Object.entries(bindings)) {
      const b = parseInt(bindingNum);
      const type = resourceType(resId);

      if (type === 'buffer') {
        const buf = this.buffers.get(resId);
        if (!buf) console.error(`[engine]   MISSING buffer: ${resId} at binding ${b}`);
        entries.push({ binding: b, resource: { buffer: buf } });
      } else if (type === 'texture') {
        const view = this.texViews.get(resId);
        if (!view) console.error(`[engine]   MISSING texture view: ${resId} at binding ${b}`);
        entries.push({ binding: b, resource: view });
      } else if (type === 'sampler') {
        const sampler = this._samplerLookup.get(resId);
        if (!sampler) {
          console.error(`[engine]   MISSING sampler: ${resId} at binding ${b} (samplerLookup keys: ${[...this._samplerLookup.keys()]})`);
        } else {
          entries.push({ binding: b, resource: sampler });
        }
      } else if (type === 'storage-texture') {
        const view = this.texViews.get(resId);
        if (!view) console.error(`[engine]   MISSING storage texture view: ${resId} at binding ${b}`);
        entries.push({ binding: b, resource: view });
      }
    }
    return entries;
  }

  // =========================================================================
  // Camera
  // =========================================================================

  _updateCameraBuffer(w, h) {
    const buf = this.camera.updateUniforms(
      w || this.canvas.width || 1, h || this.canvas.height || 1
    );
    if (!buf) return;

    // Use buffer_id from scene metadata if available
    if (!this._cameraBufferId) {
      this._cameraBufferId = (this.scene.camera && this.scene.camera.buffer_id) || null;
      // Fallback: first uniform buffer
      if (!this._cameraBufferId) {
        for (const [id, info] of Object.entries(this.scene.buffers)) {
          if (info.usage === 'uniform') {
            this._cameraBufferId = id;
            break;
          }
        }
      }
    }
    if (this._cameraBufferId) {
      this.device.queue.writeBuffer(this.buffers.get(this._cameraBufferId), 0, buf);
    }
  }

  // =========================================================================
  // Light
  // =========================================================================

  _applyLight() {
    if (!this.scene.light || !this.scene.light.data) return;
    // Light data is base64-encoded bytes
    const b64 = this.scene.light.data;
    const raw = atob(b64);
    const data = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) data[i] = raw.charCodeAt(i);

    // Use buffer_id from metadata, fallback to second uniform buffer
    let lightBufId = this.scene.light.buffer_id || null;
    if (!lightBufId) {
      for (const [id, info] of Object.entries(this.scene.buffers)) {
        if (info.usage === 'uniform' && id !== this._cameraBufferId) {
          lightBufId = id;
          break;
        }
      }
    }
    if (lightBufId) {
      this.device.queue.writeBuffer(this.buffers.get(lightBufId), 0, data);
    }
  }

  _rebuildRenderBindGroups() {
    for (let i = 0; i < this.renderPassObjects.length; i++) {
      const rp = this.scene.render_passes[i];
      const bindings = this._intKeyBindings(rp.bindings);
      const entries = this._buildBindGroupEntries(bindings);
      // Use the explicit layout the render pipeline was built with — the select
      // pipeline shares it, so the rebuilt bind group stays valid for both.
      const layout = this.renderPassObjects[i].bindGroupLayout
        || this.renderPassObjects[i].pipeline.getBindGroupLayout(0);
      this.renderPassObjects[i].bindGroup = this.device.createBindGroup({
        layout, entries, label: rp.id,
      });
      // Also update direct buffer references in case a buffer was recreated
      if (rp.vertex_buffers) {
        this.renderPassObjects[i].vertexBufferRefs = rp.vertex_buffers.map(vb => this.buffers.get(vb.buffer_id));
      }
      if (rp.draw_indirect) {
        this.renderPassObjects[i].indirectBuffer = this.buffers.get(rp.draw_indirect);
      }
      if (rp.index_buffer_id) {
        this.renderPassObjects[i].indexBuffer = this.buffers.get(rp.index_buffer_id);
      }
    }
  }

  // =========================================================================
  // Select (object-id / pick) pass
  // =========================================================================

  /**
   * Lazily build a "select" render pipeline for every pass that declared a
   * select shader. It reuses the pass's explicit bind-group layout (so the
   * pass's existing bind group is valid as-is) and renders the SELECT_PIPELINE
   * shader variant into an rgba32uint object-id target with a non-MSAA depth
   * buffer. Rebuilt automatically after update()/_createRenderPipelines, which
   * replace renderPassObjects (selectPipeline resets to null).
   */
  _ensureSelectPipelines() {
    if (!this.renderPassObjects) return;
    const device = this.device;
    for (const po of this.renderPassObjects) {
      if (po.selectPipeline === 'failed') continue;  // don't retry a bad pass every select
      if (po.selectPipeline || !po.selectShader || !po.selectEntryPoint) continue;
      try {
        const key = JSON.stringify(['select', po.selectShader, po.layoutEntries, po.vertexEntryPoint,
          po.selectEntryPoint, po.vertexBufferLayouts, po.topology, po.depthBias, po.depthBiasSlopeScale]);
        po.selectPipeline = cachedPipeline(device, key, () => {
          const module = device.createShaderModule({ code: po.selectShader, label: po.id + '-select' });
          const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [po.bindGroupLayout] });
          return device.createRenderPipeline({
            layout: pipelineLayout,
            vertex: { module, entryPoint: po.vertexEntryPoint, buffers: po.vertexBufferLayouts },
            // Integer (uint) targets cannot blend.
            fragment: { module, entryPoint: po.selectEntryPoint, targets: [{ format: SELECT_FORMAT }] },
            primitive: { topology: po.topology },
            // Always write/test depth so the front-most object wins per pixel,
            // even for passes that are transparent in the visible render.
            depthStencil: {
              format: DEPTH_FORMAT,
              depthWriteEnabled: true,
              depthCompare: 'less',
              depthBias: po.depthBias || 0,
              depthBiasSlopeScale: po.depthBiasSlopeScale || 0,
            },
            multisample: { count: 1 },
            label: po.id + '-select',
          });
        });
      } catch (e) {
        console.warn('[engine] select pipeline build failed for', po.id, e && (e.message || e));
        po.selectPipeline = 'failed';
      }
    }
  }

  /**
   * Live-mode hook: render the object-id / pick buffer into host-owned textures.
   *
   * The host (Python Scene._do_select / get_position) owns the select color +
   * depth textures and reads a pixel back itself; we just populate them. Unlike
   * the host's own Python select path, this reuses every pass's real GPU
   * buffers — including the ones the compute DAG filled (clip cross-section
   * cut_trigs + its indirect draw count, surface/clip vectors, …) — so the pick
   * buffer matches exactly what is drawn on screen. colorTexture must be
   * SELECT_FORMAT; depthTexture must be DEPTH_FORMAT; both non-MSAA and the same
   * size as the canvas.
   */
  // Leave a render pass out of (or back into) picking, without rebuilding pipelines.
  // Kept by id, so it also holds for passes still being built (pipelines are created async).
  setSelectable(id, on) {
    if (!this._selectOff) this._selectOff = new Set();
    if (on) this._selectOff.delete(id); else this._selectOff.add(id);
  }

  /**
   * Ctrl gestures on the clipping plane of the panel's Clipping folder (as in ngsolve_gui):
   * left drag rotates the normal in view space, right drag / wheel move the offset,
   * double click centers the plane at the clicked point. False without that folder.
   */
  /** World direction pointing from the scene towards the viewer. */
  viewDirection() {
    const m = this.camera.transform._mat;
    const d = [m[8], m[9], m[10]];
    const l = Math.hypot(...d) || 1;
    return { x: d[0] / l, y: d[1] / l, z: d[2] / l };
  }

  _clippingGesture(type, data) {
    const clip = this.guiFolders && this.guiFolders['Clipping'];
    if (!clip || !('normal' in clip.vars) || !('cx' in clip.vars)) return false;
    const v = clip.vars;
    const m = this.camera.transform._mat;
    // world size of a unit in view space, scales the offset steps with the zoom
    const r = 1 / (this.camera.transform._currentScale() || 1);
    if (type === 'wheel') {
      clip.set({ offset: v.offset + data.deltaY * 0.0005 * r });
    } else if (type === 'drag') {
      if (data.buttons & 2) clip.set({ offset: v.offset + data.dy * 0.0002 * r });
      if (data.buttons & 1) {
        const a = 0.3 * data.dy * DEG2RAD, b = 0.3 * data.dx * DEG2RAD;
        const n = [v.normal.x, v.normal.y, v.normal.z];
        // to view space, rotate like Transform.rotate(a, b), back with the transpose
        let p = [0, 1, 2].map((i) => m[i * 4] * n[0] + m[i * 4 + 1] * n[1] + m[i * 4 + 2] * n[2]);
        p = [Math.cos(b) * p[0] + Math.sin(b) * p[2], p[1], -Math.sin(b) * p[0] + Math.cos(b) * p[2]];
        p = [p[0], Math.cos(a) * p[1] - Math.sin(a) * p[2], Math.sin(a) * p[1] + Math.cos(a) * p[2]];
        const w = [0, 1, 2].map((j) => m[j] * p[0] + m[4 + j] * p[1] + m[8 + j] * p[2]);
        const l = Math.hypot(...w) || 1;
        clip.set({ normal: { x: w[0] / l, y: w[1] / l, z: w[2] / l } });
      }
    } else if (type === 'dblclick') {
      this.pickPosition(data.x, data.y).then((pos) => {
        if (pos) clip.set({ cx: pos[0], cy: pos[1], cz: pos[2], offset: 0 });
      });
    } else {
      return false;
    }
    return true;
  }

  /** World position of the drawn surface under CSS pixel (x, y) of the canvas, or null. */
  async pickPosition(x, y) {
    if (!this.device || !this.camera._mvp || this._picking) return null;
    const w = this.width, h = this.height;
    const rect = this.canvas.getBoundingClientRect();
    const px = Math.floor(x * w / rect.width), py = Math.floor(y * h / rect.height);
    if (!w || !h || px < 0 || py < 0 || px >= w || py >= h) return null;
    this._picking = true;
    try {
      const device = this.device;
      if (!this._pickTex || this._pickTex.width !== w || this._pickTex.height !== h) {
        if (this._pickTex) { this._pickTex.destroy(); this._pickDepth.destroy(); }
        this._pickTex = device.createTexture({ size: [w, h], format: SELECT_FORMAT,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        this._pickDepth = device.createTexture({ size: [w, h], format: DEPTH_FORMAT,
          usage: GPUTextureUsage.RENDER_ATTACHMENT });
      }
      this.renderSelectInto(this._pickTex, this._pickDepth);
      const buf = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: this._pickTex, origin: { x: px, y: py } },
        { buffer: buf, bytesPerRow: 256 }, [1, 1]);
      device.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(buf.getMappedRange().slice(0));
      buf.destroy();
      if (!data[0]) return null;
      const z = new Float32Array(data.buffer)[1];
      const inv = mat4Inv(this.camera._mvp);
      const q = [2 * (px + 0.5) / w - 1, 1 - 2 * (py + 0.5) / h, z, 1];
      const p = [0, 1, 2, 3].map((i) => inv[i * 4] * q[0] + inv[i * 4 + 1] * q[1] + inv[i * 4 + 2] * q[2] + inv[i * 4 + 3] * q[3]);
      return [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
    } finally {
      this._picking = false;
    }
  }

  renderSelectInto(colorTexture, depthTexture) {
    if (!this.device || !this.computeDAG) return;
    if (!colorTexture || !depthTexture) return;
    this._ensureSelectPipelines();

    const device = this.device;
    const encoder = device.createCommandEncoder();

    // Do NOT run the compute DAG here. The on-screen render loop owns the
    // execute()→processReadbacks() convergence cycle for count-then-fill passes
    // (clip cross-section, surface/clip vectors); running execute() out-of-band
    // from this hover-triggered path consumes the dirty set, bumps generation
    // counters and schedules readbacks at the wrong time, breaking that
    // convergence (vectors stop drawing, stale geometry appears mid-gesture).
    // The select pass only reads the already-filled buffers, so reuse them
    // as-is — the latest on-screen frame has populated them.

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colorTexture.createView(),
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
      }],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 1.0,
      },
    });

    for (const po of this.renderPassObjects) {
      if (po.enabled === false || (this._selectOff && this._selectOff.has(po.id)) || !po.selectPipeline || po.selectPipeline === 'failed') continue;
      pass.setPipeline(po.selectPipeline);
      pass.setBindGroup(0, po.bindGroup);
      if (po.vertexBufferRefs) {
        for (let i = 0; i < po.vertexBufferRefs.length; i++) {
          pass.setVertexBuffer(i, po.vertexBufferRefs[i]);
        }
      }
      if (po.indexBuffer) {
        pass.setIndexBuffer(po.indexBuffer, po.indexFormat);
      }
      if (po.drawIndirect && po.indexBuffer) {
        pass.drawIndexedIndirect(po.indirectBuffer, 0);
      } else if (po.drawIndirect) {
        pass.drawIndirect(po.indirectBuffer, 0);
      } else if (po.indexBuffer) {
        pass.drawIndexed(po.vertexCount, po.instanceCount);
      } else {
        pass.draw(po.vertexCount, po.instanceCount);
      }
    }

    pass.end();
    device.queue.submit([encoder.finish()]);

    // Return the exact camera transform the depth was rendered with, so the
    // host reconstructs pick positions with a matching model_view_projection.
    // (Browser-side zoom/pan reach the host's camera mirror only via the
    // debounced on_camera_changed, so without this the host's matrix can lag
    // the rendered depth and pick coordinates come out mis-scaled.)
    return {
      matrix: Array.from(this.camera.transform._mat),
      center: Array.from(this.camera.transform._center),
    };
  }

  // =========================================================================
  // Render
  // =========================================================================

  /**
   * Coalesced render entry point. Many render requests within a single frame
   * (e.g. dragging the clipping plane fires a mousemove + scene.render() per
   * event, each marking the clipping compute pass dirty) collapse into one
   * requestAnimationFrame, so the compute DAG + render pass run at most once
   * per frame instead of once per event.
   *
   * Callers that need the actual frame to run (capture, readback) still work:
   * a frame is guaranteed to be scheduled, and capture requests / readbacks are
   * processed when it runs.
   */
  render() {
    if (this._headless) { this._renderNow(); return; }
    if (this._renderScheduled) return;
    if (typeof requestAnimationFrame === 'undefined') { this._renderNow(); return; }
    this._renderScheduled = true;
    requestAnimationFrame(() => {
      this._renderScheduled = false;
      this._renderNow();
    });
  }

  _renderNow(captureTarget = null, autoReadback = true) {
    if (!this.device || !this.context) return;
    if (this.width === 0 || this.height === 0) return;
    if (this._updating) return;

    const target = captureTarget || (this._headless ? this._ensureCaptureTexture() : null);
    let canvasTexture = target;
    if (!canvasTexture) {
      // the context may be unconfigured by now (view unmounted, device reset)
      try {
        canvasTexture = this.context.getCurrentTexture();
      } catch (e) {
        return;
      }
    }

    const device = this.device;
    const encoder = device.createCommandEncoder();

    // Run compute passes
    this.computeDAG.execute(device, encoder, this.buffers);

    // Reconcile our MSAA/depth attachments to the ACTUAL swapchain size. The
    // canvas backing store (which getCurrentTexture() follows) is also resized by
    // the host (Python Canvas.resize) on layout changes, independently of our
    // handleResize(). Between those two events a frame would mix a fresh
    // swapchain with a stale-size MSAA target — WebGPU rejects the whole command
    // buffer ("resolve target size does not match the other attachments" + a
    // flood of "[Invalid CommandBuffer]"). Recreating on mismatch here makes the
    // render pass self-consistent every frame, whoever triggered the resize.
    if (!this.msaaTexture
        || this.msaaTexture.width !== canvasTexture.width
        || this.msaaTexture.height !== canvasTexture.height) {
      const w = canvasTexture.width, h = canvasTexture.height;
      if (this.depthTexture) this.depthTexture.destroy();
      if (this.msaaTexture) this.msaaTexture.destroy();
      this.depthTexture = device.createTexture({
        size: [w, h], format: DEPTH_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT, sampleCount: SAMPLE_COUNT,
        label: 'depth',
      });
      this.msaaTexture = device.createTexture({
        size: [w, h], format: this.canvasFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT, sampleCount: SAMPLE_COUNT,
        label: 'msaa',
      });
      this.width = w; this.height = h;
      this._updateCameraBuffer();   // refresh aspect/width/height for the new size
    }

    const renderPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTexture.createView(),
        resolveTarget: (target || canvasTexture).createView(),
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: this.clearColor || LIGHT_CLEAR_COLOR,
      }],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
        depthClearValue: 1.0,
      },
    });

    for (const pass of this.renderPassObjects) {
      if (pass.enabled === false) continue;
      renderPass.setPipeline(pass.pipeline);
      renderPass.setBindGroup(0, pass.bindGroup);
      if (pass.vertexBufferRefs) {
        for (let i = 0; i < pass.vertexBufferRefs.length; i++) {
          renderPass.setVertexBuffer(i, pass.vertexBufferRefs[i]);
        }
      }
      if (pass.indexBuffer) {
        renderPass.setIndexBuffer(pass.indexBuffer, pass.indexFormat);
      }
      if (pass.drawIndirect && pass.indexBuffer) {
        // Indexed geometry (e.g. arrow glyphs) with a GPU-computed instance
        // count: 5-u32 indirect buffer filled by the countThenFill pass.
        renderPass.drawIndexedIndirect(pass.indirectBuffer, 0);
      } else if (pass.drawIndirect) {
        renderPass.drawIndirect(pass.indirectBuffer, 0);
      } else if (pass.indexBuffer) {
        renderPass.drawIndexed(pass.vertexCount, pass.instanceCount);
      } else {
        renderPass.draw(pass.vertexCount, pass.instanceCount);
      }
    }

    renderPass.end();

    // If a captureNextFrame() is pending, copy the resolved canvas texture
    // into a staging buffer before submission.
    let pendingCaptures = null;
    let captureBuffer = null;
    let captureMeta = null;
    if (this._frameCaptureRequests && this._frameCaptureRequests.length) {
      pendingCaptures = this._frameCaptureRequests;
      this._frameCaptureRequests = [];
      const w = canvasTexture.width;
      const h = canvasTexture.height;
      const bpp = _bytesPerPixel(this.canvasFormat) || 4;
      const bytesPerRow = Math.ceil((w * bpp) / 256) * 256;
      captureBuffer = device.createBuffer({
        size: bytesPerRow * h,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'frame-capture',
      });
      encoder.copyTextureToBuffer(
        { texture: canvasTexture },
        { buffer: captureBuffer, bytesPerRow, rowsPerImage: h },
        [w, h, 1],
      );
      captureMeta = { width: w, height: h, bytesPerRow, format: this.canvasFormat };
    }

    device.queue.submit([encoder.finish()]);

    if (pendingCaptures) {
      captureBuffer.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Uint8Array(captureBuffer.getMappedRange()).slice();
        captureBuffer.unmap();
        captureBuffer.destroy();
        // Strip row padding so callers get tight width*bpp*height bytes.
        const { width, height, bytesPerRow, format } = captureMeta;
        const bpp = _bytesPerPixel(format) || 4;
        const tight = new Uint8Array(width * height * bpp);
        for (let y = 0; y < height; y++) {
          tight.set(src.subarray(y * bytesPerRow, y * bytesPerRow + width * bpp), y * width * bpp);
        }
        // Resolve with the raw ArrayBuffer so the websocket bridge transfers
        // the bytes via its dedicated buffer channel rather than serializing
        // a typed-array proxy.
        for (const resolve of pendingCaptures) resolve({ data: tight.buffer, width, height, format });
      });
    }

    // Async readback for count-then-fill passes. Skipped when a caller drives
    // the readbacks itself (settle()) to converge synchronously.
    if (autoReadback) {
      this.computeDAG.processReadbacks(this.device, this.buffers, () => {
        this._rebuildRenderBindGroups();
        this.render();
      });
    }
  }

  // =========================================================================
  // Resize
  // =========================================================================

  _onResize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.round(rect.width * dpr);
    const h = Math.round(rect.height * dpr);
    if (w === this.width && h === this.height) return;
    if (w === 0 || h === 0) return;

    this.canvas.width = w;
    this.canvas.height = h;
    this.width = w;
    this.height = h;

    // Recreate depth and MSAA textures
    this.depthTexture.destroy();
    this.msaaTexture.destroy();
    this._createDepthAndMSAA();

    this._updateCameraBuffer();
    this.render();
  }

  // =========================================================================
  // Helpers
  // =========================================================================

  /** Convert string-keyed bindings dict to int-keyed object */
  _intKeyBindings(bindings) {
    const out = {};
    for (const [k, v] of Object.entries(bindings)) out[parseInt(k)] = v;
    return out;
  }

  _isDarkMode() {
    try {
      // Prefer explicit page-level theme (e.g. pydata-sphinx-theme toggle)
      const htmlTheme = document.documentElement && document.documentElement.dataset && document.documentElement.dataset.theme;
      if (htmlTheme === 'dark') return true;
      if (htmlTheme === 'light') return false;
      const body = document.body;
      // JupyterLab / Notebook 7
      const jp = body && body.dataset.jpThemeLight;
      if (jp === 'true') return false;
      if (jp === 'false') return true;
      // VS Code notebook outputs
      if (body && body.classList.contains('vscode-light')) return false;
      if (body && (body.classList.contains('vscode-dark') || body.classList.contains('vscode-high-contrast'))) return true;
      // Fall back to OS-level preference
      return !!(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    } catch {
      return false;
    }
  }

  _applyTheme() {
    const dark = this._isDarkMode();
    this._dark = dark;
    if (typeof document !== 'undefined' && !document.getElementById('wgpu-theme-style')) {
      const style = document.createElement('style');
      style.id = 'wgpu-theme-style';
      style.textContent = _THEME_CSS;
      document.head.appendChild(style);
    }
    const root = this.canvas && this.canvas.parentElement;
    if (root && root !== document.body) {
      root.classList.toggle('wgpu-dark', dark);
      root.classList.toggle('wgpu-light', !dark);
    }
    const ov = this._clearColorOverride;
    this.clearColor = ov
      ? { r: ov[0], g: ov[1], b: ov[2], a: ov.length > 3 ? ov[3] : 1.0 }
      : (dark ? DARK_CLEAR_COLOR : LIGHT_CLEAR_COLOR);
    if (this.canvas && this.canvas.style) {
      this.canvas.style.backgroundColor = ov
        ? `rgb(${Math.round(ov[0] * 255)},${Math.round(ov[1] * 255)},${Math.round(ov[2] * 255)})`
        : (dark ? DARK_CANVAS_BG : LIGHT_CANVAS_BG);
    }
    // Update colorbar background color to match theme
    if (this.scene && this.scene.theme && this.scene.theme.buffer_id) {
      const buf = this.buffers && this.buffers.get(this.scene.theme.buffer_id);
      if (buf) {
        const c = this.clearColor;
        this.device.queue.writeBuffer(buf, 16, new Float32Array([c.r, c.g, c.b]));
      }
    }
    if (this.scene && this.scene.theme && Array.isArray(this.scene.theme.label_buffers)) {
      const c = this.clearColor;
      const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
      const labelColor = Float32Array.from(lum < 0.5 ? DARK_LABEL_COLOR : LIGHT_LABEL_COLOR);
      for (const lb of this.scene.theme.label_buffers) {
        if (!lb || !lb.buffer_id) continue;
        const buf = this.buffers && this.buffers.get(lb.buffer_id);
        if (buf) this.device.queue.writeBuffer(buf, lb.offset | 0, labelColor);
      }
    }
  }

  _setupThemeObserver() {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    this._themeMediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
    this._onThemeChange = () => {
      this._applyTheme();
      this.render();
    };
    if (this._themeMediaQuery.addEventListener) {
      this._themeMediaQuery.addEventListener('change', this._onThemeChange);
    } else if (this._themeMediaQuery.addListener) {
      this._themeMediaQuery.addListener(this._onThemeChange);
    }
    // Also observe page theme attributes (pydata-sphinx-theme, JupyterLab, VS Code)
    if (document.documentElement && typeof MutationObserver !== 'undefined') {
      this._themeAttrObserver = new MutationObserver(() => {
        // body classes also change for other reasons (e.g. drag cursors)
        if (this._isDarkMode() === this._dark) return;
        this._applyTheme();
        this.render();
      });
      this._themeAttrObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme'],
      });
      if (document.body) {
        this._themeAttrObserver.observe(document.body, {
          attributes: true,
          attributeFilter: ['data-jp-theme-light', 'class'],
        });
      }
    }
  }

  _teardownThemeObserver() {
    if (!this._themeMediaQuery || !this._onThemeChange) return;
    if (this._themeMediaQuery.removeEventListener) {
      this._themeMediaQuery.removeEventListener('change', this._onThemeChange);
    } else if (this._themeMediaQuery.removeListener) {
      this._themeMediaQuery.removeListener(this._onThemeChange);
    }
    this._themeMediaQuery = null;
    this._onThemeChange = null;
    if (this._themeAttrObserver) {
      this._themeAttrObserver.disconnect();
      this._themeAttrObserver = null;
    }
  }

  dispose() {
    if (this._resizeObserver) this._resizeObserver.disconnect();
    if (this._camNotifyTimer) { clearTimeout(this._camNotifyTimer); this._camNotifyTimer = null; }
    if (this._camSettleTimer) { clearTimeout(this._camSettleTimer); this._camSettleTimer = null; }
    this._teardownThemeObserver();
    if (this.input) this.input.dispose();
    if (this.interactions) this.interactions.dispose();
    if (this._pickTex) { this._pickTex.destroy(); this._pickDepth.destroy(); this._pickTex = null; }
    if (this.toolbar) this.toolbar.dispose();
    if (this.depthTexture) this.depthTexture.destroy();
    if (this.msaaTexture) this.msaaTexture.destroy();
    // In live mode the host owns buffers/textures/samplers and the device.
    if (this.mode !== 'live') {
      for (const buf of this.buffers.values()) buf.destroy();
      for (const tex of this.textures.values()) tex.destroy();
      if (this.device) this.device.destroy();
    } else if (this.computeDAG) {
      // Live mode: the host owns the buffers/textures it supplied and frees
      // them itself (Python GC -> deferred flush_pending_destroys). But buffers
      // the ENGINE created — countThenFill compute outputs it resized, plus
      // indirect/staging/cap scratch — have no Python wrapper, so free them
      // here or they leak each time a live scene is discarded.
      this.computeDAG.dispose(this.buffers);
    }
  }
}

// ---------------------------------------------------------------------------
// Helpers shared by createLive
// ---------------------------------------------------------------------------

/** Accept either a Map or a plain object and return a Map. */
function _toMap(x) {
  if (!x) return new Map();
  if (x instanceof Map) return x;
  return new Map(Object.entries(x));
}

/** Recover buffer usage category from the id prefix used by BufferRegistry. */
function _usageFromId(id) {
  if (id.startsWith('uniform_'))  return 'uniform';
  if (id.startsWith('storage_'))  return 'storage';
  if (id.startsWith('vertex_'))   return 'vertex';
  if (id.startsWith('index_'))    return 'index';
  if (id.startsWith('indirect_')) return 'indirect';
  return 'storage';
}

// ---------------------------------------------------------------------------
// Texture format → bytes per pixel
// ---------------------------------------------------------------------------

function _bytesPerPixel(format) {
  const map = {
    'rgba8unorm': 4, 'rgba8snorm': 4, 'rgba8uint': 4, 'rgba8sint': 4,
    'bgra8unorm': 4, 'rg32float': 8, 'rgba16float': 8, 'rgba32float': 16,
    'r8unorm': 1, 'r16float': 2, 'r32float': 4, 'rg8unorm': 2, 'rg16float': 4,
  };
  return map[format] || 4;
}

// webgpuSetLowPower/webgpuSetHighPerformance let a user override the adapter
// choice from the browser's JS console. webgpuSelectDevice is the entry point
// the host runtime (Python) calls so it picks a device by the same rules as
// RenderEngine.init(); webgpuProbeDevice is exposed alongside it for debugging.
if (typeof globalThis !== 'undefined') {
  globalThis.webgpuSetLowPower = webgpuSetLowPower;
  globalThis.webgpuSetHighPerformance = webgpuSetHighPerformance;
  globalThis.webgpuSelectDevice = webgpuSelectDevice;
  globalThis.webgpuSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
}

export { RenderEngine, webgpuSetLowPower, webgpuSetHighPerformance, webgpuSelectDevice };

// ---------------------------------------------------------------------------
// Progress panel over a canvas, for slow first renders (data preparation on the
// host, shader compilation). Only appears if it isn't hidden within PROGRESS_DELAY_MS.
// ---------------------------------------------------------------------------
const PROGRESS_DELAY_MS = 500;
const _progressPanels = new WeakMap();

function webgpuShowProgress(canvas, title, detail, fraction) {
  if (typeof document === 'undefined' || !canvas || !canvas.getBoundingClientRect) return;
  let p = _progressPanels.get(canvas);
  if (!p) {
    if (!document.getElementById('webgpu-progress-style')) {
      const style = document.createElement('style');
      style.id = 'webgpu-progress-style';
      style.textContent = '@keyframes webgpu-progress-spin { to { transform: rotate(360deg); } }';
      document.head.appendChild(style);
    }
    const el = document.createElement('div');
    el.style.cssText = 'position:fixed;transform:translate(-50%,-50%);padding:14px 20px;border-radius:8px;'
      + 'background:rgba(30,30,30,0.85);color:#fff;font:14px sans-serif;pointer-events:none;z-index:1000;'
      + 'display:none;align-items:center;gap:14px;box-shadow:0 2px 12px rgba(0,0,0,0.4)';
    const spinner = document.createElement('div');
    spinner.style.cssText = 'width:22px;height:22px;border:3px solid rgba(255,255,255,0.3);border-top-color:#fff;'
      + 'border-radius:50%;animation:webgpu-progress-spin 0.8s linear infinite;flex:none';
    const text = document.createElement('div');
    const titleEl = document.createElement('div');
    titleEl.style.fontWeight = 'bold';
    const detailEl = document.createElement('div');
    detailEl.style.cssText = 'font-size:12px;opacity:0.8;margin-top:2px';
    const bar = document.createElement('div');
    bar.style.cssText = 'height:4px;margin-top:6px;border-radius:2px;background:rgba(255,255,255,0.25);width:180px';
    const fill = document.createElement('div');
    fill.style.cssText = 'height:100%;border-radius:2px;background:#fff;width:0;transition:width 0.2s';
    bar.appendChild(fill);
    text.append(titleEl, detailEl, bar);
    el.append(spinner, text);
    document.body.appendChild(el);
    p = { el, titleEl, detailEl, bar, fill };
    p.timer = setTimeout(() => { p.el.style.display = 'flex'; _placeProgress(canvas, p); }, PROGRESS_DELAY_MS);
    _progressPanels.set(canvas, p);
  }
  p.titleEl.textContent = title || '';
  p.detailEl.textContent = detail || '';
  const known = typeof fraction === 'number' && isFinite(fraction);
  p.bar.style.display = known ? 'block' : 'none';
  if (known) p.fill.style.width = `${100 * Math.min(Math.max(fraction, 0), 1)}%`;
  _placeProgress(canvas, p);
}

function _placeProgress(canvas, p) {
  const r = canvas.getBoundingClientRect();
  p.el.style.left = `${r.left + r.width / 2}px`;
  p.el.style.top = `${r.top + r.height / 2}px`;
}

function webgpuHideProgress(canvas) {
  const p = canvas && _progressPanels.get(canvas);
  if (!p) return;
  clearTimeout(p.timer);
  p.el.remove();
  _progressPanels.delete(canvas);
}

if (typeof window !== 'undefined') {
  window.webgpuShowProgress = webgpuShowProgress;
  window.webgpuHideProgress = webgpuHideProgress;
}
