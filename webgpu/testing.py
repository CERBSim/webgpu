"""Reusable pytest infrastructure for WebGPU visual regression tests.

Downstream packages use this by adding to their conftest.py::

    pytest_plugins = ["webgpu.testing"]

Then configure output/baseline dirs on the webgpu_env fixture::

    @pytest.fixture(scope="session", autouse=True)
    def _configure_dirs(webgpu_env):
        webgpu_env.output_dir = Path(__file__).parent / "output"
        webgpu_env.baseline_dir = Path(__file__).parent / "baselines"

Provided fixtures:
    _playwright   – session-scoped Playwright instance
    browser       – session-scoped headless Chromium with WebGPU
    page          – per-test fresh browser page
    webgpu_env    – session-scoped full WebGPU environment (WS bridge + browser)
"""

import base64
import importlib
import os
import shutil
import tempfile
import threading
from contextlib import contextmanager
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

CHROMIUM_WEBGPU_ARGS = [
    "--no-sandbox",
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan,UnsafeWebGPU",
    "--use-vulkan=native",
    "--ignore-gpu-blocklist",
    "--disable-dev-shm-usage",
    "--enable-dawn-features=allow_unsafe_apis,disable_adapter_blocklist",
]

UPDATE_BASELINES = os.environ.get("UPDATE_BASELINES", "") == "1"

_READBACK_JS = """
window._doReadback = async (device, texture, width, height) => {
    const bytesPerPixel = 4;
    const bytesPerRow = Math.ceil(width * bytesPerPixel / 256) * 256;
    const size = bytesPerRow * height;

    const buffer = device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'readback',
    });

    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
        { texture },
        { buffer, bytesPerRow },
        [width, height, 1],
    );
    device.queue.submit([encoder.finish()]);

    await buffer.mapAsync(GPUMapMode.READ, 0, size);
    const mapped = new Uint8Array(buffer.getMappedRange(0, size));

    let binary = '';
    const chunkSize = 8192;
    for (let i = 0; i < mapped.length; i += chunkSize) {
        const chunk = mapped.subarray(i, Math.min(i + chunkSize, mapped.length));
        binary += String.fromCharCode.apply(null, chunk);
    }

    buffer.unmap();
    buffer.destroy();

    return btoa(binary);
};
"""

_test_scene_counter = [0]


def _find_link_js():
    """Locate link.js from the installed webgpu package."""
    spec = importlib.util.find_spec("webgpu")
    if spec is None:
        raise RuntimeError("webgpu package not installed")
    if spec.submodule_search_locations:
        pkg_dir = Path(spec.submodule_search_locations[0])
    elif spec.origin:
        pkg_dir = Path(spec.origin).parent
    else:
        raise RuntimeError("Cannot locate webgpu package directory")
    link_js = pkg_dir / "link" / "link.js"
    if not link_js.exists():
        raise FileNotFoundError(f"link.js not found at {link_js}")
    return link_js


def _make_test_html(ws_port, ws_token, link_js_content):
    """Generate HTML with canvas and websocket connection to Python."""
    inline_js = link_js_content.replace("export ", "")
    from webgpu.engine import engine_js
    return f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>webgpu test</title></head>
<body style="margin:0;background:#222;">
<div id="__webgpu_container"></div>
<script>
{inline_js}
window.__crosslink = WebsocketLink('ws://127.0.0.1:{ws_port}?token={ws_token}');
{engine_js}
{_READBACK_JS}
</script>
</body>
</html>"""


def _patched_init_html(scene, width, height, flex=None):
    from webgpu.renderer import Renderer
    from webgpu.scene import Scene as WScene

    if isinstance(scene, Renderer):
        scene = [scene]
    if isinstance(scene, list):
        scene = WScene(scene)
    id_ = f"__webgpu_{_test_scene_counter[0]}_"
    _test_scene_counter[0] += 1
    return scene, id_


class _QuietHTTPHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def readback_scene(scene):
    """Read back a scene's current rendered frame as an HxWx4 RGBA array.

    Uses the JS render engine (the default backend): it renders into an
    offscreen capture target and the texture is read back on the JS side via
    ``window._doReadback`` (which the test page must provide — see
    :data:`_READBACK_JS`).  Falls back to the legacy Python render path
    (render to ``target_texture`` + read it back) when no engine is active.

    Reusable outside this module (e.g. by ngapp's e2e helpers) so the readback
    lives in one place.
    """
    import numpy as np

    from webgpu import platform

    engine = getattr(scene, "_js_engine", None)
    if engine is None and getattr(scene, "_use_js_engine", False):
        try:
            scene._install_live_engine()
            engine = getattr(scene, "_js_engine", None)
        except Exception as e:
            print(f"warning: JS engine install failed, using Python path: {e}")
            engine = None

    if engine is not None:
        engine.enableHeadlessCapture()
        engine.whenIdle()
        w, h = scene.canvas.width, scene.canvas.height
        fmt = str(scene.canvas.format)
        # count-then-fill renderers (e.g. clipping) size their output buffer
        # reactively: a render's async counter readback resizes the buffer and
        # the next render fills it. That readback only progresses when the GPU
        # queue is ticked, so a plain wait isn't enough over the bridge — pump a
        # tiny readback after each render to drive it to convergence before we
        # capture (matches the interactive path, where the lag is not noticeable).
        for _ in range(5):
            engine.render()
            platform.js._doReadback(scene.device.handle, engine.captureTexture(), 8, 8)
        tex = engine.captureTexture()
    else:
        # Ensure target_texture reflects current scene state.
        with scene._render_mutex:
            scene._render_objects(to_canvas=False)
        tex = scene.canvas.target_texture
        w, h = tex.width, tex.height
        fmt = str(tex.format)

    bytes_per_row = (w * 4 + 255) // 256 * 256
    b64_data = platform.js._doReadback(scene.device.handle, tex, w, h)

    raw = base64.b64decode(b64_data)
    data = np.frombuffer(raw, dtype=np.uint8).reshape((h, bytes_per_row // 4, 4))
    data = data[:, :w, :]
    if fmt == "bgra8unorm":
        data = data[:, :, [2, 1, 0, 3]]
    return data


# ---------------------------------------------------------------------------
# WebGPUTestEnv – helpers available via the webgpu_env fixture
# ---------------------------------------------------------------------------

class WebGPUTestEnv:
    """Helpers for tests that use the webgpu connection.

    Set ``output_dir`` and ``baseline_dir`` before calling methods that
    need them (``screenshot``, ``assert_matches_baseline``).
    """

    def __init__(self, page, wj, platform):
        self.page = page
        self.wj = wj
        self.platform = platform
        self.output_dir = None
        self.baseline_dir = None

    def ensure_canvas(self, width=600, height=600):
        """Inject a <canvas> matching the next wj.Draw() counter.  Returns canvas_id."""
        counter = _test_scene_counter[0]
        cid = f"__webgpu_{counter}_canvas"
        gid = f"__webgpu_{counter}_lilgui"
        self.page.evaluate(f"""(() => {{
            const root = document.createElement('div');
            root.id = '__webgpu_{counter}_root';
            root.style.cssText = 'display:flex;';
            root.innerHTML = `
                <canvas id="{cid}" width="{width}" height="{height}"
                    style="background:#d0d0d0;width:{width}px;height:{height}px;">
                </canvas>
                <div id="{gid}" style="position:absolute;top:0;right:0;z-index:10;"></div>`;
            document.getElementById('__webgpu_container').appendChild(root);
        }})()""")
        return cid

    def screenshot(self, name, canvas_id=None):
        """Screenshot a canvas element.  Returns Path to the saved PNG."""
        assert self.output_dir, "output_dir not configured on WebGPUTestEnv"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        selector = f"#{canvas_id}" if canvas_id else "canvas"
        el = self.page.query_selector(selector)
        assert el, f"No element found for selector: {selector}"
        path = self.output_dir / f"{name}.png"
        el.screenshot(path=str(path))
        return path

    def assert_matches_baseline(self, scene, filename, *, threshold=0.01):
        """Readback a scene's rendered texture and compare against a baseline.

        Performs the full visual regression check:

        1. Asserts the scene is valid and has render objects
        2. Waits for rendering to settle
        3. Reads back the GPU texture to a PNG in ``output_dir``
        4. Compares the output against the baseline in ``baseline_dir``

        If ``UPDATE_BASELINES=1`` env-var is set, copies output -> baseline
        instead of comparing.  *threshold* is the max fraction of pixels
        allowed to differ.
        """
        import numpy as np
        from PIL import Image

        assert scene is not None
        assert len(scene.render_objects) > 0

        self.page.wait_for_timeout(500)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / filename
        self.readback_texture(scene, path)
        assert path.exists()

        assert self.baseline_dir, "baseline_dir not configured on WebGPUTestEnv"
        baseline_path = self.baseline_dir / filename

        if UPDATE_BASELINES:
            self.baseline_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, baseline_path)
            print(f"  Updated baseline: {filename}")
            return

        if not baseline_path.exists():
            pytest.skip(
                f"No baseline {filename} — run with UPDATE_BASELINES=1 to create"
            )

        out = np.array(Image.open(path))
        ref = np.array(Image.open(baseline_path))

        if out.shape != ref.shape:
            pytest.fail(f"Shape mismatch: output {out.shape} vs baseline {ref.shape}")

        diff = np.abs(out.astype(int) - ref.astype(int))
        bad_pixels = (diff.max(axis=-1) > 2).sum()  # per-channel tolerance of 2
        total = out.shape[0] * out.shape[1]
        ratio = bad_pixels / total

        if ratio > threshold:
            diff_path = self.output_dir / f"diff_{filename}"
            diff_img = np.clip(diff * 10, 0, 255).astype(np.uint8)
            Image.fromarray(diff_img).save(str(diff_path))
            pytest.fail(
                f"{ratio:.1%} pixels differ (threshold {threshold:.1%}). "
                f"Diff saved to {diff_path}"
            )

    def readback_texture(self, scene, path):
        """Read back the rendered frame and save it as a PNG at *path*."""
        from PIL import Image

        data = readback_scene(scene)
        Image.fromarray(data[:, :, :3]).save(str(path))
        return path

    def assert_min_fps(self, scene, min_fps=60, *, frames=20, warmup=5, label=None):
        """Assert a scene can render at least *min_fps* frames per second.

        This is designed to catch performance regressions (e.g. a
        CoefficientFunction being re-evaluated every frame, or an O(n²)
        loop that should be O(n)).

        Strategy
        --------
        - Renders *warmup* frames to let JIT/caches/pipelines stabilize.
        - Then renders *frames* frames and measures the **median** frame time.
        - Asserts that the median frame time is below ``1/min_fps`` seconds.
        - Uses median (not mean) so a single GC pause or scheduling hiccup
          doesn't cause a false failure.

        Choosing ``min_fps``
        --------------------
        Once a scene is initialized, rendering a frame is just submitting
        GPU commands — there is no reason for it to be slow unless something
        is being recomputed on the CPU each frame.

        - Simple/medium scenes (mesh, CF, vectors): ``min_fps=60`` (default)
        - Heavy scenes (3D + clipping, high-order, large meshes): ``min_fps=20``

        Parameters
        ----------
        scene : Scene
            The scene to render (must already be initialized with a canvas).
        min_fps : float
            Minimum acceptable frames per second (median).
        frames : int
            Number of frames to measure (after warmup).
        warmup : int
            Number of frames to discard before measurement.
        label : str, optional
            A descriptive label for the assertion error message.
        """
        import statistics
        import time

        assert scene is not None, "Scene is None"
        assert scene.canvas is not None, "Scene has no canvas"

        # Warmup: pipeline creation, shader compilation, buffer uploads
        for _ in range(warmup):
            with scene._render_mutex:
                scene._render_objects(to_canvas=False)

        # Measure individual frame times
        frame_times = []
        for _ in range(frames):
            t0 = time.perf_counter()
            with scene._render_mutex:
                scene._render_objects(to_canvas=False)
            frame_times.append(time.perf_counter() - t0)

        median_time = statistics.median(frame_times)
        measured_fps = 1.0 / median_time if median_time > 0 else float("inf")
        max_frame_time = 1.0 / min_fps

        desc = f" [{label}]" if label else ""
        assert median_time <= max_frame_time, (
            f"Scene{desc} too slow: {measured_fps:.1f} fps "
            f"(median frame {median_time*1000:.1f}ms), "
            f"minimum required: {min_fps} fps ({max_frame_time*1000:.0f}ms/frame). "
            f"Frame times: min={min(frame_times)*1000:.1f}ms, "
            f"max={max(frame_times)*1000:.1f}ms, "
            f"p90={sorted(frame_times)[int(len(frame_times)*0.9)]*1000:.1f}ms"
        )


def assert_min_fps(webgpu_env, scene, min_fps=60, *, frames=20, warmup=5, label=None):
    """Standalone convenience wrapper around WebGPUTestEnv.assert_min_fps.

    Use this in parametrized tests or when you want a functional call style::

        from webgpu.testing import assert_min_fps

        def test_my_scene(webgpu_env):
            scene = build_scene()
            assert_min_fps(webgpu_env, scene, min_fps=60, label="basic triangle")

    See :meth:`WebGPUTestEnv.assert_min_fps` for parameter docs.
    """
    webgpu_env.assert_min_fps(scene, min_fps, frames=frames, warmup=warmup, label=label)


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def _playwright():
    pw = sync_playwright().start()
    yield pw
    pw.stop()


@pytest.fixture(scope="session")
def browser(_playwright):
    b = launch_webgpu_browser(_playwright)
    yield b
    b.close()


@pytest.fixture
def page(browser):
    """Fresh browser page — no webgpu connection, for pure-JS tests."""
    p = browser.new_page()
    yield p
    p.close()


def launch_webgpu_browser(playwright):
    """Launch a headless Chromium configured for WebGPU (Vulkan/Dawn)."""
    return playwright.chromium.launch(
        channel="chrome",
        headless=False,
        args=["--headless=new"] + CHROMIUM_WEBGPU_ARGS,
    )


@contextmanager
def _open_env(browser):
    """Bring up the WS bridge + device on an existing browser, yield the env.

    Threading choreography::

        main thread                         background thread
        -----------                         -----------------
                                            platform.init() starts WS server
                                            on_server_ready() -> signals port
        receives port, writes HTML
        page.goto(test page)
          -> browser JS connects to WS ->  platform.init() unblocks
        init_device_sync()
        yield env
    """
    os.environ["WEBGPU_TESTING"] = "1"
    import webgpu.platform as platform

    # Prevent webgpu.jupyter auto-init on import
    _orig_init = platform.init
    platform.init = lambda *a, **kw: None
    import webgpu.jupyter as wj

    platform.init = _orig_init

    # Patch _init_html — we create canvas elements ourselves
    if wj._init_html is not _patched_init_html:
        wj._original_init_html = wj._init_html
    wj._init_html = _patched_init_html

    # HTTP server for the test page
    link_js_content = _find_link_js().read_text()
    tmpdir = Path(tempfile.mkdtemp(prefix="webgpu_test_"))
    handler = partial(_QuietHTTPHandler, directory=str(tmpdir))
    http_server = HTTPServer(("127.0.0.1", 0), handler)
    http_port = http_server.server_address[1]
    threading.Thread(target=http_server.serve_forever, daemon=True).start()

    # Run platform.init in background (blocks until browser connects)
    port_ready = threading.Event()
    init_done = threading.Event()
    ws_port = [None]
    init_error = [None]

    ws_token = [None]

    def on_server_ready(server):
        ws_port[0] = server.port
        ws_token[0] = server.auth_token
        port_ready.set()

    def run_init():
        try:
            platform.init(before_wait_for_connection=on_server_ready)
        except Exception as e:
            init_error[0] = e
        init_done.set()

    threading.Thread(target=run_init, daemon=True).start()
    assert port_ready.wait(timeout=10), "WS server did not start"

    # Write HTML now that we know the WS port
    (tmpdir / "index.html").write_text(
        _make_test_html(ws_port[0], ws_token[0], link_js_content)
    )

    # Navigate browser -> triggers WS connection -> unblocks platform.init
    test_page = browser.new_page()
    # Forward browser console for debugging.
    test_page.on("console", lambda msg: print(f"[browser:{msg.type}] {msg.text}"))
    test_page.on("pageerror", lambda exc: print(f"[browser:pageerror] {exc}"))
    test_page.goto(f"http://127.0.0.1:{http_port}/index.html")
    assert init_done.wait(timeout=30), "Platform init timed out (WS handshake)"
    if init_error[0]:
        raise init_error[0]

    # Initialize WebGPU device over the bridge
    from webgpu.utils import init_device_sync

    init_device_sync()

    # Flush any init intermediates so we start with a clean release queue
    import gc
    gc.collect()
    gc.collect()
    platform.link._flush_release_queue()
    import time
    time.sleep(0.1)

    try:
        yield WebGPUTestEnv(page=test_page, wj=wj, platform=platform)
    finally:
        test_page.close()
        http_server.shutdown()
        shutil.rmtree(tmpdir, ignore_errors=True)


@contextmanager
def headless_session(width=600, height=600):
    """Standalone headless WebGPU environment, usable **without pytest**.

    Launches its own Playwright + Chromium, brings up the WS bridge and device,
    and yields a :class:`WebGPUTestEnv` with a canvas ready. Lets render scripts
    live anywhere (not just under the package's test tree)::

        from webgpu.testing import headless_session
        from ngsolve_webgpu.jupyter import Draw

        with headless_session(1500, 1100) as env:
            scene = Draw(geo, width=1500, height=1100)
            env.readback_texture(scene, "out.png")
    """
    with sync_playwright() as pw:
        browser = launch_webgpu_browser(pw)
        try:
            with _open_env(browser) as env:
                if width and height:
                    env.ensure_canvas(width, height)
                yield env
        finally:
            browser.close()


@pytest.fixture(scope="session")
def webgpu_env(browser):
    """Full webgpu environment: platform + device + browser page with canvas."""
    with _open_env(browser) as env:
        yield env