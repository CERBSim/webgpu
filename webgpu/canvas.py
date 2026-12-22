from typing import Callable
import os
import threading
import time
import functools

from . import platform
from .utils import get_device, Lock
from .webgpu_api import *
from functools import wraps

_TARGET_FPS = 60

_default_clear_color = None


def set_default_clear_color(color):
    """Set the clear color used by Canvas instances created afterwards."""
    global _default_clear_color
    _default_clear_color = color


class _InstanceDebounce:
    """Descriptor that creates per-instance debounced methods.

    When used as a decorator on a method, each instance gets its own
    debounce state (lock, timer, last_call, pending) so that calls on
    different instances never interfere with each other.
    """

    def __init__(self, fn, rate_hz=60):
        self._fn = fn
        self._rate_hz = rate_hz
        self._attr = f"_debounce_{fn.__name__}"
        functools.update_wrapper(self, fn)

    def __set_name__(self, owner, name):
        self._attr = f"_debounce_{name}"

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        # Return a bound debounced callable for this instance
        state = getattr(obj, self._attr, None)
        if state is None:
            state = _DebounceState(self._fn, obj, self._rate_hz)
            object.__setattr__(obj, self._attr, state)
        return state


class _DebounceState:
    """Per-instance debounce state and callable."""

    __slots__ = ("_fn", "_obj", "_interval", "_lock", "_last_call", "_timer", "_pending")

    def __init__(self, fn, obj, rate_hz):
        self._fn = fn
        self._obj = obj
        self._interval = 1.0 / rate_hz
        self._lock = threading.RLock()
        self._last_call = 0.0
        self._timer = None
        self._pending = None

    def _original(self, *args, **kwargs):
        """Bypass debounce and call the underlying function immediately."""
        return self._fn(self._obj, *args, **kwargs)

    def _schedule(self, delay):
        self._timer = threading.Timer(delay, self._run_pending)
        self._timer.daemon = True
        self._timer.start()

    def _run_pending(self):
        with self._lock:
            if self._pending is None:
                self._timer = None
                return

            args, kwargs = self._pending
            self._pending = None
            self._last_call = time.monotonic()

        self._fn(self._obj, *args, **kwargs)

        with self._lock:
            self._timer = None
            if self._pending is not None:
                delay = max(0.0, self._interval - (time.monotonic() - self._last_call))
                self._schedule(delay)

    def __call__(self, *args, **kwargs):
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed >= self._interval and self._timer is None:
                self._last_call = now
                run_now = True
            else:
                self._pending = (args, kwargs)
                run_now = False

                if self._timer is None:
                    self._schedule(max(0.0, self._interval - elapsed))

        if run_now:
            self._fn(self._obj, *args, **kwargs)


def debounce(arg=None, *, rate_hz=60):

    if platform.is_pyodide:
      if callable(arg):
        return arg
      def _rate_limited(fn, *args, **kwargs):
        return fn

      return _rate_limited

    if callable(arg):
        return _InstanceDebounce(arg, rate_hz)

    if arg is not None:
        rate_hz = arg

    def decorate(fn):
        return _InstanceDebounce(fn, rate_hz)
    return decorate



# def debounce(arg=None):
#     def decorator(func):
#         # Render only once every 1/_TARGET_FPS seconds
#         @functools.wraps(func)
#         def debounced(obj, *args, **kwargs):
#             if not hasattr(obj, "_debounce_data"):
#                 obj._debounce_data = {}

#             fname = func.__name__
#             if obj._debounce_data.get(fname, None) is None:
#                 obj._debounce_data[fname] = _DebounceData(0, 0, None, Lock())

#             data = obj._debounce_data[fname]
#             frame_time = 1.0 / target_fps

#             def run():
#                 while True:
#                     # Call func OUTSIDE the lock to avoid deadlocks
#                     func(obj, *args, **kwargs)

#                     with data.lock:
#                         if not data.pending:
#                             data.running = False
#                             return
#                         data.pending = False
#                         elapsed = time.time() - data.t_last_frame
#                         t_wait = frame_time - elapsed
#                         if t_wait > 0:
#                             # Schedule deferred re-run to respect frame rate
#                             if platform.is_pyodide:
#                                 import asyncio
#                                 async def _rerun():
#                                     await asyncio.sleep(t_wait)
#                                     with data.lock:
#                                         data.t_last_frame = time.time()
#                                     run()
#                                 asyncio.create_task(_rerun())
#                             else:
#                                 def _deferred():
#                                     with data.lock:
#                                         data.t_last_frame = time.time()
#                                     run()
#                                 data.timer = threading.Timer(t_wait, _deferred)
#                                 data.timer.start()
#                             return
#                         data.t_last_frame = time.time()

#             def f():
#                 with data.lock:
#                     if t_call != data.t_last_call and t_call - data.t_last_frame < frame_time:
#                         return
#                     if data.running:
#                         data.pending = True
#                         return
#                     data.running = True
#                     data.t_last_frame = time.time()

#                 run()

#             with data.lock:
#                 t_call = time.time()
#                 data.t_last_call = t_call
#                 t_wait = frame_time - (t_call - data.t_last_frame)

#                 if t_wait <= 0:
#                     if data.running:
#                         data.pending = True
#                         return
#                     data.running = True
#                     data.t_last_frame = time.time()
#                     if data.timer is not None:
#                         data.timer.cancel()
#                         data.timer = None
#                 else:
#                     if data.timer is not None:
#                         data.timer.cancel()
#                     if platform.is_pyodide:
#                         import asyncio
#                         async def _runner():
#                             await asyncio.sleep(t_wait)
#                             f()
#                         asyncio.create_task(_runner())
#                     else:
#                         data.timer = threading.Timer(t_wait, f)
#                         data.timer.start()
#                     return

#             run()

#         debounced._original = func
#         return debounced



def init_webgpu(html_canvas):
    """Initialize WebGPU, create device and canvas"""
    device = get_device()
    return Canvas(device, html_canvas)


class Canvas:
    """Canvas management class, handles "global" state, like webgpu device, canvas, frame and depth buffer"""

    device: Device
    depth_format: TextureFormat
    depth_texture: Texture = None
    depth_texture_view = None
    multisample_texture: Texture = None
    multisample_texture_view = None
    multisample: MultisampleState = None
    target_texture: Texture = None
    target_texture_view = None
    select_depth_texture: Texture = None
    select_depth_texture_view = None
    select_texture: Texture = None
    select_texture_view = None

    width: int = 0
    height: int = 0

    _on_resize_callbacks: list[Callable]
    _on_update_html_canvas: list[Callable]

    _owner_count = 0

    def __init__(self, device, canvas, multisample_count=4):
        self._update_mutex = Lock()
        self._resize_gen = 0  # a resize is dropped if a newer one started
        self._html_size = None
        self.target_texture = None
        Canvas._owner_count += 1
        self._owner = f"{os.getpid()}-{Canvas._owner_count}"
        from . import utils

        utils._canvases.add(self)

        self._on_resize_callbacks = []
        self._on_update_html_canvas = []
        self._on_visibility_callbacks = []

        self._resize_observer = None
        self._intersection_observer = None

        self.device = device
        self.context = None
        self.format = platform.js.navigator.gpu.getPreferredCanvasFormat()
        self.color_target = ColorTargetState(
            format=self.format,
            blend=BlendState(
                color=BlendComponent(
                    srcFactor=BlendFactor.one,
                    dstFactor=BlendFactor.one_minus_src_alpha,
                    operation=BlendOperation.add,
                ),
                alpha=BlendComponent(
                    srcFactor=BlendFactor.one,
                    dstFactor=BlendFactor.one_minus_src_alpha,
                    operation=BlendOperation.add,
                ),
            ),
        )
        self.depth_format = TextureFormat.depth24plus

        self.select_format = TextureFormat.rgba32uint
        self.select_target = ColorTargetState(
            format=self.select_format,
        )
        self.multisample = MultisampleState(count=multisample_count)

        self.dpr = 1.0  # updated in resize(); kept as attribute for camera uniforms

        self.clear_color = (
            Color(1, 1, 1, 1) if _default_clear_color is None else _default_clear_color
        )

        self.update_html_canvas(canvas)

    def __del__(self):
        disconnect = getattr(self._resize_observer, "disconnect", None)
        if callable(disconnect):
            disconnect()
        disconnect = getattr(self._intersection_observer, "disconnect", None)
        if callable(disconnect):
            disconnect()

    def _recover_device(self):
        """Switch to the new device after a device loss: configure the html
        canvas again (textures follow with the resize)."""
        from . import utils

        self.device = utils.get_device()
        if self.canvas is not None and self._owns_html_canvas():
            self.update_html_canvas(self.canvas)

    def _owns_html_canvas(self):
        """False if another Canvas configured the html canvas since (a view
        replacing this one may reuse the element): its context is not ours to
        unconfigure."""
        try:
            return self.canvas is None or self.canvas._webgpuOwner == self._owner
        except Exception:
            return True

    def update_html_canvas(self, html_canvas):
        """Reconfigure the canvas with the current HTML canvas element. This is necessary when the HTML canvas element changes, disappears (e.g. when switching a tab) and appears again."""

        self.width = self.height = 0  # disable rendering until resize is called

        with self._update_mutex:
            self._resize_gen += 1
            if self.context is not None and self._owns_html_canvas():
                self.context.unconfigure()

            self.canvas = html_canvas
            self.destroy_textures()

            if self._resize_observer is not None:
                self._resize_observer.disconnect()
                self._resize_observer = None
            if self._intersection_observer is not None:
                self._intersection_observer.disconnect()
                self._intersection_observer = None

            if html_canvas is None:
                self.context = None
                for func in self._on_update_html_canvas:
                    func(html_canvas)
                return

            if os.environ.get("WEBGPU_EXPORTING"):
                self.context = None
            else:
                self.context = html_canvas.getContext("webgpu")
                self.context.configure(
                    {
                        "device": self.device.handle,
                        "format": self.format,
                        "alphaMode": "premultiplied",
                        "usage": TextureUsage.RENDER_ATTACHMENT | TextureUsage.COPY_DST | TextureUsage.COPY_SRC,
                    }
                )
                try:
                    html_canvas._webgpuOwner = self._owner
                except Exception:
                    pass

            def on_resize(*args):
                self.resize()

            def on_intersection(observer_entry, args):
                if observer_entry[0].isIntersecting:
                    for func in self._on_resize_callbacks:
                        func()
                for func in self._on_visibility_callbacks:
                    func(observer_entry[0].isIntersecting)

            self._resize_observer = platform.js.ResizeObserver._new(
                platform.create_proxy(on_resize, True)
            )
            self._intersection_observer = platform.js.IntersectionObserver._new(
                platform.create_proxy(on_intersection, True),
                {
                    "root": None,
                    "rootMargin": "0px",
                    "threshold": 0.01,  # Trigger when at least 10% of the canvas is visible
                },
            )

            self._resize_observer.observe(self.canvas)
            self._intersection_observer.observe(self.canvas)

            for func in self._on_update_html_canvas:
                func(html_canvas)

            self.width = self.height = 0  # force resize
            self.resize()

    def on_resize(self, func: Callable):
        self._on_resize_callbacks.append(func)

    def on_visibility(self, func: Callable):
        """Register callback for visibility changes. Called with True/False."""
        self._on_visibility_callbacks.append(func)

    def on_update_html_canvas(self, func: Callable):
        self._on_update_html_canvas.append(func)

    def save_screenshot(self, filename: str):
        raise RuntimeError(
            "canvas.save_screenshot() is no longer supported. "
            "Use scene.save_screenshot(filename) instead."
        )

    def destroy_textures(self):
        with self._update_mutex:
            for tex in [
                self.target_texture,
                self.multisample_texture,
                self.depth_texture,
                self.select_texture,
                self.select_depth_texture,
            ]:
                if tex is not None:
                    tex.destroy()
            self.target_texture = None
            self.multisample_texture = None
            self.depth_texture = None
            self.select_texture = None
            self.select_depth_texture = None
            self.target_texture_view = None
            self.multisample_texture_view = None
            self.depth_texture_view = None
            self.select_texture_view = None
            self.select_depth_texture_view = None

    @debounce(5)
    def resize(self):
        canvas = self.canvas
        if canvas is None:
            return
        rect = canvas.getBoundingClientRect()
        dpr = getattr(platform.js.window, 'devicePixelRatio', 1) or 1
        width = round(rect.width * dpr)
        height = round(rect.height * dpr)

        with self._update_mutex:
            if self.canvas is not canvas:
                return False
            self._resize_gen = gen = self._resize_gen + 1
            # the html size differs if a resize to another size is dropped here
            same = (width, height) == (self.width, self.height) == self._html_size
            if not same:
                if width == 0 or height == 0:
                    self.height = 0
                    self.width = 0
                    self.destroy_textures()
                    return False

                canvas.width = width
                canvas.height = height
                self._html_size = (width, height)
                self.dpr = dpr

        if same:
            for func in self._on_resize_callbacks:
                func()
            return False

        device = self.device
        # Every create call is a round trip to js: build the new set outside
        # the lock and swap it in at once, unless a newer resize came meanwhile.
        target = device.createTexture(
            size=[width, height, 1],
            sampleCount=1,
            format=self.format,
            usage=TextureUsage.RENDER_ATTACHMENT | TextureUsage.COPY_SRC,
            label="target",
        )
        multisample = None
        if self.multisample.count > 1:
            multisample = device.createTexture(
                size=[width, height, 1],
                sampleCount=self.multisample.count,
                format=self.format,
                usage=TextureUsage.RENDER_ATTACHMENT,
                label="multisample",
            )
        depth = device.createTexture(
            size=[width, height, 1],
            format=self.depth_format,
            usage=TextureUsage.RENDER_ATTACHMENT,
            label="depth_texture",
            sampleCount=self.multisample.count,
        )
        select = device.createTexture(
            size=[width, height, 1],
            format=self.select_format,
            usage=TextureUsage.RENDER_ATTACHMENT | TextureUsage.COPY_SRC,
            label="select",
        )
        select_depth = device.createTexture(
            size=[width, height, 1],
            format=self.depth_format,
            usage=TextureUsage.RENDER_ATTACHMENT | TextureUsage.COPY_SRC,
            label="select_depth",
        )
        textures = (target, multisample, depth, select, select_depth)
        views = [t.createView() if t is not None else None for t in textures]

        with self._update_mutex:
            if self._resize_gen != gen:
                for t in textures:
                    if t is not None:
                        t.destroy()
                return False
            self.destroy_textures()
            (self.target_texture, self.multisample_texture, self.depth_texture,
             self.select_texture, self.select_depth_texture) = textures
            (self.target_texture_view, self.multisample_texture_view, self.depth_texture_view,
             self.select_texture_view, self.select_depth_texture_view) = views
            self.width = width
            self.height = height

        for func in self._on_resize_callbacks:
            func()

    def color_attachments(self, loadOp: LoadOp):
        have_multisample = self.multisample.count > 1
        return [
            RenderPassColorAttachment(
                view=(
                    self.multisample_texture_view
                    if have_multisample
                    else self.target_texture_view
                ),
                resolveTarget=self.target_texture_view if have_multisample else None,
                clearValue=self.clear_color,
                loadOp=loadOp,
            ),
        ]

    def select_attachments(self, loadOp: LoadOp):
        return [
            RenderPassColorAttachment(
                view=self.select_texture_view,
                clearValue=Color(0, 0, 0, 0),
                loadOp=loadOp,
            ),
        ]

    def select_depth_stencil_attachment(self, loadOp: LoadOp):
        return RenderPassDepthStencilAttachment(
            self.select_depth_texture_view,
            depthClearValue=1.0,
            depthLoadOp=loadOp,
        )

    def depth_stencil_attachment(self, loadOp: LoadOp):
        return RenderPassDepthStencilAttachment(
            self.depth_texture_view,
            depthClearValue=1.0,
            depthLoadOp=loadOp,
        )
