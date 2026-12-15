import base64
import functools
import os
import time
import weakref
import zlib
from pathlib import Path

from . import platform
from .webgpu_api import *
from .webgpu_api import toJS as to_js


def time_function(func):
    """Decorator that prints the wall-clock time taken by each call to ``func``."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"{func.__qualname__} took {elapsed * 1000:.3f} ms")

    return wrapper

try:
    import pyodide.ffi
    import asyncio
    class Lock():
        def __init__(self, do: bool = False):
            self._lock = asyncio.Lock()
            self.do = do

        def __enter__(self):
            if self.do:
                pyodide.ffi.run_sync(self._lock.acquire())

        def __exit__(self, exc_type, exc, tb):
            if self.do:
                self._lock.release()

except ImportError:
    from threading import RLock

    class Lock():
        def __init__(self, do: bool = True):
            self._lock = RLock()

        def __enter__(self):
            self._lock.acquire()

        def __exit__(self, exc_type, exc, tb):
            self._lock.release()

_lock_init_device = Lock(True)
_device: Device = None
_device_unavailable_handler = None
# Set when no device can be created: reported once, later calls fail quietly.
_device_failure = None
# After a device loss the browser restarts its GPU process, which takes a while.
_LOST_DEVICE_RETRIES = 6
_device_lost_handlers = []
_device_lost_proxy = None
# Counts lost devices: GPU objects remember it, so that a new device never
# gets objects of a lost one.
device_generation = 0

# Everything that holds GPU objects and can recreate them through its update():
# renderers, data objects, canvases and scenes. Used to recover a lost device.
_gpu_owners = weakref.WeakSet()
_canvases = weakref.WeakSet()
_scenes = weakref.WeakSet()


def register_gpu_owner(obj):
    """Register an object whose GPU objects are (re)created in its update().
    After a device loss, its GPU attributes are dropped and it is marked for
    update, see reset_gpu_state. Renderers register themselves."""
    _gpu_owners.add(obj)


def _is_gpu_object(value) -> bool:
    from .webgpu_api import BaseWebGPUHandle

    if isinstance(value, BaseWebGPUHandle):
        return True
    t = type(value)
    if not (t.__name__ in ("Proxy", "JsProxy") or t.__module__.startswith(("webgpu.link", "pyodide"))):
        return False
    try:
        return str(value.constructor.name).startswith("GPU")
    except Exception:
        return False


_GPU_PACKAGES = ("webgpu", "ngsolve_webgpu")


def _reset_gpu_attributes(obj, visited):
    """Drop GPU objects in the attributes of obj and of the webgpu objects it
    holds (bindings, region visibility, ...)."""
    if id(obj) in visited or not hasattr(obj, "__dict__"):
        return
    visited.add(id(obj))
    for key, value in list(vars(obj).items()):
        if _is_gpu_object(value):
            setattr(obj, key, None)
        elif isinstance(value, (list, tuple)):
            if any(_is_gpu_object(v) for v in value):
                setattr(obj, key, type(value)())
            else:
                for v in value:
                    _reset_nested(v, visited)
        elif isinstance(value, dict):
            if any(_is_gpu_object(v) for v in value.values()):
                setattr(obj, key, {})
            else:
                for v in value.values():
                    _reset_nested(v, visited)
        else:
            _reset_nested(value, visited)
    if hasattr(obj, "_gpu_dirty"):
        obj._gpu_dirty = True
    if hasattr(obj, "_last_bindings"):
        obj._last_bindings = []


def _reset_nested(value, visited):
    from .canvas import Canvas
    from .renderer import BaseRenderer

    module = type(value).__module__ or ""
    if module.split(".")[0] not in _GPU_PACKAGES:
        return
    if isinstance(value, (Canvas, BaseRenderer)) or type(value).__name__ == "Scene":
        return  # recovered on their own
    _reset_gpu_attributes(value, visited)


def reset_gpu_state(obj, visited=None):
    """Drop the GPU objects of obj (attributes holding buffers, textures,
    pipelines, bind groups, ... and containers of them, also in the webgpu
    helper objects it holds) and mark it for update, so that its update()
    creates them again on the current device. An object can define
    reset_gpu() to do this itself."""
    custom = getattr(obj, "reset_gpu", None)
    if callable(custom):
        custom()
        return
    _reset_gpu_attributes(obj, set() if visited is None else visited)
    if hasattr(obj, "set_needs_update"):
        obj.set_needs_update()


def gpu_bytes(*objs, seen=None):
    """Bytes of the GPU buffers held by objs and the webgpu objects they hold
    (textures are not counted). Buffers with their id in ``seen`` are skipped
    and added to it."""
    from .webgpu_api import Buffer

    seen = set() if seen is None else seen
    visited = set()
    total = 0

    def walk(value):
        nonlocal total
        if isinstance(value, Buffer):
            if id(value) not in seen:
                seen.add(id(value))
                d = vars(value)
                total += d.get("_size") or d.get("_used_size") or 0
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif (type(value).__module__ or "").split(".")[0] in _GPU_PACKAGES \
                and hasattr(value, "__dict__") and id(value) not in visited:
            visited.add(id(value))
            for v in list(vars(value).values()):
                walk(v)

    for obj in objs:
        walk(obj)
    return total


def gpu_owners():
    return list(_gpu_owners)


def gpu_total():
    """Bytes of the GPU buffers of all scenes and GPU owners."""
    return gpu_bytes(*list(_scenes), *gpu_owners())


def _recover_gpu_objects():
    """After a device loss: every registered object rebuilds its GPU objects
    on a new device through its usual update path."""
    visited = set()
    for owner in list(_gpu_owners):
        try:
            reset_gpu_state(owner, visited)
        except Exception as e:
            print(f"warning: could not reset {type(owner).__name__}: {e}")
    # Scenes rebuild their renderers first: configuring a canvas again resizes
    # it, and the resize installs the scene's JS engine on the renderers.
    for scene in list(_scenes):
        try:
            scene._recover_device()
        except Exception as e:
            print(f"warning: could not recover a scene: {e}")
    for canvas in list(_canvases):
        try:
            canvas._recover_device()
        except Exception as e:
            print(f"warning: could not recover a canvas: {e}")

_POWER_PREFERENCES = ("high-performance", "low-power")


class DeviceUnavailableError(RuntimeError):
    pass


def _device_unavailable(message):
    """Report (once) that there is no WebGPU device and raise."""
    global _device_failure
    if _device_failure is None:
        _device_failure = message
        print(f"warning: {message}")
        try:
            platform.js.alert(message)
        except Exception:
            pass
    raise DeviceUnavailableError(_device_failure)


def _sleep(seconds):
    sleep = getattr(platform.js, "webgpuSleep", None)
    if sleep is not None:
        sleep(int(seconds * 1000))
    else:
        time.sleep(seconds)


def set_device_unavailable_handler(handler):
    """Register ``handler(attempt, error) -> bool``, called by
    ``init_device_sync`` when no WebGPU device can be created. Returning True
    retries the device selection, False gives up. Pass None to unregister.
    """
    global _device_unavailable_handler
    _device_unavailable_handler = handler


def on_device_lost(handler):
    """Register ``handler(reason, message)``, called when the global device is
    lost (driver reset, out of GPU memory, ...). The device is dropped first,
    so views created in the handler get a new one."""
    _device_lost_handlers.append(handler)


def _device_lost(device, info):
    global _device, device_generation
    with _lock_init_device:
        if _device is not device:
            return  # an older device, already replaced
        _device = None
        device_generation += 1
    try:
        reason, message = str(info.reason), str(info.message)
    except Exception:
        reason, message = "unknown", ""
    print(f"warning: WebGPU device lost ({reason}): {message}")
    if not os.environ.get("WEBGPU_NO_RECOVERY"):
        _recover_gpu_objects()
    for handler in list(_device_lost_handlers):
        try:
            handler(reason, message)
        except Exception as e:
            print(f"warning: device lost handler failed: {e}")


def ensure_engine_js():
    """Load the JS ``RenderEngine`` bundle into the browser if not already there.

    Some hosts (e.g. the ngapp app) don't inject it themselves. Besides
    ``RenderEngine`` the bundle also provides the adapter helpers used below
    (``webgpuSelectDevice`` and friends). Returns True if available afterwards.
    """
    if not hasattr(platform, "js") or platform.js is None:
        return False
    if getattr(platform.js, "RenderEngine", None) is not None:
        return True
    try:
        from .engine import engine_js

        doc = platform.js.document
        script = doc.createElement("script")
        script.textContent = engine_js
        doc.head.appendChild(script)
    except Exception as e:
        print(f"warning: could not inject engine_js: {e}")
        return False
    return getattr(platform.js, "RenderEngine", None) is not None


def init_device_sync(canvas=None):
    """Create the global WebGPU device.

    Adapter selection (try the preferred power preference, probe it by really
    drawing a triangle, fall back to the other one) lives in the JS engine's
    ``webgpuSelectDevice`` so the browser and this host follow identical rules.

    Args:
        canvas: Optional HTML canvas the probe renders into. Without one there
            is no swapchain to exercise, so the probe is skipped and the adapter
            is chosen by preference alone.
    """
    global _device
    with _lock_init_device:
        if _device is not None:
            return _device
        if _device_failure is not None:
            raise DeviceUnavailableError(_device_failure)

        lost = device_generation > 0
        lost_message = ("The graphics device was lost (GPU driver reset or out of "
                        "memory) and could not be restored. Please reload the page.")
        if not platform.js.navigator.gpu:
            _device_unavailable(lost_message if lost else
                                "WebGPU is not supported by this browser.")

        import os

        js = platform.js
        if not (ensure_engine_js() and getattr(js, "webgpuSelectDevice", None)):
            _device_unavailable("WebGPU engine unavailable")

        # An explicit choice pins the adapter and skips the probe. Tests do the
        # same: they run against whatever adapter the harness provides.
        explicit = os.environ.get("WEBGPU_POWER_PREFERENCE")
        if explicit not in _POWER_PREFERENCES:
            explicit = None
        if explicit is None and os.environ.get("WEBGPU_TESTING"):
            explicit = "high-performance"

        attempt = 0
        while True:
            try:
                selected = js.webgpuSelectDevice(canvas, explicit)
                break
            except Exception as e:
                print(f"warning: WebGPU device selection failed: {e}")
                if lost and attempt < _LOST_DEVICE_RETRIES:
                    attempt += 1
                    _sleep(min(attempt, 3))
                    continue
                handler = _device_unavailable_handler
                if not lost and handler is not None and handler(attempt, e):
                    attempt += 1
                    continue
                _device_unavailable(lost_message if lost else
                                    "WebGPU is not available: no working graphics "
                                    "adapter was found.")

        for message in selected.messages:
            print(f"warning: {message}")
        if selected.verdict == "unverified":
            print("warning: no adapter could be verified, "
                  f"using '{selected.powerPreference}' anyway")

        global _device_lost_proxy
        device = _device = Device(selected.device)
        _device_lost_proxy = platform.create_proxy(lambda info: _device_lost(device, info), True)
        lost = selected.device.lost
        # then() returns a promise that only settles when the device is lost:
        # over the link, don't wait for it (that would hold the lock forever).
        if hasattr(lost, "_call_method_ignore_return"):
            lost._call_method_ignore_return("then", [_device_lost_proxy])
        else:
            lost.then(_device_lost_proxy)
        platform.js.console.log("device limits\n", device.limits)
        return device


def device_available() -> bool:
    """True if a device exists or can be created now (frontend connected)."""
    return _device is not None or getattr(platform, "js", None) is not None


def get_device() -> Device:
    if _device is None:
        init_device_sync()
    return _device


class Pyodide:
    def __init__(self):
        pass

    def __setattr__(self, key, value):
        pass


def find_shader_file(file_path) -> Path:
    package_path = file_path.split("/")
    if len(package_path) == 1:
        package_name = ""
        file_name = package_path[0]
    else:
        package_name = package_path[0]
        file_name = "/".join(package_path[1:])

    if package_name not in _shader_directories:
        raise ValueError(f"Shader directory {package_name} not registered")

    file_path = Path(_shader_directories[package_name]) / file_name
    if file_path.exists():
        return file_path

    raise FileNotFoundError(f"Shader file {package_name}/{file_name} not found")


def read_shader_file(file_name) -> str:
    return find_shader_file(file_name).read_text()


def _handle_ifdef(code: str, defines: dict[str, str]) -> str:
    lines = code.splitlines()
    result = []
    stack = []

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()

        if stripped.startswith("#ifdef"):
            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(f"Syntax error at line {lineno}: {line}")
            token = parts[1]
            is_enabled = token in defines
            stack.append((token, is_enabled, False))  # (token, include_block, else_encountered)
            continue

        elif stripped.startswith("#else"):
            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(f"Syntax error at line {lineno}: {line}")
            token = parts[1]
            if not stack or stack[-1][0] != token:
                raise ValueError(f"Mismatched #else {token} at line {lineno}")
            if stack[-1][2]:
                raise ValueError(f"Multiple #else for token {token} at line {lineno}")
            old_token, old_include, _ = stack.pop()
            # Invert the inclusion logic for the else block
            stack.append((old_token, not old_include, True))
            continue

        elif stripped.startswith("#endif"):
            parts = stripped.split()
            if len(parts) != 2:
                raise ValueError(f"Syntax error at line {lineno}: {line}")
            token = parts[1]
            if not stack or stack[-1][0] != token:
                raise ValueError(f"Mismatched #endif {token} at line {lineno}")
            stack.pop()
            continue

        # Include line if all conditions above it evaluate to True
        if all(frame[1] for frame in stack):
            result.append(line)

    if stack:
        tokens_left = ", ".join(token for token, *_ in stack)
        raise ValueError(f"Unmatched #ifdef(s): {tokens_left}")

    return "\n".join(result)


def preprocess_shader_code(code: str, defines: dict[str, str] | None = None) -> str:
    defines = defines or {}
    imported_files = set()
    while "#import" in code:
        lines = code.split("\n")
        code = ""
        replaced_something = False
        for line in lines:
            if line.startswith("#import"):
                replaced_something = True
                imported_file = line.split()[1] + ".wgsl"
                if imported_file not in imported_files:
                    code += f"// start file {imported_file}\n"
                    code += read_shader_file(imported_file) + "\n"
                    code += f"// end file {imported_file}\n"
                    imported_files.add(imported_file)
            else:
                code += line + "\n"

        if not replaced_something:
            break

    code = _handle_ifdef(code, defines)

    if defines:
        for key, value in defines.items():
            code = code.replace(f"@{key}@", str(value))
    return code


def encode_bytes(data: bytes) -> str:
    if data == b"":
        return ""
    return base64.b64encode(zlib.compress(data)).decode("utf-8")


def decode_bytes(data: str) -> bytes:
    if data == "":
        return b""
    return zlib.decompress(base64.b64decode(data.encode()))


class BaseBinding:
    """Base class for any object that has a binding number (uniform, storage buffer, texture etc.)"""

    def __init__(
        self,
        nr,
        visibility=ShaderStage.ALL,
        resource=None,
        layout=None,
    ):
        self.nr = nr
        self.visibility = visibility
        self._layout_data = layout or {}
        self._resource = resource or {}

    @property
    def layout(self):
        return {
            "binding": self.nr,
            "visibility": self.visibility,
        } | self._layout_data

    @property
    def binding(self):
        return {
            "binding": self.nr,
            "resource": self._resource,
        }

    def __eq__(self, other):
        if type(other) != type(self):
            return False

        return (
            self.nr == other.nr
            and self.visibility == other.visibility
            and self._layout_data == other._layout_data
            and self._resource == other._resource
        )


class UniformBinding(BaseBinding):
    def __init__(self, nr, buffer, visibility=ShaderStage.ALL):
        super().__init__(
            nr=nr,
            visibility=visibility,
            layout={"buffer": {"type": "uniform"}},
            resource={"buffer": buffer},
        )


class StorageTextureBinding(BaseBinding):
    def __init__(
        self,
        nr,
        texture,
        visibility=ShaderStage.COMPUTE,
        dim=2,
        access="write-only",
    ):
        super().__init__(
            nr=nr,
            visibility=visibility,
            layout={
                "storageTexture": {
                    "access": access,
                    "format": texture.format,
                    "viewDimension": f"{dim}d",
                }
            },
            resource=texture.createView(),
        )


class TextureBinding(BaseBinding):
    def __init__(
        self,
        nr,
        texture,
        visibility=ShaderStage.FRAGMENT,
        sample_type="float",
        dim=1,
        multisamples=False,
    ):
        super().__init__(
            nr=nr,
            visibility=visibility,
            layout={
                "texture": {
                    "sampleType": sample_type,
                    "viewDimension": f"{dim}d",
                    "multisamples": multisamples,
                }
            },
        )
        self.texture = texture

    @property
    def binding(self):
        # view created only for a new bind group, createView is a round trip to the browser
        return {"binding": self.nr, "resource": self.texture.createView()}

    def __eq__(self, other):
        if type(other) != type(self):
            return False

        return (
            self.nr == other.nr
            and self.visibility == other.visibility
            and self._layout_data == other._layout_data
            and self.texture == other.texture
        )


class SamplerBinding(BaseBinding):
    def __init__(self, nr, sampler, visibility=ShaderStage.FRAGMENT):
        super().__init__(
            nr=nr,
            visibility=visibility,
            layout={"sampler": {"type": "filtering"}},
            resource=sampler,
        )


class BufferBinding(BaseBinding):
    def __init__(self, nr, buffer, read_only=True, visibility=ShaderStage.ALL):
        type_ = "read-only-storage" if read_only else "storage"
        if not read_only:
            visibility = ShaderStage.COMPUTE
        super().__init__(
            nr=nr,
            visibility=visibility,
            layout={"buffer": {"type": type_}},
            resource={"buffer": buffer},
        )


def create_bind_group(device, bindings: list, label=""):
    """creates bind group layout and bind group from a list of BaseBinding objects"""
    layouts = []
    resources = []
    for binding in bindings:
        layouts.append(BindGroupLayoutEntry(**binding.layout))
        resources.append(BindGroupEntry(**binding.binding))

    layout = device.createBindGroupLayout(entries=layouts, label=label)
    group = device.createBindGroup(
        label=label,
        layout=layout,
        entries=resources,
    )
    return layout, group


class TimeQuery:
    def __init__(self, device):
        self.device = device
        self.query_set = self.device.createQuerySet(to_js({"type": "timestamp", "count": 2}))
        self.buffer = self.device.createBuffer(
            size=16,
            usage=BufferUsage.COPY_DST | BufferUsage.MAP_READ,
            label="time_query",
        )


def reload_package(package_name):
    """Reload python package and all submodules (searches in modules for references to other submodules)"""
    import importlib
    import os
    import types

    package = importlib.import_module(package_name)
    assert hasattr(package, "__package__")
    file_name = package.__file__
    package_dir = os.path.dirname(file_name) + os.sep
    reloaded_modules = {file_name: package}

    def reload_recursive(module):
        module = importlib.reload(module)

        for var in vars(module).values():
            if isinstance(var, types.ModuleType):
                file_name = getattr(var, "__file__", None)
                if file_name is not None and file_name.startswith(package_dir):
                    if file_name not in reloaded_modules:
                        reloaded_modules[file_name] = reload_recursive(var)

        return module

    reload_recursive(package)
    return reloaded_modules


def run_compute_shader(
    code,
    bindings,
    n_workgroups: list | int,
    label="compute",
    entry_point="main",
    encoder=None,
    defines: dict[str, str] | None = None,
):
    from webgpu.utils import create_bind_group, get_device

    if isinstance(n_workgroups, int):
        n_workgroups = [n_workgroups, 1, 1]

    device = get_device()

    shader_module = device.createShaderModule(preprocess_shader_code(code, defines), label=label)

    layout, bind_group = create_bind_group(device, bindings, label)
    pipeline = device.createComputePipeline(
        device.createPipelineLayout([layout], label),
        ComputeState(
            shader_module,
            entry_point,
        ),
        label,
    )

    create_encoder = not bool(encoder)

    if create_encoder:
        encoder = device.createCommandEncoder()

    pass_encoder = encoder.beginComputePass()
    pass_encoder.setPipeline(pipeline)
    pass_encoder.setBindGroup(0, bind_group)
    pass_encoder.dispatchWorkgroups(*n_workgroups)
    pass_encoder.end()

    if create_encoder:
        device.queue.submit([encoder.finish()])


def texture_from_data(width, height, data, format, label=""):
    """Create texture from data (bytes or numpy array)"""
    device = get_device()
    # COPY_SRC: scene export reads textures back
    texture = device.createTexture(
        size=[width, height, 1],
        usage=TextureUsage.TEXTURE_BINDING | TextureUsage.COPY_DST | TextureUsage.COPY_SRC,
        format=format,
        label=label,
    )

    if not isinstance(data, bytes):
        data = data.tobytes()

    bytes_per_pixel = len(data) // (width * height)

    device.queue.writeTexture(
        TexelCopyTextureInfo(texture),
        data,
        TexelCopyBufferLayout(bytesPerRow=width * bytes_per_pixel),
        size=[width, height, 1],
    )
    return texture


def create_buffer(
    size,
    usage=BufferUsage.STORAGE | BufferUsage.COPY_DST,
    label="buffer",
    reuse: Buffer | None = None,
) -> Buffer:
    device = get_device()

    if reuse is not None and getattr(reuse, "_generation", device_generation) != device_generation:
        reuse = None  # a buffer of a lost device
    if reuse is not None and reuse.size >= size:
        reuse._used_size = size
        return reuse

    if reuse is not None:
        from .webgpu_api import _enqueue_destroy

        _enqueue_destroy(reuse.__dict__.get("handle"))

    buffer = device.createBuffer(size, usage=usage, label=label)
    buffer._used_size = size
    return buffer


def buffer_from_array(
    data, usage=BufferUsage.STORAGE, label="from_array", reuse: Buffer | None = None, use_cache: bool = True
) -> Buffer:

    device = get_device()
    if reuse is not None and getattr(reuse, "_generation", device_generation) != device_generation:
        reuse = None  # a buffer of a lost device

    if not isinstance(data, bytes):
        data = data.tobytes()

    n = len(data)

    if use_cache and n < 1024:
        if reuse and hasattr(reuse, '_data') and data == reuse._data:
            return reuse
        ori_data = data

    if n % 4:
        data = data + b"\x00" * (4 - n % 4)  # pad to 4 bytes
        n = n + (4 - n % 4)

    extra = BufferUsage.COPY_SRC
    buffer = create_buffer(
        size=n, usage=usage | BufferUsage.COPY_DST | extra, label=label, reuse=reuse
    )

    chunk_size = 99 * 1024**2
    if len(data) > chunk_size:
        for i in range(0, len(data), chunk_size):
            size = len(data[i : i + chunk_size])
            device.queue.writeBuffer(buffer, i, data[i : i + chunk_size], 0, size)
    else:
        device.queue.writeBuffer(buffer, 0, data, 0, len(data))

    if use_cache and n < 1024:
        buffer._data = ori_data

    return buffer


def uniform_from_array(array, label="", reuse: Buffer | None = None) -> Buffer:
    return buffer_from_array(
        array, usage=BufferUsage.UNIFORM | BufferUsage.COPY_DST, label=label, reuse=reuse
    )


_host_dirty_buffers: dict = {}


def mark_buffer_dirty(buffer):
    """Record a host-written GPU buffer so its dependent compute passes re-run."""
    if buffer is not None:
        _host_dirty_buffers[id(buffer)] = buffer


def take_dirty_buffers():
    """Return and clear the buffers host-written since the last call."""
    global _host_dirty_buffers
    dirty = list(_host_dirty_buffers.values())
    _host_dirty_buffers = {}
    return dirty


def write_array_to_buffer(buffer: Buffer, array):
    device = get_device()
    device.queue.writeBuffer(buffer, 0, array.tobytes())
    mark_buffer_dirty(buffer)


class ReadBuffer:
    def __init__(self, buffer, encoder):
        self.buffer = buffer
        self.read_buffer = get_device().createBuffer(
            buffer.size, BufferUsage.MAP_READ | BufferUsage.COPY_DST, label="read_buffer"
        )
        encoder.copyBufferToBuffer(self.buffer, 0, self.read_buffer, 0, buffer.size)

    def get_array(self, dtype):
        import numpy as np

        self.read_buffer.handle.mapAsync(MapMode.READ, 0, self.read_buffer.size)
        data = self.read_buffer.handle.getMappedRange(0, self.read_buffer.size)
        res = np.frombuffer(data, dtype=dtype)
        self.read_buffer.unmap()
        self.read_buffer.destroy()
        return res


def read_buffer(buffer, dtype=None, offset=0, size=0):
    """Reads a buffer and returns it as a numpy array. If dtype is not specified, return bytes object"""
    device = get_device()
    size = size or (buffer.size - offset)

    need_extra_buffer = not (buffer.usage & BufferUsage.MAP_READ)
    if need_extra_buffer:
        tmp_buffer = device.createBuffer(
            size=size,
            usage=BufferUsage.COPY_DST | BufferUsage.MAP_READ,
            label="read_buffer_tmp",
        )
        encoder = device.createCommandEncoder()
        encoder.copyBufferToBuffer(buffer, offset, tmp_buffer, 0, size)
        device.queue.submit([encoder.finish()])

        tmp_buffer.handle.mapAsync(MapMode.READ, 0, size)
        data = tmp_buffer.handle.getMappedRange(0, size)
        tmp_buffer.unmap()
        tmp_buffer.destroy()
    else:
        buffer.handle.mapAsync(MapMode.READ, offset, size)
        data = buffer.handle.getMappedRange(offset, size)
        buffer.unmap()

    if dtype:
        import numpy as np

        data = np.frombuffer(data, dtype=dtype)

    return data


def read_texture(texture, bytes_per_pixel=4, dtype=None):
    import numpy as np

    if dtype is None:
        dtype = np.uint8

    bytes_per_row = (texture.width * bytes_per_pixel + 255) // 256 * 256
    size = bytes_per_row * texture.height
    device = get_device()
    buffer = device.createBuffer(
        size=size,
        usage=BufferUsage.COPY_DST | BufferUsage.MAP_READ,
        label="read_texture",
    )
    encoder = device.createCommandEncoder()
    encoder.copyTextureToBuffer(
        TexelCopyTextureInfo(texture),
        TexelCopyBufferInfo(buffer, 0, bytes_per_row),
        [texture.width, texture.height, 1],
    )
    device.queue.submit([encoder.finish()])
    buffer.handle.mapAsync(MapMode.READ, 0, size)
    data = buffer.handle.getMappedRange(0, size)
    data = np.frombuffer(data, dtype=np.uint8).reshape((texture.height, -1, bytes_per_pixel))
    data = data[:, : texture.width, :]

    # Convert to RGBA
    if texture.format == "bgra8unorm":
        data = data[:, :, [2, 1, 0, 3]]

    buffer.unmap()
    buffer.destroy()
    return data


def max_bounding_box(boxes):
    import numpy as np

    boxes = [b for b in boxes if b is not None]
    pmin = np.array(boxes[0][0])
    pmax = np.array(boxes[0][1])
    for b in boxes[1:]:
        pmin = np.minimum(pmin, np.array(b[0]))
        pmax = np.maximum(pmax, np.array(b[1]))
    return (pmin, pmax)


def format_number(n, format=None):
    if format is not None:
        return format % n
    if n == 0:
        return "0"
    abs_n = abs(n)
    # Use scientific notation for numbers smaller than 0.001 or larger than 9999
    if abs_n < 1e-2 or abs_n >= 1e3:
        return f"{n:.2e}"
    else:
        return f"{n:.3g}"


_shader_directories = {}


def register_shader_directory(name, path):
    if name in _shader_directories:
        raise ValueError(f"Shader directory {name} already registered")
    _shader_directories[name] = path


register_shader_directory("", Path(__file__).parent / "shaders")
