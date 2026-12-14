import contextlib
import itertools
from typing import Callable

import numpy as np

from .camera import Camera, CameraUniforms
from .canvas import Canvas
from .light import Light
from .utils import (
    BaseBinding,
    buffer_from_array,
    create_bind_group,
    get_device,
    preprocess_shader_code,
)
from .webgpu_api import (
    Buffer,
    CommandEncoder,
    CompareFunction,
    DepthStencilState,
    Device,
    FragmentState,
    MultisampleState,
    PrimitiveState,
    PrimitiveTopology,
    VertexBufferLayout,
    VertexState,
)


class SelectEvent:
    x: int
    y: int
    data: bytes

    def __init__(self, x: int, y: int, data: bytes):
        self.x = x
        self.y = y
        self.data = data
        self.z = np.frombuffer(self.data[4:8], dtype=np.float32)[0]
        self.user_data = data[8:]

    def __repr__(self):
        return f"SelectEvent(x={self.x}, y={self.y}, data={self.data})"

    @property
    def uint32(self):
        return np.frombuffer(self.user_data, dtype=np.uint32)

    @property
    def float32(self):
        return np.frombuffer(self.user_data, dtype=np.float32)

    @property
    def obj_id(self):
        return np.frombuffer(self.data[:4], dtype=np.uint32)[0]

    def calculate_position(self, options):
        x = self.x / options.canvas.width * 2 - 1
        y = 1 - self.y / options.canvas.height * 2
        z = self.z

        mat = options.model_view_proj
        inv_mat = np.linalg.inv(mat)
        ndc = np.array([x, y, z, 1.0], dtype=np.float32)
        pos = inv_mat @ ndc
        return pos[:3] / pos[3]


class RenderOptions:
    viewport: tuple[int, int, int, int, float, float]
    canvas: Canvas
    command_encoder: CommandEncoder
    timestamp: float
    model_view_proj: object  # numpy array, updated by update_buffers
    render_pass: object = None

    def __init__(self, camera: Camera, light: Light):
        self.light = light
        self.camera = camera
        self._camera_uniforms = None
        self.model_view_proj = None
        self.render_pass = None
        self._extra_binding_providers = []
        # JS-engine mode owns the camera uniform; Python computes matrices but
        # must not upload the camera buffer.
        self.skip_camera_buffer_write = False
        # Python pipelines, only the legacy Python render path draws with them
        self.create_pipelines = True

    def __getstate__(self):
        return {"camera": self.camera, "light": self.light}

    def __setstate__(self, state):
        self.camera = state["camera"]
        self.light = state["light"]
        self._camera_uniforms = None
        self.skip_camera_buffer_write = False
        self.create_pipelines = True
        self.model_view_proj = None
        self.render_pass = None
        self._extra_binding_providers = []

    def add_bindings(self, provider):
        """Register an object with a get_bindings() method (e.g. a UniformBase)."""
        self._extra_binding_providers.append(provider)

    def set_canvas(self, canvas: Canvas):
        self.canvas = canvas
        if self._camera_uniforms is None:
            self._camera_uniforms = CameraUniforms()
        self.update_buffers()

    @property
    def device(self) -> Device:
        return get_device()

    def update_buffers(self):
        if self._camera_uniforms is None:
            return
        mvp, _ = self._camera_uniforms.update(
            self.camera.transform, self.canvas,
            write_buffer=not self.skip_camera_buffer_write,
            orthographic=self.camera.orthographic,
        )
        if mvp is not None:
            self.model_view_proj = mvp
        self.light.update(self)

    def get_bindings(self):
        extra = []
        for p in self._extra_binding_providers:
            extra.extend(p.get_bindings())
        return [
            *self.light.get_bindings(),
            *self._camera_uniforms.get_bindings(),
            *extra,
        ]

    def begin_render_pass(self, **kwargs):
        load_op = self.command_encoder.getLoadOp()

        render_pass_encoder = self.command_encoder.beginRenderPass(
            self.canvas.color_attachments(load_op),
            self.canvas.depth_stencil_attachment(load_op),
            **kwargs,
        )

        render_pass_encoder.setViewport(0, 0, self.canvas.width, self.canvas.height, 0.0, 1.0)
        # render_pass_encoder.setViewport(100, 100, 88, 99, 0.0, 1.0)
        # render_pass_encoder.setScissorRect(100, 100, 88, 99)

        return render_pass_encoder

    @contextlib.contextmanager
    def render_pass_scope(self):
        """Yield the render pass a renderer should record into.

        When the Scene has opened a shared frame pass (``self.render_pass`` is
        set), reuse it and do NOT end it here — the Scene ends it once, after
        all objects have been recorded, so the MSAA target is resolved a single
        time per frame. When no shared pass is active (e.g. a renderer rendered
        in isolation), open and close a private pass for backwards behaviour.
        """
        if self.render_pass is not None:
            yield self.render_pass
        else:
            render_pass = self.begin_render_pass()
            try:
                yield render_pass
            finally:
                render_pass.end()

    def begin_select_pass(self, x, y, **kwargs):
        load_op = self.command_encoder.getLoadOp()

        render_pass_encoder = self.command_encoder.beginRenderPass(
            self.canvas.select_attachments(load_op),
            self.canvas.select_depth_stencil_attachment(load_op),
            **kwargs,
        )

        # w = self.canvas.select_texture.width
        # h = self.canvas.select_texture.height
        # x0 = x - w // 2
        # y0 = y - h // 2
        # print('viewport', x0, y0, w, h)
        # render_pass_encoder.setViewport(x0, y0, w, h, 0.0, 1.0)
        render_pass_encoder.setViewport(0, 0, self.canvas.width, self.canvas.height, 0.0, 1.0)

        return render_pass_encoder


def check_timestamp(callback: Callable):
    """Decorator to handle updates for render objects. The function is only called if the timestamp has changed."""

    def wrapper(self, options, *args, **kwargs):
        if options.timestamp == self._timestamp and not self.needs_update:
            return
        callback(self, options, *args, **kwargs)
        self._timestamp = options.timestamp

    return wrapper


_id_counter = itertools.count(1)

class GPUObjects:
    def __init__(self):
        super().__setattr__("_gpu_objects", {})

    def __getattr__(self, name):
        try:
            return self._gpu_objects[name]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' has no GPU object '{name}'")

    def __setattr__(self, name, value):
        self._gpu_objects[name] = value

    def __iter__(self):
        return iter(self._gpu_objects.values())

class BaseRenderer:
    label: str = ""
    _timestamp: float = -1
    shader_defines: dict[str, str] = None
    _id = None
    _on_select: list[Callable[[SelectEvent], None]]
    transparent: bool = False

    def __init__(self, label=None):
        self._id = next(_id_counter)
        self.shader_defines = {}
        self._on_select = []
        if label is None:
            self.label = self.__class__.__name__
        else:
            self.label = label

        self._active = True
        self._have_pipeline = False
        self.gpu_objects = GPUObjects()
        from . import utils

        utils.register_gpu_owner(self)

    def get_bounding_box(self) -> tuple[list[float], list[float]] | None:
        return None

    def update(self, options: RenderOptions) -> None:
        pass

    def all_renderer(self):
        return [self]

    @property
    def on_select_set(self):
        return bool(self._on_select)

    @check_timestamp
    def _update_and_create_render_pipeline(self, options: RenderOptions) -> None:
        self.update(options)
        for c in self.gpu_objects:
            c._update_and_create_render_pipeline(options)
        if self.active and options.create_pipelines:
            self.create_render_pipeline(options)

    @property
    def device(self) -> Device:
        return get_device()

    def create_render_pipeline(self, options: RenderOptions) -> None:
        pass

    def render(self, options: RenderOptions) -> None:
        raise NotImplementedError

    def get_bindings(self) -> list[BaseBinding]:
        return []

    def get_shader_code(self) -> str:
        raise NotImplementedError

    def _get_preprocessed_shader_code(self, defines: dict | None = None) -> str:
        defines = defines or {}
        return preprocess_shader_code(
            self.get_shader_code(),
            defines=self.shader_defines | defines | {"RENDER_OBJECT_ID": str(self._id)},
        )

    def get_export_interactions(self, options, buffer_registry):
        """Return Interaction entries this renderer wants to emit.

        Override in renderers that need custom JS-side interactions
        (e.g. time-animation sliders). Default: none.
        """
        return []


    @property
    def active(self):
        return self._active

    @active.setter
    def active(self, value):
        self._active = value

    @property
    def exportable(self):
        """Whether scene exports include this renderer (it may be switched on in the engine)."""
        return self.active

    def set_needs_update(self) -> None:
        self._timestamp = -1

    @property
    def needs_update(self) -> bool:
        return self._timestamp == -1

    def select(self, options: RenderOptions, x: int, y: int) -> None:
        pass

    def on_select(self, callback):
        self._on_select.append(callback)

    def _handle_on_select(self, ev: SelectEvent):
        for callback in self._on_select:
            callback(ev)


class MultipleRenderer(BaseRenderer):
    def __init__(self, render_objects):
        super().__init__()
        self.render_objects = render_objects

    def update(self, options: RenderOptions) -> None:
        for r in self.render_objects:
            r.update(options)

    def all_renderer(self):
        return [self] + self.render_objects

    @check_timestamp
    def _update_and_create_render_pipeline(self, options: RenderOptions):
        # Let the subclass update itself and its children
        self.update(options)

        # Children are part of the same logical object, so once this
        # group is updated for this timestamp, they should be too.
        for r in self.render_objects:
            # Mark child as up-to-date for this options.timestamp
            # since check_timestamp won't be called on them directly.
            if hasattr(r, "_timestamp") and hasattr(options, "timestamp"):
                r._timestamp = options.timestamp
            if r.active and options.create_pipelines:
                r.create_render_pipeline(options)

    def render(self, options: RenderOptions) -> None:
        self.render_opaque(options)
        self.render_transparent(options)

    def render_opaque(self, options: RenderOptions) -> None:
        for r in self.render_objects:
            if r.active:
                r.render_opaque(options)

    def render_transparent(self, options: RenderOptions) -> None:
        for r in self.render_objects:
            if r.active:
                r.render_transparent(options)

    def select(self, options: RenderOptions, x: int, y: int) -> None:
        for r in self.render_objects:
            if r.active:
                r.select(options, x, y)

    def set_needs_update(self) -> None:
        super().set_needs_update()
        for r in self.render_objects:
            r.set_needs_update()

    @property
    def needs_update(self) -> bool:
        ret = self._timestamp == -1
        for r in self.render_objects:
            ret = ret or r.needs_update

        return ret

    @property
    def on_select_set(self):
        return any(r.on_select_set for r in self.render_objects)

    @property
    def transparent(self):
        return any(r.transparent for r in self.render_objects if r.active)


class Renderer(BaseRenderer):
    """Base class for renderer classes"""

    n_vertices: int = 0
    n_instances: int = 1
    topology: PrimitiveTopology = PrimitiveTopology.triangle_list
    depthBias: int = 0
    depthBiasSlopeScale: int = 0
    vertex_entry_point: str = "vertex_main"
    fragment_entry_point: str = "fragment_main"
    select_entry_point: str = "fragment_select_default"
    transparent: bool = False

    _last_transparent: bool = False
    _transparent_pipeline = None

    def __init__(self, label=None):
        super().__init__(label=label)
        self.vertex_buffer_layouts = []
        self.vertex_buffers = []
        self._last_bindings = []

    def create_render_pipeline(self, options: RenderOptions) -> None:
        bindings = options.get_bindings() + self.get_bindings()

        if bindings == self._last_bindings and self.transparent == self._last_transparent:
            return

        layout, self.group = create_bind_group(
            self.device, options.get_bindings() + self.get_bindings()
        )
        pipeline_layout = self.device.createPipelineLayout([layout])

        depth_stencil_opaque = DepthStencilState(
            format=options.canvas.depth_format,
            depthWriteEnabled=True,
            depthCompare=CompareFunction.less,
            depthBias=self.depthBias,
            depthBiasSlopeScale=self.depthBiasSlopeScale,
        )

        if self.transparent:
            opaque_shader = self.device.createShaderModule(
                self._get_preprocessed_shader_code({"OPAQUE_PASS": "1"})
            )
            vertex_state = VertexState(
                module=opaque_shader,
                entryPoint=self.vertex_entry_point,
                buffers=self.vertex_buffer_layouts,
            )
            self.pipeline = self.device.createRenderPipeline(
                pipeline_layout,
                vertex=vertex_state,
                fragment=FragmentState(
                    module=opaque_shader,
                    entryPoint=self.fragment_entry_point,
                    targets=[options.canvas.color_target],
                ),
                primitive=PrimitiveState(topology=self.topology),
                depthStencil=depth_stencil_opaque,
                multisample=options.canvas.multisample,
                label=self.label + " (opaque)",
            )

            depth_stencil_transparent = DepthStencilState(
                format=options.canvas.depth_format,
                depthWriteEnabled=False,
                depthCompare=CompareFunction.less,
                depthBias=self.depthBias,
                depthBiasSlopeScale=self.depthBiasSlopeScale,
            )
            transparent_shader = self.device.createShaderModule(
                self._get_preprocessed_shader_code({"TRANSPARENT_PASS": "1"})
            )
            vertex_state_t = VertexState(
                module=transparent_shader,
                entryPoint=self.vertex_entry_point,
                buffers=self.vertex_buffer_layouts,
            )
            self._transparent_pipeline = self.device.createRenderPipeline(
                pipeline_layout,
                vertex=vertex_state_t,
                fragment=FragmentState(
                    module=transparent_shader,
                    entryPoint=self.fragment_entry_point,
                    targets=[options.canvas.color_target],
                ),
                primitive=PrimitiveState(topology=self.topology),
                depthStencil=depth_stencil_transparent,
                multisample=options.canvas.multisample,
                label=self.label + " (transparent)",
            )
        else:
            shader_module = self.device.createShaderModule(self._get_preprocessed_shader_code())
            vertex_state = VertexState(
                module=shader_module,
                entryPoint=self.vertex_entry_point,
                buffers=self.vertex_buffer_layouts,
            )
            self.pipeline = self.device.createRenderPipeline(
                pipeline_layout,
                vertex=vertex_state,
                fragment=FragmentState(
                    module=shader_module,
                    entryPoint=self.fragment_entry_point,
                    targets=[options.canvas.color_target],
                ),
                primitive=PrimitiveState(topology=self.topology),
                depthStencil=depth_stencil_opaque,
                multisample=options.canvas.multisample,
                label=self.label,
            )
            self._transparent_pipeline = None

        if self.select_entry_point:
            select_shader_module = self.device.createShaderModule(
                self._get_preprocessed_shader_code({"SELECT_PIPELINE": "1"})
            )
            vertex_state_s = VertexState(
                module=select_shader_module,
                entryPoint=self.vertex_entry_point,
                buffers=self.vertex_buffer_layouts,
            )
            self._select_pipeline = self.device.createRenderPipeline(
                pipeline_layout,
                vertex=vertex_state_s,
                fragment=FragmentState(
                    module=select_shader_module,
                    entryPoint=self.select_entry_point,
                    targets=[options.canvas.select_target],
                ),
                primitive=PrimitiveState(topology=self.topology),
                depthStencil=depth_stencil_opaque,
                multisample=MultisampleState(),
                label=self.label + " (select)",
            )
        else:
            self._select_pipeline = None

        self._last_bindings = bindings
        self._last_transparent = self.transparent

    def render(self, options: RenderOptions) -> None:
        with options.render_pass_scope() as render_pass:
            render_pass.setPipeline(self.pipeline)
            render_pass.setBindGroup(0, self.group)
            for i, vertex_buffer in enumerate(self.vertex_buffers):
                render_pass.setVertexBuffer(i, vertex_buffer)
            render_pass.draw(self.n_vertices, self.n_instances)

    def render_opaque(self, options: RenderOptions) -> None:
        self.render(options)

    def render_transparent(self, options: RenderOptions) -> None:
        if not self._transparent_pipeline:
            return
        saved = self.pipeline
        self.pipeline = self._transparent_pipeline
        self.render(options)
        self.pipeline = saved

    def select(self, options: RenderOptions, x: int, y: int) -> None:
        if not self._select_pipeline:
            return
        render_pass = options.begin_select_pass(x, y)
        render_pass.setPipeline(self._select_pipeline)
        render_pass.setBindGroup(0, self.group)
        for i, vertex_buffer in enumerate(self.vertex_buffers):
            render_pass.setVertexBuffer(i, vertex_buffer)
        render_pass.draw(self.n_vertices, self.n_instances)
        render_pass.end()

    def get_export_descriptor(self, options, buffer_registry):
        """Generic export: works for any Renderer subclass after update()."""
        from .export.format import ExportRenderPass
        bindings = options.get_bindings() + self.get_bindings()
        binding_map = buffer_registry.register_bindings(bindings)
        vb_descriptors = []
        for buf, layout in zip(self.vertex_buffers, self.vertex_buffer_layouts):
            key = id(buf)
            if key not in buffer_registry._buffers:
                buf_id = buffer_registry._next_id("vertex")
                buffer_registry._buffers[key] = (buf_id, buf, "vertex")
            else:
                buf_id = buffer_registry._buffers[key][0]
            vb_descriptors.append({
                "buffer_id": buf_id,
                "arrayStride": layout.arrayStride,
                "stepMode": layout.stepMode.value if layout.stepMode else "vertex",
                "attributes": [
                    {
                        "format": attr.format.value if hasattr(attr.format, 'value') else str(attr.format),
                        "offset": attr.offset,
                        "shaderLocation": attr.shaderLocation,
                    }
                    for attr in layout.attributes
                ],
            })
        # Index buffer (e.g. ShapeRenderer's triangle_buffer)
        index_buffer_id = None
        index_format = "uint32"
        ib = getattr(self, 'triangle_buffer', None) or getattr(self, 'index_buffer', None)
        if ib is not None:
            key = id(ib)
            if key not in buffer_registry._buffers:
                buf_id = buffer_registry._next_id("index")
                buffer_registry._buffers[key] = (buf_id, ib, "index")
            else:
                buf_id = buffer_registry._buffers[key][0]
            index_buffer_id = buf_id
        select_shader = None
        select_entry_point = None
        if self.select_entry_point and getattr(self, "_select_active", True):
            select_shader = self._get_preprocessed_shader_code({"SELECT_PIPELINE": "1"})
            select_entry_point = self.select_entry_point

        defines = {"OPAQUE_PASS": "1"} if self.transparent else None

        return ExportRenderPass(
            id=f"render_{self._id}",
            shader=self._get_preprocessed_shader_code(defines),
            bindings=binding_map,
            vertex_count=self.n_vertices,
            instance_count=self.n_instances,
            topology=self.topology,
            depth_write=True,
            depth_bias=self.depthBias,
            depth_bias_slope_scale=self.depthBiasSlopeScale,
            pass_type="opaque",
            vertex_entry_point=self.vertex_entry_point,
            fragment_entry_point=self.fragment_entry_point,
            vertex_buffers=vb_descriptors,
            index_buffer_id=index_buffer_id,
            index_format=index_format,
            select_shader=select_shader,
            select_entry_point=select_entry_point,
        )

    def get_export_transparent_twin(self, desc):
        """Transparent half of a two-pass transparent renderer, or None.
        """
        if not self.transparent:
            return None
        from dataclasses import replace

        return replace(
            desc,
            id=desc.id + "_transparent",
            shader=self._get_preprocessed_shader_code({"TRANSPARENT_PASS": "1"}),
            depth_write=False,
            pass_type="transparent",
            select_shader=None,
            select_entry_point=None,
        )

    def get_export_compute_passes(self, options, buffer_registry):
        """Override in renderers that use compute shaders."""
        return []
