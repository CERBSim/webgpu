"""Capture an initialized Scene into ExportScene format."""

import json
import math

import numpy as np

from .format import (
    ExportScene,
    ExportRenderPass,
    ExportComputePass,
    Interaction,
    ExportBuffer,
    ExportTexture,
    BufferRegistry,
)


def capture_scene(scene, live: bool = False) -> ExportScene:
    """Extract export data from a fully initialized Scene.

    If ``live=True``, skip GPU readback: ``ExportBuffer.data`` and
    ``ExportTexture.data`` are left empty. The registry still holds proxies
    which the caller can extract via :func:`build_live_resource_maps` to
    hand to ``RenderEngine.createLive``.
    """
    export, _registry = _capture(scene, live=live)
    return export


def capture_scene_live(scene, interactions=True):
    """Capture a Scene in live mode and return (ExportScene, BufferRegistry).
    ``interactions=False`` skips the GUI panel interactions."""
    from .format import StableResourceIds
    # Persist the id allocator on the scene so resource ids stay stable across
    # the repeated live captures (a fresh registry per capture would otherwise
    # renumber buffers whenever the render-object set changes).
    alloc = getattr(scene, "_live_id_allocator", None)
    if alloc is None:
        alloc = StableResourceIds()
        scene._live_id_allocator = alloc
    return _capture(scene, live=True, id_allocator=alloc, interactions=interactions)


def _capture(scene, live: bool, id_allocator=None, interactions=True):
    from ..renderer import Renderer, MultipleRenderer

    registry = BufferRegistry(live=live, id_allocator=id_allocator)
    render_passes = []
    compute_passes = []

    options = scene.options

    for obj in scene.render_objects:
        if not obj.exportable:
            continue
        if not obj.active:
            # exported to be switched on in the engine, the scene skipped its update
            obj._update_and_create_render_pipeline(options)
        _capture_renderer(obj, options, registry, render_passes, compute_passes)
    _chain_writes(compute_passes)

    # Sort: opaque first, transparent second
    opaque = [p for p in render_passes if p.pass_type == "opaque"]
    transparent = [p for p in render_passes if p.pass_type == "transparent"]
    render_passes = opaque + transparent

    _finalize_registry(registry, live=live)

    export = ExportScene(
        buffers=registry.buffers,
        textures=registry.textures,
        compute_passes=compute_passes,
        render_passes=render_passes,
        interactions=_detect_interactions(scene, registry) if interactions else [],
        camera=_export_camera(options.camera, options, registry),
        light=_export_light(options.light, registry, live=live),
        theme=_export_theme(scene, registry),
    )
    return export, registry


def build_live_resource_maps(registry: BufferRegistry):
    """Return (buffers, textures, samplers, frame_buffers) maps for live mode.

    ``buffers``/``textures``/``samplers`` map id -> JS proxy handle.
    ``frame_buffers`` maps id -> bytes for CPU-only blobs (animation frames).
    """
    from ..webgpu_api import BaseWebGPUHandle

    def _unwrap(obj):
        return obj.handle if isinstance(obj, BaseWebGPUHandle) else obj

    buffers = {bid: _unwrap(p) for bid, p, _u in registry._buffers.values()}
    textures = {tid: _unwrap(p) for tid, p in registry._textures.values()}
    samplers = {sid: _unwrap(p) for sid, p in registry._samplers.values()}

    # Collect CPU-only frame buffers (e.g. animation snapshots)
    frame_buffers = {}
    for buf_id, eb in registry.buffers.items():
        if eb.usage == "frame":
            frame_buffers[buf_id] = eb.data
    return buffers, textures, samplers, frame_buffers


def _chain_writes(compute_passes):
    """A pass writing a buffer triggers the passes binding it."""
    for writer in compute_passes:
        for p in compute_passes:
            if p is not writer and writer.id not in p.triggers \
                    and any(b in writer.writes for b in p.bindings.values()):
                p.triggers.append(writer.id)


def _capture_renderer(obj, options, registry, render_passes, compute_passes):
    """Recursively capture a renderer (handles MultipleRenderer)."""
    from ..renderer import Renderer, MultipleRenderer

    def _append(renderer):
        desc = renderer.get_export_descriptor(options, registry)
        render_passes.append(desc)
        twin = renderer.get_export_transparent_twin(desc)
        if twin is not None:
            render_passes.append(twin)

    if isinstance(obj, MultipleRenderer):
        for child in obj.render_objects:
            if child.exportable:
                _capture_renderer(child, options, registry, render_passes, compute_passes)
    elif isinstance(obj, Renderer):
        if obj.n_vertices > 0 and obj.n_instances > 0:
            # Compute passes first (may set up indirect buffers needed by descriptor)
            compute_passes.extend(obj.get_export_compute_passes(options, registry))
            _append(obj)
        elif getattr(obj, "compute_only", False):
            compute_passes.extend(obj.get_export_compute_passes(options, registry))
        # Also capture sub-renderers stored in gpu_objects (e.g. Colorbar's Labels)
        if hasattr(obj, 'gpu_objects'):
            for attr in obj.gpu_objects:
                if isinstance(attr, Renderer) and attr is not obj:
                    if attr.n_vertices > 0 and attr.n_instances > 0:
                        _append(attr)
                        compute_passes.extend(attr.get_export_compute_passes(options, registry))


def _export_theme(scene, registry) -> dict:
    """Find renderer buffers that the engine should update on theme changes.

    ``buffer_id`` is the (optional) colorbar background buffer. ``label_buffers``
    lists font-color targets for labels that left their color at the default, so
    the engine can pick a theme-appropriate text color (black on a light canvas,
    off-white on a dark one).
    """
    theme = {}
    for obj in scene.render_objects:
        buf_id = _find_theme_buffer(obj, registry)
        if buf_id:
            theme["buffer_id"] = buf_id
            break

    label_targets = []
    seen = set()
    for obj in scene.render_objects:
        _collect_theme_label_targets(obj, registry, label_targets, seen)
    if label_targets:
        theme["label_buffers"] = label_targets
    return theme


def _find_theme_buffer(obj, registry) -> str | None:
    """Recursively check if a renderer provides a theme-sensitive buffer."""
    if hasattr(obj, 'get_theme_buffer_id'):
        return obj.get_theme_buffer_id(registry)
    if hasattr(obj, 'render_objects'):
        for child in obj.render_objects:
            buf_id = _find_theme_buffer(child, registry)
            if buf_id:
                return buf_id
    return None


def _collect_theme_label_targets(obj, registry, out, seen):
    """Recursively gather font-color targets for theme-defaulted labels."""
    if obj is None or id(obj) in seen:
        return
    seen.add(id(obj))
    if hasattr(obj, 'get_theme_label_target'):
        target = obj.get_theme_label_target(registry)
        if target and target["buffer_id"] not in {t["buffer_id"] for t in out}:
            out.append(target)
    if hasattr(obj, 'render_objects'):
        for child in obj.render_objects:
            _collect_theme_label_targets(child, registry, out, seen)
    if hasattr(obj, 'gpu_objects'):
        for child in obj.gpu_objects:
            if child is not obj:
                _collect_theme_label_targets(child, registry, out, seen)


def _export_camera(camera, options, registry) -> dict:
    """Export camera state and identify the camera buffer."""
    t = camera.transform
    # The camera uniform buffer is in options._camera_uniforms
    camera_buf_id = None
    if hasattr(options, '_camera_uniforms') and options._camera_uniforms is not None:
        cu = options._camera_uniforms
        if hasattr(cu, '_buffer') and cu._buffer is not None:
            key = id(cu._buffer)
            if key in registry._buffers:
                camera_buf_id = registry._buffers[key][0]
    return {
        "matrix": t._mat.flatten().tolist(),
        "center": t._center.tolist() if hasattr(t._center, 'tolist') else list(t._center),
        "orthographic": bool(camera.orthographic),
        "buffer_id": camera_buf_id,
    }


def _export_light(light, registry, live: bool = False) -> dict:
    """Export light uniform data."""
    light_buf_id = None
    if light.uniforms is not None:
        if hasattr(light.uniforms, '_buffer') and light.uniforms._buffer is not None:
            key = id(light.uniforms._buffer)
            if key in registry._buffers:
                light_buf_id = registry._buffers[key][0]
        if live:
            # Host (Python) already writes the light buffer; don't ship the bytes.
            return {"buffer_id": light_buf_id}
        return {"data": bytes(light.uniforms), "buffer_id": light_buf_id}
    return {}


def _finalize_registry(registry, live: bool = False):
    """Read GPU data for all registered buffers and textures.

    In ``live`` mode skip the GPU→CPU readback: only sizes and metadata are
    needed; the JS engine binds to the live proxies directly.
    """
    from ..utils import read_buffer, read_texture

    for buf_id, proxy, usage in registry._buffers.values():
        if live or id(proxy) in registry._scratch:
            data = b''
        else:
            data = bytes(read_buffer(proxy))
        registry.buffers[buf_id] = ExportBuffer(
            id=buf_id, data=data, usage=usage, size=proxy.size,
        )

    # Default sampler config (covers colormaps and most textures)
    default_sampler = {"magFilter": "linear", "minFilter": "linear"}

    for tex_id, proxy in list(registry._textures.values()):
        tex = proxy
        width = getattr(tex, 'width', 0)
        height = getattr(tex, 'height', 0)
        fmt = getattr(tex, 'format', 'rgba8unorm')
        if live or width == 0 or height == 0:
            data = b''
        else:
            tex_data = read_texture(tex)
            data = bytes(tex_data.tobytes())
        registry.textures[tex_id] = ExportTexture(
            id=tex_id, data=data, width=width, height=height,
            format=fmt, sampler=default_sampler,
        )


def _clipping_gui_interaction(buf_id, clip, bounding_box=None):
    """Clipping folder: plane through center + offset * normal, the normal side is cut away.
    The offset slider spans the bounding box; X/Y/Z (again: flip), View and Flip set the normal."""
    from .format import Interaction
    cx, cy, cz = [float(v) for v in clip.center]
    radius = float(clip.radius)
    mode = int(clip.mode)
    # When clipping is disabled by default, use PLANE mode (1) when enabled via GUI
    enabled_mode = mode if mode != 0 else 1
    r = 1.0
    if bounding_box is not None:
        pmin, pmax = bounding_box
        r = 0.5 * sum((float(b) - float(a)) ** 2 for a, b in zip(pmin, pmax)) ** 0.5 or 1.0
    r = max(r, abs(float(clip.offset)))
    # The expr packs the full 48-byte ClippingUniforms struct:
    #   plane (vec4<f32>): nx, ny, nz, d
    #   sphere (vec4<f32>): cx, cy, cz, radius
    #   mode (u32) + padding (u32 * 3)
    pack_expr = (
        f"(() => {{"
        f" let Nx=normal.x,Ny=normal.y,Nz=normal.z;"
        f" const l=Math.sqrt(Nx*Nx+Ny*Ny+Nz*Nz);"
        f" if(l>1e-12){{Nx/=l;Ny/=l;Nz/=l;}}else{{Nx=0;Ny=0;Nz=-1;}}"
        f" const Cx=cx+Nx*offset,Cy=cy+Ny*offset,Cz=cz+Nz*offset;"
        f" const d=-(Cx*Nx+Cy*Ny+Cz*Nz);"
        f" const ab=new ArrayBuffer(48);"
        f" const f=new Float32Array(ab),u=new Uint32Array(ab);"
        f" f[0]=Nx;f[1]=Ny;f[2]=Nz;f[3]=d;"
        f" f[4]=Cx;f[5]=Cy;f[6]=Cz;f[7]={radius};"
        f" u[8]=enabled?{enabled_mode}:0;"
        f" return ab;}})()"
    )
    set_normal = (
        "action <= 2 ? (() => { const a = 'xyz'[action], n = {x: 0, y: 0, z: 0};"
        " n[a] = normal[a] > 0.9 ? -1 : 1; return n; })()"
        " : action === 3 ? engine.viewDirection() : {x: -normal.x, y: -normal.y, z: -normal.z}"
    )
    return Interaction(
        type="gui", buffer_id=buf_id, config={
            "label": "Clipping",
            "vars": {
                "normal": {"x": float(clip.normal[0]), "y": float(clip.normal[1]), "z": float(clip.normal[2])},
                "offset": float(clip.offset),
                "enabled": mode != 0,
                "cx": cx, "cy": cy, "cz": cz,
                "action": -1,
            },
            "controls": [
                {"kind": "checkbox", "var": "enabled", "name": "Enabled", "setting": "clipping.enable"},
                {"kind": "buttons", "var": "action", "name": "Normal",
                 "options": ["X", "Y", "Z", "View", "Flip"]},
                {"kind": "point3d", "var": "normal", "name": " ", "axis": {"min": -1, "max": 1, "step": 0.01},
                 "setting": "clipping.normal"},
                {"kind": "slider", "var": "offset", "name": "Offset", "min": -r, "max": r,
                 "step": 10 ** math.floor(math.log10(r / 200)), "setting": "clipping.offset"},
            ],
            "writes": [
                {
                    "targets": [{"buffer_id": buf_id, "offset": 0}],
                    "expr": pack_expr,
                    "trigger": "*",
                },
                # flip keeps the plane in place, the other buttons put it through the center
                {"targets": [{"var": "offset"}], "expr": "action === 4 ? -offset : 0", "trigger": "action"},
                {"targets": [{"var": "normal"}], "expr": set_normal, "trigger": "action"},
                {"targets": [{"var": "enabled"}], "value": True, "trigger": "action"},
            ],
        },
    )


def _view_gui_interaction(scene, registry):
    """View folder: light (written to the light uniform) and background color."""
    from ..light import LightUniforms
    from ..view_settings import LightSettings, ViewOptions
    from .gui import Checkbox, Color, Slider, Target, Write, gui_interaction

    settings = getattr(scene, "view_settings", None)
    light = getattr(settings, "light", None) or LightSettings()
    view = getattr(settings, "view", None) or ViewOptions()
    controls, writes = [], []
    uniforms = scene.options.light.uniforms
    key = id(getattr(uniforms, "_buffer", None))
    if uniforms is not None and key in registry._buffers:
        buf_id = registry._buffers[key][0]
        for var, name, vmax, step in (("ambient", "Ambient", 1, 0.01), ("diffuse", "Diffuse", 1, 0.01),
                                      ("specular", "Specular", 1, 0.01), ("shininess", "Shininess", 128, 1)):
            controls.append(Slider(var, name, default=float(getattr(light, var)), min=0, max=vmax, step=step,
                                   setting=f"light.{var}"))
            offset = getattr(LightUniforms, var).offset
            writes.append(Write([Target(buf_id, offset, "f32")], expr=var, trigger=var))
    bg = view.background
    controls += [
        Checkbox("custom_background", "Background", default=bg is not None, setting="view.background",
                 setting_expr="custom_background ? [background.r, background.g, background.b]"
                              ".map(x => Math.round(x * 1000) / 1000) : null"),
        Color("background", "Color", default=tuple(bg[:3]) if bg is not None else (1.0, 1.0, 1.0),
              visible_if="custom_background"),
    ]
    expr = ("(engine.setClearColor(custom_background ? [background.r, background.g, background.b, 1] : null),"
            " null)")
    writes += [Write([], expr=expr, trigger="custom_background", init=bg is not None),
               Write([], expr=expr, trigger="background")]
    return gui_interaction("View", controls, writes)


def _colormap_gui_interaction(buf_id, cmap, registry, colorbar=None):
    """Colormap folder: range with autoscale, colormap, discrete colors, colorbar.

    Other folders propose an autoscaled range by setting ``amin``/``amax`` (e.g. on a component
    switch), applied while ``autoscale`` is on; editing Min/Max switches it off.
    """
    from .format import Interaction
    from ..colormap import _colormaps

    lo, hi = float(cmap.minval), float(cmap.maxval)
    step = (hi - lo if hi != lo else 1.0) / 100.0
    names = list(_colormaps)
    name = cmap.name if cmap.name in names else None
    if name is None:
        names.append("custom")
    vars = {"min": lo, "max": hi, "amin": lo, "amax": hi, "autoscale": bool(cmap.autoscale),
            "discrete": bool(cmap.discrete), "ncolors": int(cmap.n_colors),
            "cmap": names.index(name or "custom")}

    def target(offset, dtype="f32"):
        return [{"buffer_id": buf_id, "offset": offset, "dtype": dtype}]

    controls = [
        {"kind": "checkbox", "var": "autoscale", "name": "Autoscale", "setting": "colormap.autoscale"},
        {"kind": "number", "var": "min", "name": "Min", "step": step, "clears": "autoscale",
         "setting": "colormap.min", "setting_expr": "autoscale ? null : min"},
        {"kind": "number", "var": "max", "name": "Max", "step": step, "clears": "autoscale",
         "setting": "colormap.max", "setting_expr": "autoscale ? null : max"},
    ]
    writes = [
        {"targets": target(0), "expr": "min", "trigger": "min"},
        {"targets": target(4), "expr": "max", "trigger": "max"},
        {"targets": target(8, "u32"), "expr": "discrete ? 1 : 0", "trigger": "discrete"},
        {"targets": target(12, "u32"), "expr": "Math.round(ncolors)", "trigger": "ncolors"},
    ]
    for var, src in (("min", "amin"), ("max", "amax")):
        for trigger in (src, "autoscale"):
            writes.append({"targets": [{"var": var}], "expr": src, "when": "autoscale", "trigger": trigger})

    tex = registry._textures.get(id(cmap.texture)) if cmap.texture is not None else None
    if tex is not None and cmap._texture_size is not None:
        w, h = cmap._texture_size
        tables = [_resampled_colormap(_colormaps[n], len(cmap.colors), w * h) for n in names[:len(_colormaps)]]
        if name is None:
            tables.append(_resampled_colormap(cmap.colors, len(cmap.colors), w * h))
        # a custom colormap (list of colors) has no name to reproduce
        known = json.dumps(names[:len(_colormaps)])
        controls.append({"kind": "dropdown", "var": "cmap", "name": "Colormap",
                         "options": {n: i for i, n in enumerate(names)},
                         "setting": "colormap.colormap", "setting_expr": f"{known}[cmap]"})
        writes.append({"targets": [{"texture_id": tex[0], "width": w, "height": h}],
                       "expr": f"new Uint8Array({json.dumps(tables)}[cmap])", "trigger": "cmap"})

    controls.append({"kind": "checkbox", "var": "discrete", "name": "Discrete", "setting": "colormap.discrete"})
    controls.append({"kind": "slider", "var": "ncolors", "name": "Colors", "min": 2, "max": 32,
                     "step": 1, "visible_if": "discrete",
                     "setting": "colormap.n_colors", "setting_expr": "Math.round(ncolors)"})
    if colorbar is not None:
        strip = f"render_{colorbar._strip._id}"
        writes.append({"targets": [{"buffer_id": strip, "dtype": "instance_count"}],
                       "expr": "2 * Math.round(ncolors)", "trigger": "ncolors"})
        vars["colorbar"] = True
        controls.append({"kind": "checkbox", "var": "colorbar", "name": "Colorbar",
                         "setting": "colormap.show_colorbar"})
        ids = [f"render_{o._id}{t}" for o in (colorbar._bg, colorbar._strip, colorbar._labels)
               for t in ("", "_transparent")]
        writes.append({"targets": [{"buffer_id": i, "dtype": "pass_enable"} for i in ids],
                       "expr": "colorbar ? 1 : 0", "trigger": "colorbar"})
        labels = _colorbar_label_write(colorbar, registry)
        if labels is not None:
            writes += [dict(labels, trigger=t) for t in ("min", "max")]

    return Interaction(type="gui", buffer_id=buf_id, config={
        "label": "Colormap", "vars": vars, "controls": controls, "writes": writes})


def _resampled_colormap(colors, n, size):
    """RGBA bytes of ``colors`` resampled to ``n`` colors, padded to ``size`` texels."""
    import numpy as np

    c = np.array([list(v)[:3] + [255] * (len(v) < 4) + list(v)[3:4] for v in colors], dtype=float)
    x = np.linspace(0, 1, len(c))
    t = np.linspace(0, 1, n)
    out = np.stack([np.interp(t, x, c[:, k]) for k in range(4)], axis=1)
    out = np.vstack([out, np.full((size - n, 4), 255.0)])
    return [int(round(v)) for v in out.ravel()]


def _colorbar_label_write(colorbar, registry):
    """Write regenerating the colorbar tick labels (glyph buffer) from the vars min/max.
    Numbers are formatted like ``utils.format_number``."""
    labels = colorbar._labels
    if colorbar.number_format is not None or labels._header is None or labels.font is None:
        return None
    try:
        buf_id = registry.get_id(labels.buffer)
    except KeyError:
        return None
    import numpy as np

    header = np.frombuffer(labels._header, dtype=np.uint32).tolist()
    char_map = labels.font.atlas.char_map
    glyphs = {c: char_map[ord(c)] for c in "0123456789.-+e" if ord(c) in char_map}
    space = char_map.get(32, 0)
    n, cap = colorbar.n_ticks, labels.n_instances
    expr = (
        "(() => {"
        f" const H = {header}, M = {json.dumps(glyphs)}, n = {n}, cap = {cap};"
        " const fmt = (x) => { if (x === 0) return '0'; const a = Math.abs(x);"
        "   if (a < 1e-2 || a >= 1e3) return x.toExponential(2).replace(/e([+-])(\\d)$/, 'e$10$2');"
        "   return String(Number(x.toPrecision(3))); };"
        " const ab = new ArrayBuffer(4 * H.length + 8 * cap), u = new Uint32Array(ab), dv = new DataView(ab);"
        " u.set(H); let k = 0;"
        " for (let i = 0; i < n; i++) {"
        "   const s = fmt(min + i / (n - 1) * (max - min)).slice(0, Math.floor(cap / n));"
        "   u[1 + 8 * i + 3] = (u[1 + 8 * i + 3] & 0xFFFF0000) | s.length;"
        "   for (let j = 0; j < s.length; j++, k++) {"
        "     const o = 4 * H.length + 8 * k;"
        f"     dv.setUint32(o, i, true); dv.setUint16(o + 4, j, true); dv.setUint16(o + 6, M[s[j]] ?? {space}, true); }} }}"
        " for (; k < cap; k++) dv.setUint16(4 * H.length + 8 * k + 6, " + str(space) + ", true);"
        " return ab; })()"
    )
    return {"targets": [{"buffer_id": buf_id, "offset": 0}], "expr": expr}


def _detect_interactions(scene, registry) -> list:
    """Detect interactive elements (clipping, colormap) in the scene."""
    from ..clipping import Clipping
    from ..colormap import Colormap
    from ..renderer import Renderer, MultipleRenderer

    interactions = []
    seen_buf_ids = set()
    from ..colormap import Colorbar
    colorbars = {}

    def _find_colorbars(obj):
        if isinstance(obj, Colorbar):
            colorbars[id(obj.colormap)] = obj
        if isinstance(obj, MultipleRenderer):
            for child in obj.render_objects:
                _find_colorbars(child)

    for obj in scene.render_objects:
        _find_colorbars(obj)

    def _walk(obj):
        if isinstance(obj, MultipleRenderer):
            for child in obj.render_objects:
                _walk(child)
            return
        if not isinstance(obj, Renderer):
            return

        # Check clipping
        clip = getattr(obj, '_clipping', None) or getattr(obj, 'clipping', None)
        if clip is None and hasattr(obj, 'gpu_objects'):
            clip = getattr(obj.gpu_objects, 'clipping', None)
        if isinstance(clip, Clipping) and getattr(clip, 'uniforms', None) is not None:
            buf = getattr(clip.uniforms, '_buffer', None)
            if buf is not None:
                key = id(buf)
                if key in registry._buffers:
                    buf_id = registry._buffers[key][0]
                    if buf_id not in seen_buf_ids:
                        seen_buf_ids.add(buf_id)
                        bbox = getattr(scene, "bounding_box", None)
                        # a plane in a flat scene is never cut sensibly: no folder
                        if bbox is None or abs(float(bbox[1][2]) - float(bbox[0][2])) > 1e-12:
                            interactions.append(_clipping_gui_interaction(buf_id, clip, bbox))

        # Check colormap
        cmap = None
        if hasattr(obj, 'gpu_objects'):
            cmap = getattr(obj.gpu_objects, 'colormap', None)
        # discrete color lists color regions, min/max make no sense there
        regions = isinstance(cmap, Colormap) and cmap.discrete and cmap.name is None
        if isinstance(cmap, Colormap) and not regions and getattr(cmap, 'uniforms', None) is not None:
            buf = getattr(cmap.uniforms, '_buffer', None)
            if buf is not None:
                key = id(buf)
                if key in registry._buffers:
                    buf_id = registry._buffers[key][0]
                    if buf_id not in seen_buf_ids:
                        seen_buf_ids.add(buf_id)
                        interactions.append(_colormap_gui_interaction(
                            buf_id, cmap, registry, colorbars.get(id(cmap)),
                        ))

    for obj in scene.render_objects:
        _walk(obj)
    interactions.append(_view_gui_interaction(scene, registry))

    # Renderer-level export hook: let renderers (e.g. Animation) emit their
    # own interactions after all GPU buffers have been registered.
    def _collect_from_renderers(obj):
        from ..renderer import Renderer, MultipleRenderer
        if not obj.exportable:
            # not captured, never updated
            return
        if isinstance(obj, MultipleRenderer):
            interactions.extend(obj.get_export_interactions(scene.options, registry))
            for child in obj.render_objects:
                _collect_from_renderers(child)
        elif isinstance(obj, Renderer):
            interactions.extend(obj.get_export_interactions(scene.options, registry))

    for obj in scene.render_objects:
        _collect_from_renderers(obj)

    # Collect GuiParam instances from renderers
    from ..gui_param import GuiParam
    seen_params = set()  # track by id
    param_interactions = []

    def _collect_params(obj):
        from ..renderer import Renderer, MultipleRenderer
        if isinstance(obj, MultipleRenderer):
            for child in obj.render_objects:
                _collect_params(child)
            return
        if not isinstance(obj, Renderer):
            return
        for param in getattr(obj, '_gui_params', []):
            if id(param) not in seen_params:
                seen_params.add(id(param))
                inter = param.export(registry)
                if inter is not None:
                    param_interactions.append(inter)

    for obj in scene.render_objects:
        _collect_params(obj)

    interactions = param_interactions + interactions

    # Deduplicate / merge interactions.  For ``gui`` interactions with the
    # same label, merge write targets so that a single control writes to all
    # relevant buffers.  For other types, drop exact duplicates.
    import json
    seen = set()
    gui_by_label = {}  # label -> Interaction (first occurrence)
    deduped = []
    for inter in interactions:
        if inter.type == "gui":
            label = inter.config.get("label")
            if label in gui_by_label:
                # Merge controls and vars (first wins per var) and writes:
                # match by (trigger, expr), extend targets
                first = gui_by_label[label]
                known = {c.get("var") for c in first.config["controls"]}
                for c in inter.config.get("controls", []):
                    if c.get("var") not in known:
                        first.config["controls"].append(c)
                        known.add(c.get("var"))
                for k, v in inter.config.get("vars", {}).items():
                    first.config["vars"].setdefault(k, v)
                existing = {(w.get("trigger"), w.get("expr")): w for w in first.config["writes"]}
                for w in inter.config.get("writes", []):
                    key = (w.get("trigger"), w.get("expr"))
                    if key in existing:
                        seen_targets = {
                            (t.get("buffer_id"), t.get("offset"), t.get("dtype"))
                            for t in existing[key]["targets"]
                        }
                        for t in w["targets"]:
                            tk = (t.get("buffer_id"), t.get("offset"), t.get("dtype"))
                            if tk not in seen_targets:
                                existing[key]["targets"].append(t)
                                seen_targets.add(tk)
                    else:
                        first.config["writes"].append(w)
                        existing[key] = w
            else:
                gui_by_label[label] = inter
                deduped.append(inter)
        else:
            key = (inter.type, json.dumps(inter.config, sort_keys=True, default=str))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(inter)
    settings = _settings_interaction(scene)
    if settings is not None:
        deduped.append(settings)
    return deduped


def _settings_interaction(scene):
    """Settings folder: "Copy as Python" (``settings={...}`` from the Draw settings, the panel
    and the camera), save/load in localStorage, reset."""
    settings = getattr(scene, "view_settings", None)
    if settings is None:
        return None
    config = {
        "label": "Settings",
        "base": json.loads(json.dumps(settings.to_dict(), default=list)),
        "defaults": json.loads(json.dumps(type(settings)().to_dict(only_changed=False), default=list)),
    }
    bbox = getattr(scene, "bounding_box", None)
    if bbox is not None:
        pmin, pmax = (np.asarray(p, dtype=float) for p in bbox)
        config["center"] = (0.5 * (pmin + pmax)).tolist()
        config["radius"] = float(0.5 * np.linalg.norm(pmax - pmin))
    return Interaction(type="settings", buffer_id="", config=config)
