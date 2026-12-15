import numpy as np

from .uniforms import BaseBinding, Binding, UniformBase, ct
from .utils import read_shader_file, Lock

# Shared frustum constants. The camera sits at distance FOCAL from the world
# origin (the view matrix translates z by -FOCAL); content is scaled to ~unit
# size by the transform, so NEAR/FAR comfortably bracket it.
NEAR = 0.1
FAR = 10
FOV = 45
FOCAL = 3


def _projection_matrix(aspect, orthographic=False, zoom=1.0):
    """Build the 4x4 projection matrix for the current aspect ratio.

    Perspective and orthographic share the same vertical field of view: the
    orthographic half-height is the perspective half-height measured at the
    focal plane (distance FOCAL from the camera), so both projections render the
    centered content at the same on-screen size.
    """
    if orthographic:
        top = FOCAL * np.tan(np.radians(FOV) / 2) * zoom
        height = 2 * top
        width = aspect * height

        x = 2 / width
        y = 2 / height
        c = -1 / (FAR - NEAR)
        d = -NEAR / (FAR - NEAR)

        return np.array(
            [
                [x, 0, 0, 0],
                [0, y, 0, 0],
                [0, 0, c, d],
                [0, 0, 0, 1],
            ]
        )

    top = NEAR * (np.tan(np.radians(FOV) / 2)) * zoom
    height = 2 * top
    width = aspect * height
    left = -0.5 * width
    right = left + width
    bottom = top - height

    x = 2 * NEAR / (right - left)
    y = 2 * NEAR / (top - bottom)

    a = (right + left) / (right - left)
    b = (top + bottom) / (top - bottom)

    c = -FAR / (FAR - NEAR)
    d = (-FAR * NEAR) / (FAR - NEAR)

    return np.array(
        [
            [x, 0, a, 0],
            [0, y, b, 0],
            [0, 0, c, d],
            [0, 0, -1, 0],
        ]
    )


class CameraUniforms(UniformBase):
    """Uniforms class, derived from ctypes.Structure to ensure correct memory layout"""

    _binding = Binding.CAMERA

    _fields_ = [
        ("view", ct.c_float * 16),
        ("model_view", ct.c_float * 16),
        ("model_view_projection", ct.c_float * 16),
        ("rot_mat", ct.c_float * 16),
        ("normal_mat", ct.c_float * 16),
        ("aspect", ct.c_float),
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
        ("dpr", ct.c_float),
    ]

    def update(self, transform, canvas, write_buffer=True, orthographic=False):
        """Recompute projection/model-view matrices from transform and canvas dimensions.

        Returns (model_view_proj, model_view) matrices, or (None, None) if canvas is unavailable.

        With ``write_buffer`` False the matrices are computed but the GPU buffer
        is not uploaded (JS-engine mode, where the browser owns the camera).

        With ``orthographic`` True a parallel projection is used instead of the
        perspective default.
        """
        if canvas is None or canvas.height == 0:
            return None, None

        aspect = canvas.width / canvas.height
        proj_mat = _projection_matrix(aspect, orthographic)

        view_mat = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -FOCAL], [0, 0, 0, 1]])
        model_view = view_mat @ transform.mat
        model_view_proj = proj_mat @ model_view
        normal_mat = np.linalg.inv(model_view)

        self.aspect = aspect
        self.view[:] = view_mat.transpose().flatten()
        self.model_view[:] = model_view.transpose().flatten()
        self.model_view_projection[:] = model_view_proj.transpose().flatten()
        self.normal_mat[:] = normal_mat.flatten()

        # Extract pure rotation from model_view (upper-left 3x3, normalize columns to remove scale)
        mv33 = model_view[:3, :3]
        col_norms = np.linalg.norm(mv33, axis=0)
        col_norms[col_norms == 0] = 1.0
        rot33 = mv33 / col_norms
        rot_mat4 = np.identity(4)
        rot_mat4[:3, :3] = rot33
        self.rot_mat[:] = rot_mat4.transpose().flatten()
        self.width = canvas.width
        self.height = canvas.height
        self.dpr = float(getattr(canvas, 'dpr', 1.0))
        if write_buffer:
            self.update_buffer()

        return model_view_proj, model_view


def _axis_rotation(axis, angle):
    """3x3 rotation by ``angle`` radians around ``axis`` (right-handed)."""
    x, y, z = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


class Transform:
    """3D transform with translation/rotation/scale around a configurable center."""

    def __init__(self):
        self._mat = np.identity(4)
        self._center = np.zeros(3)

    def copy(self):
        t = Transform()
        t._mat = self._mat.copy()
        t._center = self._center.copy()
        return t

    def init(self, pmin, pmax, center=None, radius=None, default_rotation=True):
        """Initialize the transform to frame the axis-aligned box [pmin, pmax].

        ``center``/``radius`` override the box center and half diagonal.
        ``default_rotation`` tilts 3D boxes, else the view looks onto the XY plane.
        """
        pmin, pmax = np.asarray(pmin, dtype=float), np.asarray(pmax, dtype=float)
        center = 0.5 * (pmin + pmax) if center is None else np.asarray(center, dtype=float)
        radius = 0.5 * np.linalg.norm(pmax - pmin) if radius is None else float(radius)
        self._center = center
        self._mat = np.identity(4)
        self.translate(-center[0], -center[1], -center[2])
        self.scale(1 / radius)
        if default_rotation and not (abs(pmin[2]) < 1e-12 and abs(pmax[2]) < 1e-12):
            self.rotate(270, 0)
            self.rotate(0, -20)
            self.rotate(20, 0)

    def translate(self, dx=0.0, dy=0.0, dz=0.0):
        if isinstance(dx, (list, tuple, np.ndarray)) and len(dx) == 3:
            dx, dy, dz = dx
        translation = np.array([[1, 0, 0, dx], [0, 1, 0, dy], [0, 0, 1, dz], [0, 0, 0, 1]])
        self._mat = translation @ self._mat

    def scale(self, s, center=None):
        with self._centering(center):
            self._mat = (
                np.array([[s, 0, 0, 0], [0, s, 0, 0], [0, 0, s, 0], [0, 0, 0, 1]]) @ self._mat
            )

    def rotate(self, ang_x, ang_y=0, center=None):

        rx = np.radians(ang_x)
        cx = np.cos(rx)
        sx = np.sin(rx)

        rotation_x = np.array(
            [
                [1, 0, 0, 0],
                [0, cx, -sx, 0],
                [0, sx, cx, 0],
                [0, 0, 0, 1],
            ]
        )

        ry = np.radians(ang_y)
        cy = np.cos(ry)
        sy = np.sin(ry)
        rotation_y = np.array(
            [
                [cy, 0, sy, 0],
                [0, 1, 0, 0],
                [-sy, 0, cy, 0],
                [0, 0, 0, 1],
            ]
        )

        with self._centering(center):
            self._mat = rotation_x @ rotation_y @ self._mat

    def rotate_matrix(self, rotation, center=None):
        """Apply a 3x3 rotation in view space around ``center`` (default: rotation center)."""
        m = np.identity(4)
        m[:3, :3] = rotation
        with self._centering(center):
            self._mat = m @ self._mat

    def rotate_axis(self, axis, angle, center=None):
        """Rotate by ``angle`` degrees around view-space ``axis`` ("x", "y", "z" or a vector)."""
        if isinstance(axis, str):
            axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis.lower()]
        self.rotate_matrix(_axis_rotation(axis, np.radians(angle)), center)

    def rotate_euler(self, angles, order="XYZ", center=None):
        """Rotate by Euler angles (x, y, z) in degrees, ``order`` is the matrix product
        sequence (three.js convention, as ngsolve webgui)."""
        axes = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
        angle = dict(zip("xyz", angles))
        r = np.identity(3)
        for axis in order.lower():
            r = r @ _axis_rotation(axes[axis], np.radians(angle[axis]))
        self.rotate_matrix(r, center)

    def set_center(self, center):
        center = np.array(center)
        self.translate(-self.map_point(center))
        self._center = center

    def reset_xy(self, flip: bool = False):
        """Reset to a view looking along +Z onto the XY plane, optionally flipped."""
        s = np.linalg.norm(self._mat[:3, :3], axis=0)[0]  # current uniform scale
        self._mat = np.identity(4)
        self.translate(-self._center[0], -self._center[1], -self._center[2])
        self.scale(s)
        if flip:
            self.rotate(0, 180)

    def reset_xz(self, flip: bool = False):
        """Reset to a view looking along +Y onto the XZ plane, optionally flipped."""
        self.reset_xy()
        self.rotate(-90, 0)
        if flip:
            self.rotate(0, 180)

    def reset_yz(self, flip: bool = False):
        """Reset to a view looking along +X onto the YZ plane, optionally flipped."""
        self.reset_xy()
        self.rotate(-90, 0)
        self.rotate(0, -90)
        if flip:
            self.rotate(0, 180)

    @property
    def mat(self):
        return self._mat

    def map_point(self, point):
        p = np.array([*point, 1.0])
        p = self._mat @ p
        return p[0:3] / p[3]

    class _CenteringContext:
        def __init__(self, transform, center):
            self.transform = transform
            center = transform._center if center is None else center
            self.center = transform.map_point(center)

        def __enter__(self):
            self.transform.translate(-self.center[0], -self.center[1], -self.center[2])

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.transform.translate(self.center[0], self.center[1], self.center[2])

    def _centering(self, center):
        return self._CenteringContext(self, center)


class Camera:
    """Interactive camera that holds a transform and notifies registered observers on change."""

    def __init__(self):
        self.transform = Transform()
        self.orthographic = False
        self._observers = []
        self._observers_lock = Lock()
        self._is_moving = False
        self._is_rotating = False
        self._registered_handlers = {}
        self._dblclick_handlers = {}

    def __setstate__(self, state):
        """Restore pickled camera state (transform and projection mode)."""
        self.transform = state["transform"]
        self.orthographic = state.get("orthographic", False)
        self._observers = []
        self._observers_lock = Lock()
        self._is_moving = False
        self._is_rotating = False
        self._registered_handlers = {}
        self._dblclick_handlers = {}

    def __getstate__(self):
        """Return a minimal picklable representation of the camera."""
        return {"transform": self.transform, "orthographic": self.orthographic}

    def set_orthographic(self, value: bool):
        """Switch between orthographic and perspective projection.

        Notifies observers (which pushes the change to the JS engine in
        JS-engine mode) only when the mode actually changes.
        """
        value = bool(value)
        if value != self.orthographic:
            self.orthographic = value
            self._notify_observers()

    def register_observer(self, callback):
        """Register a callback to be called when the camera transform changes.
        
        Idempotent: registering the same callback twice has no additional effect.
        """
        with self._observers_lock:
            if callback not in self._observers:
                self._observers.append(callback)

    def unregister_observer(self, callback):
        """Remove a previously registered observer callback."""
        with self._observers_lock:
            old_len = len(self._observers)
            self._observers = [cb for cb in self._observers if cb != callback]

    def _notify_observers(self):
        """Notify all registered observers that the transform has changed."""
        with self._observers_lock:
            observers = list(self._observers)
        for cb in observers:
            cb()

    def reset(self, pmin, pmax):
        """Fit the camera to the axis-aligned box [pmin, pmax] and notify observers."""
        self.transform.init(pmin, pmax)
        self._notify_observers()

    def reset_xy(self, flip: bool = False):
        """Reset to a top-down XY view and notify observers."""
        self.transform.reset_xy(flip)
        self._notify_observers()

    def reset_xz(self, flip: bool = False):
        """Reset to an XZ view and notify observers."""
        self.transform.reset_xz(flip)
        self._notify_observers()

    def reset_yz(self, flip: bool = False):
        """Reset to a YZ view and notify observers."""
        self.transform.reset_yz(flip)
        self._notify_observers()

    def get_shader_code(self):
        return read_shader_file("camera.wgsl")

    def register_callbacks(self, input_handler, get_position_fn=None):
        """Register mouse/wheel handlers on the given input_handler.
        
        Idempotent: unregisters existing handlers for this input_handler first.
        get_position_fn is used for dblclick center-on-point (per-canvas).
        """
        # Unregister first to avoid duplicates
        self.unregister_callbacks(input_handler)

        def on_dblclick(ev):
            if get_position_fn:
                p = get_position_fn(ev["canvasX"], ev["canvasY"])
                if p is not None:
                    self.transform.set_center(p)
                    self._notify_observers()

        handlers = {
            'mousedown': self._on_mousedown,
            'mouseup': self._on_mouseup,
            'mouseout': self._on_mouseup,
            'mousemove': self._on_mousemove,
            'wheel': self._on_wheel,
            'dblclick': on_dblclick,
        }
        self._registered_handlers[id(input_handler)] = handlers

        input_handler.on_mousedown(handlers['mousedown'], ctrl=False, shift=False, alt=False)
        input_handler.on_mouseup(handlers['mouseup'], ctrl=False, shift=False, alt=False)
        input_handler.on_mouseout(handlers['mouseout'], ctrl=False, shift=False, alt=False)
        input_handler.on_mousemove(handlers['mousemove'], ctrl=False, shift=False, alt=False)
        input_handler.on_dblclick(handlers['dblclick'], ctrl=False, shift=False, alt=False)
        input_handler.on_wheel(handlers['wheel'], ctrl=False, shift=False, alt=False)

    def register_dblclick_center(self, input_handler, get_position_fn, on_center=None):
        """Register only the double-click-to-center handler (used in JS-engine
        mode, where rotate/pan/zoom are handled in the browser).

        ``on_center(p)`` overrides how the picked world point is applied. In
        JS-engine mode this routes the recenter to the engine's authoritative
        camera (so the view-translate and rotation pivot stay consistent);
        without it the centering is applied to this Python camera directly.
        """
        self.unregister_dblclick_center(input_handler)

        def on_dblclick(ev):
            if get_position_fn:
                p = get_position_fn(ev["canvasX"], ev["canvasY"])
                if p is not None:
                    if on_center is not None:
                        on_center(p)
                    else:
                        self.transform.set_center(p)
                        self._notify_observers()

        self._dblclick_handlers[id(input_handler)] = on_dblclick
        input_handler.on_dblclick(on_dblclick, ctrl=False, shift=False, alt=False)

    def unregister_dblclick_center(self, input_handler):
        """Remove a previously registered double-click-to-center handler."""
        handler = self._dblclick_handlers.pop(id(input_handler), None)
        if handler is not None:
            input_handler.unregister("dblclick", handler)

    def unregister_callbacks(self, input_handler):
        """Remove previously registered handlers from the given input_handler."""
        self.unregister_dblclick_center(input_handler)
        key = id(input_handler)
        handlers = self._registered_handlers.pop(key, None)
        if handlers is None:
            return
        input_handler.unregister("mousedown", handlers['mousedown'])
        input_handler.unregister("mouseup", handlers['mouseup'])
        input_handler.unregister("mouseout", handlers['mouseout'])
        input_handler.unregister("mousemove", handlers['mousemove'])
        input_handler.unregister("dblclick", handlers['dblclick'])
        input_handler.unregister("wheel", handlers['wheel'])

    def _on_mousedown(self, ev):
        if ev["button"] == 0:
            self._is_rotating = True
        if ev["button"] == 1:
            self._is_moving = True

    def _on_mouseup(self, _):
        self._is_moving = False
        self._is_rotating = False

    def _on_wheel(self, ev):
        self.transform.scale(min(max(1 - ev["deltaY"] / 1000, 0.5), 2), self.transform._center)
        self._notify_observers()
        if hasattr(ev, "preventDefault"):
            ev.preventDefault()

    def _on_mousemove(self, ev):
        if self._is_rotating:
            s = 0.3
            self.transform.rotate(s * ev["movementY"], s * ev["movementX"])
            self._notify_observers()
        elif self._is_moving:
            s = 0.01
            self.transform.translate(s * ev["movementX"], -s * ev["movementY"])
            self._notify_observers()
