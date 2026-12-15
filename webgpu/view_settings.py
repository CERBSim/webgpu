"""Viewer state shared by Draw arguments, the GUI panel and settings export.

``ViewSettings`` groups the user-adjustable view state into sections. Each
section is a dataclass, the whole object round-trips through a nested dict::

    s = ViewSettings()
    s.update({"colormap": {"min": 0, "max": 1}, "clipping": {"enable": True}})
    s.to_dict()  # only values differing from the defaults
    ViewSettings.from_dict(s.to_dict()) == s

Applications extend it by subclassing (new sections or derived section types).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np


@dataclass
class CameraSettings:
    euler_angles: tuple | None = None  # degrees, optional 4th entry: rotation order ("XYZ")
    transformations: list | None = None  # [{"type": "rotateX"|"rotateY"|"rotateZ", "angle": deg}
    #                                       | {"type": "move", "dir": [x, y, z], "dist": d}]
    center: tuple | None = None  # rotation center, None: bounding box center
    radius: float | None = None  # radius of the shown region, None: bounding box
    orthographic: bool = False

    def apply(self, camera, pmin, pmax):
        """Frame ``[pmin, pmax]`` (or center/radius), then apply the rotations.

        With euler angles or transformations the start view looks onto the XY plane (webgui).
        """
        t = camera.transform
        rotated = self.euler_angles is not None or bool(self.transformations)
        t.init(pmin, pmax, center=self.center, radius=self.radius, default_rotation=not rotated)
        if self.euler_angles is not None:
            a = self.euler_angles
            t.rotate_euler(a[:3], a[3] if len(a) > 3 else "XYZ")
        for tr in self.transformations or []:
            kind = tr["type"]
            if kind in ("rotateX", "rotateY", "rotateZ"):
                t.rotate_axis(kind[-1], tr["angle"])
            elif kind == "move":
                t.translate(np.asarray(tr["dir"], dtype=float) * tr.get("dist", 1.0))
            else:
                raise ValueError(f"unknown camera transformation '{kind}'")
        camera.orthographic = self.orthographic
        camera._notify_observers()


@dataclass
class ColormapSettings:
    autoscale: bool = True
    min: float | None = None  # None: from data
    max: float | None = None
    n_colors: int = 8
    colormap: str = "matlab:jet"
    discrete: bool = False
    show_colorbar: bool = True

    def apply(self, colormap):
        """Given bounds stay fixed, missing ones come from the data
        (on every frame with ``autoscale``, else only on the first one)."""
        colormap.set_colormap(self.colormap)
        colormap.set_n_colors(self.n_colors)
        colormap.set_discrete(self.discrete)
        if self.min is not None and self.max is not None:
            colormap.set_min_max(self.min, self.max)
        else:
            colormap.autoscale = True
            colormap.fixed_min, colormap.fixed_max = self.min, self.max
            colormap.autoscale_once = not self.autoscale


@dataclass
class ClippingSettings:
    """Plane through ``center + offset * normal``, the side ``normal`` points to is cut away."""

    enable: bool = False
    normal: tuple = (0.0, -1.0, 0.0)
    center: tuple | None = None  # None: bounding box center
    offset: float = 0.0

    def apply(self, clipping, default_center):
        clipping.mode = clipping.Mode.PLANE if self.enable else clipping.Mode.DISABLED
        clipping.normal = [float(v) for v in self.normal]
        clipping.center = [float(v) for v in (default_center if self.center is None else self.center)]
        clipping.offset = float(self.offset)


@dataclass
class LightSettings:
    ambient: float = 0.15
    diffuse: float = 0.75
    specular: float = 0.03
    shininess: float = 16.0

    def apply(self, light):
        light.ambient = self.ambient
        light.diffuse = self.diffuse
        light.specular = self.specular
        light.shininess = self.shininess


@dataclass
class ViewOptions:
    gizmo: bool = True
    background: tuple | None = None  # rgb(a) in [0, 1], None: theme default


@dataclass
class ViewSettings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    colormap: ColormapSettings = field(default_factory=ColormapSettings)
    clipping: ClippingSettings = field(default_factory=ClippingSettings)
    light: LightSettings = field(default_factory=LightSettings)
    view: ViewOptions = field(default_factory=ViewOptions)

    @classmethod
    def from_dict(cls, data: dict | None = None, **sections):
        return cls().update(data, **sections)

    def update(self, data: dict | ViewSettings | None = None, **sections):
        """Merge ``{section: {field: value}}`` (or another instance) into self, returns self."""
        if isinstance(data, ViewSettings):
            data = data.to_dict()
        _merge(self, {**(data or {}), **sections}, type(self).__name__)
        return self

    def to_dict(self, only_changed: bool = True) -> dict:
        return _to_dict(self, type(self)() if only_changed else None)

    def copy(self):
        return copy.deepcopy(self)


def _merge(obj, data: dict, path: str):
    by_name = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        f = by_name.get(key)
        if f is None:
            raise ValueError(f"unknown setting '{path}.{key}', allowed: {', '.join(by_name)}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if is_dataclass(value):
                value = _to_dict(value, None)
            if not isinstance(value, dict):
                raise TypeError(f"setting '{path}.{key}' expects a dict, got {type(value).__name__}")
            _merge(current, value, f"{path}.{key}")
        else:
            if "tuple" in str(f.type) and value is not None and not isinstance(value, (str, dict)):
                value = tuple(value)
            setattr(obj, key, copy.deepcopy(value))


def _to_dict(obj, default) -> dict:
    out = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        ref = getattr(default, f.name) if default is not None else None
        if is_dataclass(value):
            sub = _to_dict(value, ref)
            if sub or default is None:
                out[f.name] = sub
        elif default is None or value != ref:
            out[f.name] = copy.deepcopy(value)
    return out
