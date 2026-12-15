"""Helpers to build generic 'gui' Interaction entries from Python.

The exported HTML's `gui` JS handler interprets the schema produced here:
controls bind to a small `vars` dict; `writes` describe how those vars (and a
`t` parameter, in seconds) map to GPU buffer writes, either per-frame
(animation) or one-shot on a var change (`trigger`).
"""

from dataclasses import dataclass, field
from typing import Any

from .format import Interaction


@dataclass
class Target:
    buffer_id: str
    offset: int = 0
    dtype: str = "f32"  # "f32" | "u32" | "i32"

    def to_dict(self):
        return {"buffer_id": self.buffer_id, "offset": self.offset, "dtype": self.dtype}


@dataclass
class VarTarget:
    """Write target that sets a gui var instead of a GPU buffer (e.g. for a Monitor).
    ``folder`` sets the var of another panel folder (cascading its triggers)."""

    var: str
    folder: str | None = None

    def to_dict(self):
        return {"var": self.var, **({"folder": self.folder} if self.folder else {})}


@dataclass
class _Control:
    visible_if: str | None = field(default=None, kw_only=True)  # JS predicate over vars
    clears: str | None = field(default=None, kw_only=True)  # checkbox var a manual edit switches off
    # ViewSettings path ("section.key" or a list of keys) the control reproduces in "Copy as Python"
    setting: str | list | None = field(default=None, kw_only=True)
    # JS expr over vars giving the setting value (default: the var), null removes it
    setting_expr: str | None = field(default=None, kw_only=True)

    def initial(self):
        return self.default

    def _dict(self, kind, **opts):
        d = {"kind": kind, "var": self.var, "name": self.name or self.var, **opts}
        for key in ("visible_if", "clears", "setting", "setting_expr"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        return d


@dataclass
class Checkbox(_Control):
    var: str
    name: str | None = None
    default: bool = False

    def initial(self):
        return bool(self.default)

    def to_dict(self):
        return self._dict("checkbox")


@dataclass
class Slider(_Control):
    var: str
    name: str | None = None
    default: float = 0.0
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01

    def to_dict(self):
        return self._dict("slider", min=self.min, max=self.max, step=self.step)


@dataclass
class NumberInput(_Control):
    """Unbounded number field; ``step`` only sets the arrow-key / drag increment."""

    var: str
    name: str | None = None
    default: float = 0.0
    step: float | None = None

    def to_dict(self):
        return self._dict("number", **({"step": self.step} if self.step else {}))


@dataclass
class Separator(_Control):
    var: str = "_sep"
    name: str | None = None

    def initial(self):
        return None

    def to_dict(self):
        return {"kind": "separator", "var": self.var}


@dataclass
class Dropdown(_Control):
    var: str
    options: dict
    name: str | None = None
    default: Any = None

    def to_dict(self):
        return self._dict("dropdown", options=self.options)


@dataclass
class Button(_Control):
    """Var counts clicks; use ``Write(trigger=var)`` to react on click."""

    var: str
    name: str | None = None
    default: int = 0

    def to_dict(self):
        return self._dict("button")


@dataclass
class Interval(_Control):
    """Range slider, var is ``{"min": lo, "max": hi}``."""

    var: str
    name: str | None = None
    default: tuple = (0.0, 1.0)
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01

    def initial(self):
        return {"min": float(self.default[0]), "max": float(self.default[1])}

    def to_dict(self):
        return self._dict("interval", min=self.min, max=self.max, step=self.step)


@dataclass
class Point3d(_Control):
    """Var is ``{"x", "y", "z"}``; min/max/step apply to every axis."""

    var: str
    name: str | None = None
    default: tuple = (0.0, 0.0, 0.0)
    min: float | None = None
    max: float | None = None
    step: float = 0.01

    def initial(self):
        return dict(zip("xyz", map(float, self.default)))

    def to_dict(self):
        axis = {"step": self.step}
        if self.min is not None:
            axis["min"] = self.min
        if self.max is not None:
            axis["max"] = self.max
        return self._dict("point3d", axis=axis)


@dataclass
class Color(_Control):
    """Var is ``{"r", "g", "b"[, "a"]}`` with floats in [0, 1]."""

    var: str
    name: str | None = None
    default: tuple = (1.0, 1.0, 1.0)

    def initial(self):
        return dict(zip("rgba", map(float, self.default)))

    def to_dict(self):
        return self._dict("color")


@dataclass
class Monitor(_Control):
    """Read-only display of a var, typically set via ``VarTarget``."""

    var: str
    name: str | None = None
    default: Any = 0.0
    digits: int | None = None

    def to_dict(self):
        return self._dict("monitor", digits=self.digits)


@dataclass
class Write:
    targets: list  # list[Target | VarTarget]
    expr: str | None = None       # JS expression over vars + t
    value: Any = None             # constant (used if expr is None)
    when: str | None = None       # JS predicate; if falsy, skip write
    trigger: str | None = None    # var name; one-shot on change instead of per-frame
    init: bool = False            # also run once when the panel is set up

    def to_dict(self):
        d = {"targets": [t.to_dict() for t in self.targets]}
        if self.init: d["init"] = True
        if self.expr is not None: d["expr"] = self.expr
        if self.value is not None: d["value"] = self.value
        if self.when is not None: d["when"] = self.when
        if self.trigger is not None: d["trigger"] = self.trigger
        return d


def gui_interaction(label, controls, writes, vars=None, open=False, visible_if=None) -> Interaction:
    """Build a generic ``gui`` ``Interaction``.

    ``vars`` defaults to the initial values of all controls.
    Set ``open=True`` to have the folder expanded by default.
    ``visible_if`` is a JS predicate over vars hiding the whole folder.
    """
    if vars is None:
        vars = {c.var: c.initial() for c in controls if c.initial() is not None}
    config = {
        "label": label,
        "vars": vars,
        "controls": [c.to_dict() for c in controls],
        "writes": [w.to_dict() for w in writes],
    }
    if open:
        config["open"] = True
    if visible_if is not None:
        config["visible_if"] = visible_if
    return Interaction(
        type="gui",
        buffer_id="",  # unused by gui handler
        config=config,
    )
