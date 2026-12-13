import os
import re
from pathlib import Path

_engine_dir = Path(__file__).parent
_js_files = ["format.js", "compute.js", "camera.js", "input.js", "interactions.js", "engine.js"]
_tweakpane_file = "tweakpane.min.js"


def _power_preference():
    pref = os.environ.get("WEBGPU_POWER_PREFERENCE", "high-performance")
    return pref if pref in ("high-performance", "low-power") else "high-performance"


def _tweakpane_js():
    src = (_engine_dir / _tweakpane_file).read_text()
    m = re.search(r"export\s*\{([^}]*)\}\s*;?\s*$", src)
    if m is None:
        raise RuntimeError(f"unexpected format of {_tweakpane_file}")
    names = []
    for spec in m.group(1).split(","):
        local, _, exported = spec.strip().partition(" as ")
        names.append(f"{(exported or local).strip()}: {local.strip()}")
    body = src[: m.start()] + "return {" + ", ".join(names) + "};"
    return f'const Tweakpane = (() => {{ "use strict";\n{body}\n}})();'


# Remove export statements for inlining
def engine_sources():
    parts = [_tweakpane_js()]
    for f in _js_files:
        parts.append(f"// --- {f} ---")
        parts.append((_engine_dir / f).read_text().replace("export ", ""))
    return "\n".join(parts)


def _load_js():
    pref = _power_preference()
    return "\n".join(
        [
            "if (typeof window !== 'undefined') { window.__webgpuPowerPreference = "
            f"'{pref}'; }}",
            "if (typeof window === 'undefined' || !window.RenderEngine) {",
            engine_sources(),
            "if (typeof window !== 'undefined') { window.RenderEngine = RenderEngine; }",
            "}",
        ]
    )

engine_js = _load_js()
