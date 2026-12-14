"""Standalone HTML page showing an exported scene blob (engine inlined, works offline)."""

import base64
import html


def scene_html(blob: bytes, title: str = "WebGPU scene") -> str:
    from ..engine import engine_js

    blob_b64 = base64.b64encode(blob).decode()
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  html, body {{ margin: 0; height: 100%; overflow: hidden; }}
  #scene_root {{ position: relative; width: 100%; height: 100%; }}
  #scene_canvas {{ display: block; width: 100%; height: 100%; touch-action: none; }}
  #scene_lilgui {{ position: absolute; top: 0; right: 0; z-index: 10; }}
</style>
</head>
<body>
<div id="scene_root">
  <canvas id="scene_canvas"></canvas>
  <div id="scene_lilgui"></div>
</div>
<script>
{engine_js}
</script>
<script>
RenderEngine.create("scene_canvas", "{blob_b64}").then((e) => {{
  document.getElementById("scene_canvas").__engine = e;
}});
</script>
</body>
</html>
"""
