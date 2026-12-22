"""Events arriving while a scene is built."""

import threading
from types import SimpleNamespace

from webgpu.scene import Scene


def test_events_during_build_do_not_wait_and_are_not_lost(monkeypatch):
    scene = Scene.__new__(Scene)
    scene._init_update_state()
    scene.canvas = SimpleNamespace(
        height=1, canvas=SimpleNamespace(offsetWidth=1, offsetHeight=1)
    )
    scene.options = SimpleNamespace(camera=None)
    scene._camera_change_from_js = False

    def events():
        scene._on_resize()
        scene._on_camera_changed()
        scene._on_visibility_changed(True)

    names = ["_on_resize", "_on_camera_changed", "_on_visibility_changed"]
    handled = []
    with scene._building():
        t = threading.Thread(target=events, daemon=True)
        t.start()
        t.join(5)
        assert not t.is_alive()
        for name in names:
            monkeypatch.setattr(scene, name, lambda *a, n=name: handled.append(n))
    assert handled == names
