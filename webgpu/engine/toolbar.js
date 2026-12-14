// Toolbar — icon row in the bottom right canvas corner, fades in on hover.
// Reset view, view presets, fullscreen, screenshot,
// show/hide settings panel. Depends on: Camera (camera.js).

const _TOOLBAR_CSS = `
.wgpu-toolbar { position: absolute; right: 6px; bottom: 6px; z-index: 11; display: flex; gap: 2px;
  opacity: 0; transition: opacity 0.2s; pointer-events: none; }
.wgpu-root:hover .wgpu-toolbar, .wgpu-toolbar.wgpu-open { opacity: 1; pointer-events: auto; }
.wgpu-toolbar button { width: 26px; height: 26px; padding: 3px; border: none; border-radius: 4px;
  background: var(--wgpu-button-bg); color: var(--wgpu-button-fg); box-shadow: var(--wgpu-button-shadow);
  cursor: pointer; display: flex; align-items: center; justify-content: center; }
.wgpu-toolbar button:hover { background: var(--wgpu-button-hover); }
.wgpu-toolbar button.wgpu-active { background: rgba(60, 110, 190, 0.9); color: #fff; }
.wgpu-toolbar svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round; }
.wgpu-toolbar .wgpu-popup { position: absolute; bottom: 30px; right: 0; display: none;
  grid-template-columns: repeat(3, 34px); gap: 2px; padding: 3px; border-radius: 5px;
  background: var(--wgpu-popup-bg); box-shadow: var(--wgpu-button-shadow); }
.wgpu-toolbar .wgpu-popup.wgpu-show { display: grid; }
.wgpu-toolbar .wgpu-popup button { width: 34px; font: 11px sans-serif; box-shadow: none; }
.wgpu-root:fullscreen { width: 100vw !important; max-width: none !important; background: var(--wgpu-page-bg); }
.wgpu-root:fullscreen canvas { width: 100% !important; height: 100% !important;
  max-width: none !important; aspect-ratio: auto !important; }
`;

const _TOOLBAR_ICONS = {
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4h4"/>',
  views: '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>',
  fullscreen: '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>',
  screenshot: '<path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/>',
  panel: '<path d="M4 7h16M4 12h16M4 17h16"/><circle cx="9" cy="7" r="1.6"/><circle cx="15" cy="12" r="1.6"/><circle cx="8" cy="17" r="1.6"/>',
};

class Toolbar {
  constructor(engine, canvas) {
    this.engine = engine;
    this.canvas = canvas;
    this.root = canvas.parentElement;
    this.root.classList.add('wgpu-root');
    if (getComputedStyle(this.root).position === 'static') this.root.style.position = 'relative';
    if (!document.getElementById('wgpu-toolbar-style')) {
      const style = document.createElement('style');
      style.id = 'wgpu-toolbar-style';
      style.textContent = _TOOLBAR_CSS;
      document.head.appendChild(style);
    }
    const t = engine.camera.transform;
    this._initial = { mat: new Float64Array(t._mat), center: [...t._center] };

    this.el = document.createElement('div');
    this.el.className = 'wgpu-toolbar';
    // keep clicks away from the canvas input handler
    for (const ev of ['pointerdown', 'mousedown', 'wheel', 'dblclick'])
      this.el.addEventListener(ev, (e) => e.stopPropagation());

    this._button('reset', 'Reset view', () => this.resetView());
    this._viewsButton();
    this._button('fullscreen', 'Fullscreen', () => this.toggleFullscreen());
    this._button('screenshot', 'Download screenshot', () => this.screenshot());
    this.panelButton = this._button('panel', 'Show / hide settings', () => this.togglePanel());
    this.updatePanelButton();

    this._onDocClick = (e) => { if (!this.el.contains(e.target)) this._showPopup(false); };
    document.addEventListener('pointerdown', this._onDocClick);
    this.root.appendChild(this.el);
  }

  _button(icon, title, onClick, parent = this.el) {
    const b = document.createElement('button');
    b.type = 'button';
    b.title = title;
    if (icon) b.innerHTML = `<svg viewBox="0 0 24 24">${_TOOLBAR_ICONS[icon]}</svg>`;
    b.addEventListener('click', (e) => { e.stopPropagation(); onClick(); });
    parent.appendChild(b);
    return b;
  }

  _viewsButton() {
    const wrap = document.createElement('div');
    wrap.style.position = 'relative';
    this.el.appendChild(wrap);
    this._button('views', 'View presets', () => this._showPopup(!this.popup.classList.contains('wgpu-show')), wrap);
    this.popup = document.createElement('div');
    this.popup.className = 'wgpu-popup';
    wrap.appendChild(this.popup);
    for (const [label, fn] of [
      ['+X', (t) => t.resetYZ()], ['+Y', (t) => t.resetXZ(true)], ['+Z', (t) => t.resetXY()],
      ['-X', (t) => t.resetYZ(true)], ['-Y', (t) => t.resetXZ()], ['-Z', (t) => t.resetXY(true)],
      ['Iso', (t) => { t.resetXY(); t.rotate(270, 0); t.rotate(0, -20); t.rotate(20, 0); }],
    ]) {
      const b = this._button(null, `View from ${label}`, () => { this.setView(fn); this._showPopup(false); }, this.popup);
      b.textContent = label;
    }
  }

  _showPopup(show) {
    this.popup.classList.toggle('wgpu-show', show);
    this.el.classList.toggle('wgpu-open', show);
  }

  setView(fn) {
    fn(this.engine.camera.transform);
    this._cameraChanged();
  }

  resetView() {
    const t = this.engine.camera.transform;
    t._mat = new Float64Array(this._initial.mat);
    t._center = [...this._initial.center];
    this._cameraChanged();
  }

  _cameraChanged() {
    this.engine.camera._notify();
    this.engine._notifyCameraChanged(true, true);
  }

  toggleFullscreen() {
    if (document.fullscreenElement === this.root) document.exitFullscreen();
    else if (this.root.requestFullscreen) this.root.requestFullscreen();
  }

  async screenshot() {
    const { data, width, height, format } = await this.engine.captureNextFrame();
    const px = new Uint8ClampedArray(data);
    if (format && format.startsWith('bgra')) {
      for (let i = 0; i < px.length; i += 4) { const b = px[i]; px[i] = px[i + 2]; px[i + 2] = b; }
    }
    for (let i = 3; i < px.length; i += 4) px[i] = 255;
    const c = document.createElement('canvas');
    c.width = width; c.height = height;
    c.getContext('2d').putImageData(new ImageData(px, width, height), 0, 0);
    c.toBlob((blob) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'screenshot.png';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, 'image/png');
  }

  _panelContainer() {
    const ia = this.engine.interactions;
    return ia && ia.gui ? ia.guiContainer || ia.gui.element : null;
  }

  togglePanel() {
    const c = this._panelContainer();
    if (!c) return;
    c.style.display = c.style.display === 'none' ? '' : 'none';
    this.panelButton.classList.toggle('wgpu-active', c.style.display !== 'none');
  }

  updatePanelButton() {
    const c = this._panelContainer();
    this.panelButton.style.display = c ? '' : 'none';
    if (c) this.panelButton.classList.toggle('wgpu-active', c.style.display !== 'none');
  }

  dispose() {
    document.removeEventListener('pointerdown', this._onDocClick);
    this.el.remove();
  }
}
