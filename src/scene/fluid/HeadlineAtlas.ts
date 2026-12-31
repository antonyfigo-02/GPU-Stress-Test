import * as THREE from 'three/webgpu';
import { ALCOVES } from '../../data/alcoves';
import type { AlcoveDefinition } from '../../types/engine';

/**
 * Safeguard #4 & #5 — Pre-rasterized Offscreen Canvas Typography Atlas
 * with 2000ms Preloader Font Timeout Guard.
 *
 * Races `Instrument Serif` + `Plus Jakarta Sans` font loading against a 2000ms
 * fallback guard so `AetheriumEngine.init()` never hangs on slow networks, and
 * hot-upgrades the 5 persistent alcove `<canvas>` caches in the background if
 * web fonts finish arriving later. Composites only visible chambers during
 * active scroll transitions so idle hover incurs 0 CPU draws and 0 GPU uploads.
 */
export class HeadlineAtlas {
  private readonly alcoveCanvases: HTMLCanvasElement[];
  private readonly displayCanvas: HTMLCanvasElement;
  private readonly displayCtx: CanvasRenderingContext2D | null;
  private texture: THREE.CanvasTexture;

  private cssWidth = 1280;
  private cssHeight = 720;
  private dpr = 1;
  private fontsLoaded = false;
  private disposed = false;
  private lastRenderedProgress = -1;
  private needsComposite = true;

  constructor(initialWidth = 1280, initialHeight = 720) {
    this.alcoveCanvases = ALCOVES.map(() => document.createElement('canvas'));
    this.displayCanvas = document.createElement('canvas');
    this.displayCtx = this.displayCanvas.getContext('2d');

    this.applyDimensions(initialWidth, initialHeight);
    this.texture = this.buildCanvasTexture();
    this.rasterizeAllAlcoves();
    this.compositeAtProgress(0, true);
  }

  /**
   * Safeguard #5 — Races explicit `Instrument Serif` + `Plus Jakarta Sans`
   * loading against a 2000ms fallback timeout so `AetheriumEngine.init()` and
   * `AperturePreloader` never stall on slow networks. If the timeout wins,
   * renders immediately with fallback serif metrics and attaches a non-blocking
   * `.then(...)` to re-rasterize all 5 chamber canvases when fonts arrive.
   */
  async initFonts(): Promise<void> {
    if (this.disposed) return;

    if (typeof document !== 'undefined' && document.fonts) {
      const fontLoadPromise = Promise.all([
        document.fonts.load('400 72px "Instrument Serif"'),
        document.fonts.load('italic 400 72px "Instrument Serif"'),
        document.fonts.load('500 13px "Plus Jakarta Sans"'),
        document.fonts.ready,
      ]);

      let timedOut = false;
      let timerId: ReturnType<typeof setTimeout> | null = null;

      const timeoutGuard = new Promise<'timeout'>((resolve) => {
        timerId = setTimeout(() => {
          timedOut = true;
          resolve('timeout');
        }, 2000);
      });

      try {
        await Promise.race([
          fontLoadPromise.then(() => 'loaded' as const),
          timeoutGuard,
        ]);
      } catch {
        // Proceed gracefully with fallback serif metrics if font API rejects
      } finally {
        if (timerId !== null) {
          clearTimeout(timerId);
        }
      }

      if (timedOut) {
        fontLoadPromise
          .then(() => {
            this.refreshAllChambers();
          })
          .catch(() => {
            // Keep fallback serif rendering if late font load rejects
          });
      }
    }

    this.refreshAllChambers();
  }

  private refreshAllChambers(): void {
    if (this.disposed) return;

    this.fontsLoaded = true;
    this.rasterizeAllAlcoves();
    this.needsComposite = true;
    this.compositeAtProgress(
      this.lastRenderedProgress >= 0 ? this.lastRenderedProgress : 0,
      true
    );
    this.texture.needsUpdate = true;
  }

  getTexture(): THREE.CanvasTexture {
    return this.texture;
  }

  isReady(): boolean {
    return this.fontsLoaded;
  }

  /**
   * Resizes the 5 cached alcove canvases + active display canvas and allocates
   * a fresh immutable-storage-safe `THREE.CanvasTexture`.
   */
  resize(width: number, height: number): THREE.CanvasTexture {
    const nextW = Math.max(1, Math.round(width));
    const nextH = Math.max(1, Math.round(height));
    const nextDpr = this.computeDpr();

    if (
      nextW === this.cssWidth &&
      nextH === this.cssHeight &&
      nextDpr === this.dpr
    ) {
      return this.texture;
    }

    this.applyDimensions(nextW, nextH);
    this.rasterizeAllAlcoves();

    const oldTexture = this.texture;
    this.texture = this.buildCanvasTexture();
    oldTexture.dispose();

    this.needsComposite = true;
    this.compositeAtProgress(
      this.lastRenderedProgress >= 0 ? this.lastRenderedProgress : 0,
      true
    );

    return this.texture;
  }

  /**
   * Composites the 1-2 visible alcove caches onto `displayCanvas` ONLY when
   * `scrollProgress` changes beyond threshold. Returns `true` if updated.
   */
  updateScroll(scrollProgress: number): boolean {
    const clamped = Math.min(1, Math.max(0, scrollProgress));
    if (
      !this.needsComposite &&
      Math.abs(clamped - this.lastRenderedProgress) <= 0.0004
    ) {
      return false;
    }

    this.compositeAtProgress(clamped, false);
    return true;
  }

  /**
   * Constructs a fresh `THREE.CanvasTexture` wrapping `displayCanvas` when
   * hot-swapping between WebGPU and WebGL 2 so the new backend never touches
   * a GPU texture handle owned by a disposed renderer.
   */
  recreateTextureForBackend(): THREE.CanvasTexture {
    this.texture = this.buildCanvasTexture();
    this.texture.needsUpdate = true;
    return this.texture;
  }

  dispose(): void {
    this.disposed = true;
    this.texture.dispose();
  }

  private computeDpr(): number {
    if (typeof window === 'undefined') return 1;
    return Math.min(window.devicePixelRatio || 1, 2);
  }

  private applyDimensions(width: number, height: number): void {
    this.cssWidth = Math.max(1, Math.round(width));
    this.cssHeight = Math.max(1, Math.round(height));
    this.dpr = this.computeDpr();

    const pixelW = Math.max(1, Math.round(this.cssWidth * this.dpr));
    const pixelH = Math.max(1, Math.round(this.cssHeight * this.dpr));

    this.displayCanvas.width = pixelW;
    this.displayCanvas.height = pixelH;

    for (const canvas of this.alcoveCanvases) {
      canvas.width = pixelW;
      canvas.height = pixelH;
    }
  }

  private buildCanvasTexture(): THREE.CanvasTexture {
    const tex = new THREE.CanvasTexture(this.displayCanvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  }

  private rasterizeAllAlcoves(): void {
    for (let i = 0; i < ALCOVES.length; i++) {
      this.rasterizeAlcove(this.alcoveCanvases[i], ALCOVES[i]);
    }
  }

  private rasterizeAlcove(
    canvas: HTMLCanvasElement,
    alcove: AlcoveDefinition
  ): void {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = this.cssWidth;
    const h = this.cssHeight;

    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const { align, insetXPct, headlineTopVh, proseTopVh } = alcove.layout;
    const insetPx = (insetXPct / 100) * w;
    const anchorX = align === 'left' ? insetPx : w - insetPx;

    const subtitleTopY = (headlineTopVh / 100) * h;
    const proseTopY = (proseTopVh / 100) * h;

    ctx.textAlign = align;
    ctx.textBaseline = 'top';

    // Quiet chamber subtitle right above the monumental serif headline
    const subtitleSize = Math.max(11, Math.min(13, w * 0.011 + 4));
    ctx.font = `500 ${subtitleSize.toFixed(1)}px "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif`;
    ctx.fillStyle = '#9ba3b0';
    ctx.fillText(alcove.subtitle, anchorX, subtitleTopY);

    // Monumental Instrument Serif headline fitted cleanly above proseTopVh
    const headlineStartY = subtitleTopY + subtitleSize + Math.max(8, h * 0.012);
    const availableBandH = Math.max(40, proseTopY - headlineStartY - 12);
    const maxColumnWidth = Math.max(240, w - insetPx * 2) * 0.84;

    let headlinePx = Math.min(92, Math.max(44, w * 0.062));
    headlinePx = Math.min(headlinePx, availableBandH * 0.94);

    ctx.font = `400 ${headlinePx.toFixed(1)}px "Instrument Serif", Georgia, serif`;

    let lines = this.wrapHeadline(ctx, alcove.title, maxColumnWidth);
    if (lines.length > 1) {
      const multiLineCap = (availableBandH / (lines.length * 0.96)) * 0.94;
      if (headlinePx > multiLineCap) {
        headlinePx = Math.max(32, multiLineCap);
        ctx.font = `400 ${headlinePx.toFixed(1)}px "Instrument Serif", Georgia, serif`;
        lines = this.wrapHeadline(ctx, alcove.title, maxColumnWidth);
      }
    }

    ctx.fillStyle = '#eceae4';
    const lineStep = headlinePx * 0.95;
    for (let idx = 0; idx < lines.length; idx++) {
      ctx.fillText(lines[idx], anchorX, headlineStartY + idx * lineStep);
    }

    ctx.restore();
  }

  private wrapHeadline(
    ctx: CanvasRenderingContext2D,
    text: string,
    maxWidth: number
  ): string[] {
    if (ctx.measureText(text).width <= maxWidth) {
      return [text];
    }

    const words = text.split(/\s+/);
    const lines: string[] = [];
    let current = '';

    for (const word of words) {
      const candidate = current ? `${current} ${word}` : word;
      if (current && ctx.measureText(candidate).width > maxWidth) {
        lines.push(current);
        current = word;
      } else {
        current = candidate;
      }
    }

    if (current) {
      lines.push(current);
    }

    return lines;
  }

  private compositeAtProgress(scrollProgress: number, force: boolean): void {
    const ctx = this.displayCtx;
    if (!ctx) return;

    const pixelW = this.displayCanvas.width;
    const pixelH = this.displayCanvas.height;

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, pixelW, pixelH);

    const chamberSpan = Math.max(1, ALCOVES.length - 1);
    const scaled = scrollProgress * chamberSpan;
    const fadeRadius = 0.54;
    const parallaxSpanPx = pixelH * 0.072;

    for (let i = 0; i < ALCOVES.length; i++) {
      const dist = scaled - i;
      const absDist = Math.abs(dist);
      if (absDist >= fadeRadius) continue;

      const t = 1 - absDist / fadeRadius;
      const smoothOpacity = t * t * (3 - 2 * t);
      if (smoothOpacity <= 0.005) continue;

      const offsetY = -dist * parallaxSpanPx;
      ctx.globalAlpha = smoothOpacity;
      ctx.drawImage(this.alcoveCanvases[i], 0, offsetY);
    }

    ctx.restore();

    this.lastRenderedProgress = scrollProgress;
    this.needsComposite = false;
    if (force || this.texture) {
      this.texture.needsUpdate = true;
    }
  }
}
