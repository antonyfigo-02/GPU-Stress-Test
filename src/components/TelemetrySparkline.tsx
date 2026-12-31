import { useEffect, useRef } from 'react';

export interface TelemetrySparklineProps {
  frameTimeMs: number;
  workerStepMs: number;
  fps: number;
}

const SAMPLES = 90;
const HEIGHT = 60;
const SAMPLE_INTERVAL_MS = 50;
const IRIDIUM = '#68b5c9';
const SODIUM = '#d89a5b';

/**
 * 60px dual-trace oscilloscope: frame time (iridium) and Rapier worker step
 * time (sodium), with 120fps and 60fps reference hairlines.
 */
export function TelemetrySparkline({
  frameTimeMs,
  workerStepMs,
  fps,
}: TelemetrySparklineProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const latestRef = useRef({ frameTimeMs, workerStepMs });
  latestRef.current.frameTimeMs = frameTimeMs;
  latestRef.current.workerStepMs = workerStepMs;

  const buffersRef = useRef({
    frame: new Float32Array(SAMPLES).fill(8.3),
    worker: new Float32Array(SAMPLES).fill(0.6),
    head: 0,
  });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let cssWidth = 0;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      cssWidth = Math.max(80, canvas.clientWidth);
      canvas.width = Math.round(cssWidth * dpr);
      canvas.height = Math.round(HEIGHT * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const observer =
      typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null;
    observer?.observe(canvas);

    const draw = () => {
      const buf = buffersRef.current;
      const { frameTimeMs: ft, workerStepMs: ws } = latestRef.current;
      buf.frame[buf.head] = Number.isFinite(ft) ? ft : 0;
      buf.worker[buf.head] = Number.isFinite(ws) ? ws : 0;
      buf.head = (buf.head + 1) % SAMPLES;

      let peak = 20;
      for (let i = 0; i < SAMPLES; i++) {
        if (buf.frame[i] > peak) peak = buf.frame[i];
      }
      const yMax = Math.min(80, Math.ceil(peak / 5) * 5 + 2);
      const plotTop = 4;
      const plotBottom = HEIGHT - 3;
      const plotH = plotBottom - plotTop;
      const yFor = (ms: number) =>
        plotBottom - (Math.min(ms, yMax) / yMax) * plotH;

      ctx.clearRect(0, 0, cssWidth, HEIGHT);

      // Reference hairlines
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.strokeStyle = 'rgba(236, 234, 228, 0.16)';
      for (const ref of [8.3, 16.7]) {
        const y = Math.round(yFor(ref)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(cssWidth, y);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      ctx.font = '500 8px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = 'rgba(155, 163, 176, 0.62)';
      ctx.textAlign = 'right';
      ctx.fillText('120', cssWidth - 2, yFor(8.3) - 2);
      ctx.fillText('60', cssWidth - 2, yFor(16.7) - 2);

      const step = cssWidth / (SAMPLES - 1);

      // Frame time trace with gradient fill
      ctx.beginPath();
      for (let i = 0; i < SAMPLES; i++) {
        const idx = (buf.head + i) % SAMPLES;
        const x = i * step;
        const y = yFor(buf.frame[idx]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.lineJoin = 'round';
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = IRIDIUM;
      ctx.stroke();

      ctx.lineTo(cssWidth, plotBottom);
      ctx.lineTo(0, plotBottom);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, plotTop, 0, plotBottom);
      grad.addColorStop(0, 'rgba(104, 181, 201, 0.22)');
      grad.addColorStop(1, 'rgba(104, 181, 201, 0)');
      ctx.fillStyle = grad;
      ctx.fill();

      // Worker step trace
      ctx.beginPath();
      for (let i = 0; i < SAMPLES; i++) {
        const idx = (buf.head + i) % SAMPLES;
        const x = i * step;
        const y = yFor(buf.worker[idx]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.lineWidth = 1.35;
      ctx.strokeStyle = SODIUM;
      ctx.stroke();
    };

    draw();
    const interval = window.setInterval(draw, SAMPLE_INTERVAL_MS);

    return () => {
      window.clearInterval(interval);
      observer?.disconnect();
    };
  }, []);

  return (
    <div className="telemetry-sparkline">
      <div className="telemetry-sparkline__legend">
        <span className="telemetry-sparkline__key telemetry-sparkline__key--frame">
          Frame {frameTimeMs.toFixed(1)} ms
        </span>
        <span className="telemetry-sparkline__key telemetry-sparkline__key--worker">
          Worker {workerStepMs.toFixed(2)} ms
        </span>
        <span className="telemetry-sparkline__key telemetry-sparkline__key--fps">
          {Math.round(fps)} fps
        </span>
      </div>
      <canvas
        ref={canvasRef}
        className="telemetry-sparkline__canvas"
        role="img"
        aria-label={`Frame time ${frameTimeMs.toFixed(1)} milliseconds, physics worker step ${workerStepMs.toFixed(2)} milliseconds`}
      />
    </div>
  );
}

export default TelemetrySparkline;
