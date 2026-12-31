import { useEffect, useRef, useState } from 'react';

export interface MagneticCursorProps {
  wellActive: boolean;
  wellCharge: number;
}

const FINE_POINTER_QUERY = '(hover: hover) and (pointer: fine)';
const MAGNETIC_SELECTOR = 'button, a, [role="button"], [data-magnetic]';
const RANGE_SELECTOR = 'input[type="range"]';
const UI_SELECTOR = '[data-ui-interactive]';

const BASE_SIZE = 28;
const HOVER_SIZE = 42;
const WELL_SIZE = 22;
const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 19;

function useFinePointer(): boolean {
  const [fine, setFine] = useState<boolean>(() =>
    typeof window !== 'undefined' && typeof window.matchMedia === 'function'
      ? window.matchMedia(FINE_POINTER_QUERY).matches
      : false
  );

  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return;
    const mq = window.matchMedia(FINE_POINTER_QUERY);
    const update = () => setFine(mq.matches);
    update();
    mq.addEventListener('change', update);
    return () => mq.removeEventListener('change', update);
  }, []);

  return fine;
}

/**
 * Lag-free desktop reticle: a zero-latency pip plus a velocity-stretching ring
 * that magnetises toward controls, stays crisp on range sliders, and becomes a
 * radial tension gauge while a Gravity Well charges.
 */
export function MagneticCursor({ wellActive, wellCharge }: MagneticCursorProps) {
  const enabled = useFinePointer();

  const pipRef = useRef<HTMLDivElement | null>(null);
  const ringRef = useRef<HTMLDivElement | null>(null);
  const gaugeRef = useRef<SVGCircleElement | null>(null);

  const wellRef = useRef({ active: wellActive, charge: wellCharge });
  wellRef.current.active = wellActive;
  wellRef.current.charge = wellCharge;

  useEffect(() => {
    if (!enabled) return;

    const root = document.documentElement;
    root.classList.add('has-magnetic-cursor');

    const state = {
      x: -100,
      y: -100,
      ringX: -100,
      ringY: -100,
      prevX: -100,
      prevY: -100,
      velX: 0,
      velY: 0,
      size: BASE_SIZE,
      stretch: 1,
      angle: 0,
      visible: false,
      pressed: false,
      magnetTarget: null as HTMLElement | null,
      overRange: false,
      overUi: false,
      gauge: 0,
    };

    let rafId = 0;

    const onMove = (e: PointerEvent) => {
      if (e.pointerType !== 'mouse' && e.pointerType !== 'pen') return;
      state.x = e.clientX;
      state.y = e.clientY;
      if (!state.visible) {
        state.visible = true;
        state.ringX = e.clientX;
        state.ringY = e.clientY;
        state.prevX = e.clientX;
        state.prevY = e.clientY;
      }

      const target = e.target as Element | null;
      if (target && typeof target.closest === 'function') {
        state.overRange = Boolean(target.closest(RANGE_SELECTOR));
        state.overUi = Boolean(target.closest(UI_SELECTOR));
        const magnet = state.overRange
          ? null
          : (target.closest(MAGNETIC_SELECTOR) as HTMLElement | null);
        state.magnetTarget = magnet;
      } else {
        state.overRange = false;
        state.overUi = false;
        state.magnetTarget = null;
      }
    };

    const onDown = () => {
      state.pressed = true;
    };
    const onUp = () => {
      state.pressed = false;
    };
    const onLeave = () => {
      state.visible = false;
    };

    const tick = () => {
      rafId = window.requestAnimationFrame(tick);

      const pip = pipRef.current;
      const ring = ringRef.current;
      if (!pip || !ring) return;

      const { active: wellOn, charge } = wellRef.current;

      // Crisp mode on sliders, or while pressing any HUD control
      const crisp = state.overRange || (state.pressed && state.overUi);

      let targetX = state.x;
      let targetY = state.y;
      let targetSize = BASE_SIZE;

      if (wellOn) {
        targetSize = WELL_SIZE + 6 * (1 - charge);
      } else if (state.magnetTarget && !crisp) {
        const rect = state.magnetTarget.getBoundingClientRect();
        const cx = rect.left + rect.width / 2;
        const cy = rect.top + rect.height / 2;
        targetX = state.x + (cx - state.x) * 0.2;
        targetY = state.y + (cy - state.y) * 0.2;
        targetSize = HOVER_SIZE;
      }

      const follow = crisp || wellOn ? 0.75 : 0.34;
      state.ringX += (targetX - state.ringX) * follow;
      state.ringY += (targetY - state.ringY) * follow;
      state.size += (targetSize - state.size) * 0.22;

      // Velocity vector deformation
      const dx = state.x - state.prevX;
      const dy = state.y - state.prevY;
      state.prevX = state.x;
      state.prevY = state.y;
      state.velX = state.velX * 0.6 + dx * 0.4;
      state.velY = state.velY * 0.6 + dy * 0.4;
      const speed = Math.hypot(state.velX, state.velY);

      const stretchTarget =
        crisp || wellOn || state.magnetTarget
          ? 1
          : Math.min(1.55, 1 + speed * 0.022);
      state.stretch += (stretchTarget - state.stretch) * 0.25;
      if (speed > 0.6) {
        state.angle = Math.atan2(state.velY, state.velX);
      }
      const squash = 1 / Math.sqrt(state.stretch);

      const scale = state.size / BASE_SIZE;
      const opacity = state.visible ? 1 : 0;

      pip.style.transform = `translate3d(${state.x}px, ${state.y}px, 0) translate(-50%, -50%)`;
      pip.style.opacity = String(opacity);

      ring.style.transform =
        `translate3d(${state.ringX}px, ${state.ringY}px, 0) translate(-50%, -50%) ` +
        `rotate(${state.angle}rad) scale(${(state.stretch * scale).toFixed(4)}, ${(squash * scale).toFixed(4)})`;
      ring.style.opacity = String(opacity);

      ring.classList.toggle('is-magnetic', Boolean(state.magnetTarget) && !crisp && !wellOn);
      ring.classList.toggle('is-charging', wellOn);
      ring.classList.toggle('is-crisp', crisp);

      // Radial tension gauge
      state.gauge += ((wellOn ? charge : 0) - state.gauge) * 0.3;
      const gauge = gaugeRef.current;
      if (gauge) {
        gauge.style.strokeDashoffset = String(
          (GAUGE_CIRCUMFERENCE * (1 - state.gauge)).toFixed(2)
        );
      }
    };

    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onDown, { passive: true });
    window.addEventListener('pointerup', onUp, { passive: true });
    window.addEventListener('blur', onUp);
    document.addEventListener('mouseleave', onLeave);
    rafId = window.requestAnimationFrame(tick);

    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerdown', onDown);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('blur', onUp);
      document.removeEventListener('mouseleave', onLeave);
      root.classList.remove('has-magnetic-cursor');
    };
  }, [enabled]);

  if (!enabled) return null;

  return (
    <div className="magnetic-cursor" aria-hidden="true">
      <div ref={ringRef} className="magnetic-cursor__ring">
        <svg className="magnetic-cursor__gauge" viewBox="0 0 44 44">
          <circle
            ref={gaugeRef}
            cx="22"
            cy="22"
            r="19"
            strokeDasharray={GAUGE_CIRCUMFERENCE.toFixed(2)}
            strokeDashoffset={GAUGE_CIRCUMFERENCE.toFixed(2)}
          />
        </svg>
      </div>
      <div ref={pipRef} className="magnetic-cursor__pip" />
    </div>
  );
}

export default MagneticCursor;
