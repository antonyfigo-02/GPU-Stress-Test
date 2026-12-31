import { useEffect, useRef, useState } from 'react';

export interface AperturePreloaderProps {
  ready: boolean;
}

type Phase = 'sealed' | 'dilating' | 'gone';

const SETTLE_MS = 280;
const DILATE_MS = 1200;
const REDUCED_MS = 200;

const IRIS_BLADES = 9;

/**
 * 1.2s architectural oculus preloader. The shutter stops intercepting input the
 * moment `ready` flips, then dilates open and unmounts entirely.
 */
export function AperturePreloader({ ready }: AperturePreloaderProps) {
  const [phase, setPhase] = useState<Phase>('sealed');
  const startedRef = useRef(false);

  useEffect(() => {
    if (!ready || startedRef.current) return;
    startedRef.current = true;

    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const settle = window.setTimeout(
      () => setPhase('dilating'),
      reduced ? 0 : SETTLE_MS
    );
    const unmount = window.setTimeout(
      () => setPhase('gone'),
      (reduced ? REDUCED_MS : SETTLE_MS + DILATE_MS) + 40
    );

    return () => {
      window.clearTimeout(settle);
      window.clearTimeout(unmount);
    };
  }, [ready]);

  if (phase === 'gone') return null;

  return (
    <div
      className={`aperture-preloader${ready ? ' is-ready' : ''}${
        phase === 'dilating' ? ' is-dilating' : ''
      }`}
      role="status"
      aria-live="polite"
      aria-busy={!ready}
    >
      <div className="aperture-preloader__iris" aria-hidden="true">
        <svg
          className="aperture-preloader__rings"
          viewBox="0 0 400 400"
          fill="none"
        >
          <circle cx="200" cy="200" r="196" className="aperture-preloader__ring aperture-preloader__ring--outer" />
          <circle cx="200" cy="200" r="158" className="aperture-preloader__ring" />
          <circle cx="200" cy="200" r="118" className="aperture-preloader__ring aperture-preloader__ring--accent" />
          <circle cx="200" cy="200" r="74" className="aperture-preloader__ring" />
          {Array.from({ length: 72 }, (_, i) => {
            const a = (i / 72) * Math.PI * 2;
            const major = i % 6 === 0;
            const r0 = major ? 176 : 184;
            const r1 = 194;
            return (
              <line
                key={i}
                x1={200 + Math.cos(a) * r0}
                y1={200 + Math.sin(a) * r0}
                x2={200 + Math.cos(a) * r1}
                y2={200 + Math.sin(a) * r1}
                className={`aperture-preloader__tick${major ? ' is-major' : ''}`}
              />
            );
          })}
          <g className="aperture-preloader__blades">
            {Array.from({ length: IRIS_BLADES }, (_, i) => {
              const a = (i / IRIS_BLADES) * 360;
              return (
                <path
                  key={i}
                  d="M200 200 L200 82 A118 118 0 0 1 275.8 109.6 Z"
                  transform={`rotate(${a} 200 200)`}
                  className="aperture-preloader__blade"
                />
              );
            })}
          </g>
        </svg>
      </div>

      <div className="aperture-preloader__caption">
        <span className="aperture-preloader__wordmark">Aetherium</span>
        <span className="aperture-preloader__status">
          {ready ? 'Opening the oculus' : 'Calibrating optical chambers'}
        </span>
      </div>
    </div>
  );
}

export default AperturePreloader;
