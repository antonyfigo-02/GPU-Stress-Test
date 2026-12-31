import type { CSSProperties } from 'react';
import { ALCOVES } from '../data/alcoves';

export interface EditorialOverlayProps {
  scrollProgress: number;
  activeAlcoveIndex: number;
}

function smoothstep(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
}

export function EditorialOverlay({
  scrollProgress,
  activeAlcoveIndex,
}: EditorialOverlayProps) {
  const clampedProgress = Math.min(1, Math.max(0, scrollProgress));
  const chamberCoord = clampedProgress * (ALCOVES.length - 1);

  const inviteOpacity =
    clampedProgress < 0.04
      ? smoothstep(1 - clampedProgress / 0.04)
      : 0;

  return (
    <div
      className="editorial-overlay"
      style={{ pointerEvents: 'none' }}
    >
      <h1 className="sr-only">
        Aetherium — Studies in Weightless Matter and Acoustic Glass
      </h1>

      {ALCOVES.map((alcove) => {
        const delta = chamberCoord - alcove.index;
        const absDelta = Math.abs(delta);
        const opacity = smoothstep(1 - absDelta / 0.62);
        const translateY = -delta * 26;
        const scale = 1 - Math.min(0.03, absDelta * 0.03);
        const isCurrent = alcove.index === activeAlcoveIndex;

        const [r, g, b] = alcove.accentRgb.map((c) =>
          Math.round(Math.min(1, Math.max(0, c)) * 255)
        );

        const anchorStyle: CSSProperties = {
          top: `${alcove.layout.proseTopVh}vh`,
          ...(alcove.layout.align === 'left'
            ? { left: `${alcove.layout.insetXPct}vw` }
            : { right: `${alcove.layout.insetXPct}vw` }),
          opacity,
          transform: `translate3d(0, ${translateY.toFixed(2)}px, 0) scale(${scale.toFixed(4)})`,
          visibility: opacity <= 0.004 ? 'hidden' : 'visible',
          pointerEvents: 'none',
        };

        return (
          <section
            key={alcove.id}
            className={`editorial-overlay__chamber editorial-overlay__chamber--${alcove.layout.align}`}
            style={anchorStyle}
            aria-current={isCurrent ? 'location' : undefined}
          >
            <h2 className="sr-only">
              {alcove.title} — {alcove.subtitle}
            </h2>

            <p className="editorial-overlay__description">
              {alcove.description}
            </p>

            <p className="editorial-overlay__material">
              <span
                className="editorial-overlay__swatch"
                style={{ backgroundColor: `rgb(${r}, ${g}, ${b})` }}
                aria-hidden="true"
              />
              <span>{alcove.materialNote}</span>
            </p>
          </section>
        );
      })}

      <p
        className="editorial-overlay__invitation"
        style={{
          opacity: inviteOpacity,
          transform: `translate3d(0, ${((1 - inviteOpacity) * 8).toFixed(2)}px, 0)`,
          visibility: inviteOpacity <= 0.005 ? 'hidden' : 'visible',
          pointerEvents: 'none',
        }}
        aria-hidden={inviteOpacity <= 0.005}
      >
        Scroll to traverse the five chambers · Sweep cursor to perturb glass and
        fluid
      </p>
    </div>
  );
}

export default EditorialOverlay;
