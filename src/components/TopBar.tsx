import { useState } from 'react';
import { ALCOVES } from '../data/alcoves';

export interface TopBarProps {
  activeAlcoveIndex: number;
  scrollProgress: number;
  audioEnabled: boolean;
  onToggleAudio: () => void;
  onSelectAlcove: (index: number) => void;
}

export function TopBar({
  activeAlcoveIndex,
  scrollProgress,
  audioEnabled,
  onToggleAudio,
  onSelectAlcove,
}: TopBarProps) {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  const clampedProgress = Math.min(1, Math.max(0, scrollProgress));
  const safeActiveIndex = Math.min(
    ALCOVES.length - 1,
    Math.max(0, activeAlcoveIndex)
  );
  const displayedAlcove =
    ALCOVES[hoveredIndex ?? safeActiveIndex] ?? ALCOVES[0];

  return (
    <header className="top-bar">
      <div className="top-bar__brand">
        <span className="top-bar__wordmark">Aetherium</span>
        <span className="top-bar__subtitle">
          Weightless Matter &amp; Acoustic Glass
        </span>
      </div>

      <nav
        className="top-bar__nav"
        data-ui-interactive="true"
        aria-label="Exhibition chambers"
        onMouseLeave={() => setHoveredIndex(null)}
      >
        <div className="top-bar__rail-wrap">
          <div className="top-bar__rail" aria-hidden="true">
            <div
              className="top-bar__rail-fill"
              style={{ transform: `scaleX(${clampedProgress.toFixed(4)})` }}
            />
          </div>

          <div className="top-bar__stops">
            {ALCOVES.map((alcove, idx) => {
              const isActive = idx === safeActiveIndex;
              const isPassed = clampedProgress * (ALCOVES.length - 1) >= idx - 0.05;
              return (
                <button
                  key={alcove.id}
                  type="button"
                  data-magnetic="true"
                  className={`top-bar__stop${isActive ? ' is-active' : ''}${
                    isPassed ? ' is-passed' : ''
                  }`}
                  onClick={() => onSelectAlcove(idx)}
                  onMouseEnter={() => setHoveredIndex(idx)}
                  onFocus={() => setHoveredIndex(idx)}
                  onBlur={() => setHoveredIndex(null)}
                  aria-label={`Jump to ${alcove.title}`}
                  aria-current={isActive ? 'step' : undefined}
                >
                  <span className="top-bar__stop-node" aria-hidden="true" />
                </button>
              );
            })}
          </div>
        </div>

        <div className="top-bar__chamber-title" aria-live="polite">
          {displayedAlcove.title}
        </div>
      </nav>

      <div className="top-bar__actions" data-ui-interactive="true">
        <button
          type="button"
          data-magnetic="true"
          className={`top-bar__audio-btn${audioEnabled ? ' is-active' : ''}`}
          onClick={onToggleAudio}
          aria-pressed={audioEnabled}
        >
          <span
            className={`top-bar__wave${audioEnabled ? ' is-playing' : ''}`}
            aria-hidden="true"
          >
            <span className="top-bar__wave-bar" />
            <span className="top-bar__wave-bar" />
            <span className="top-bar__wave-bar" />
            <span className="top-bar__wave-bar" />
          </span>
          <span className="top-bar__audio-label">
            {audioEnabled ? 'Sound active' : 'Enable sound'}
          </span>
        </button>
      </div>
    </header>
  );
}

export default TopBar;
