import { useState, type CSSProperties } from 'react';
import { LIGHTING_PRESETS, VISCOSITY_PRESETS } from '../data/alcoves';
import {
  MAX_SHARDS,
  MIN_SHARDS,
  type AtmosphereDensity,
  type EngineConfigState,
  type EngineTelemetry,
  type LightingPresetId,
  type RendererBackend,
  type ViscosityPresetId,
} from '../types/engine';
import { TelemetrySparkline } from './TelemetrySparkline';

export interface EngineControlCapsuleProps {
  config: EngineConfigState;
  telemetry: EngineTelemetry;
  onChangeBackend: (backend: RendererBackend) => void;
  onChangeLighting: (preset: LightingPresetId) => void;
  onChangeViscosity: (preset: ViscosityPresetId) => void;
  onChangeAtmosphere: (density: AtmosphereDensity) => void;
  onChangeShardCount: (count: number) => void;
  onTriggerShockwave: () => void;
  onToggleCinemaMode: () => void;
}

const ATMOSPHERE_OPTIONS: Array<{ id: AtmosphereDensity; label: string }> = [
  { id: 'off', label: 'Off' },
  { id: '50k', label: '50k' },
  { id: '150k', label: '150k' },
];

const SHARD_DENSITY_PRESETS = [
  { count: 360, label: '360' },
  { count: 900, label: '900' },
  { count: 1500, label: '1,500' },
] as const;

const LIGHTING_LIST = Object.values(LIGHTING_PRESETS);
const VISCOSITY_LIST = Object.values(VISCOSITY_PRESETS);

export function EngineControlCapsule({
  config,
  telemetry,
  onChangeBackend,
  onChangeLighting,
  onChangeViscosity,
  onChangeAtmosphere,
  onChangeShardCount,
  onTriggerShockwave,
  onToggleCinemaMode,
}: EngineControlCapsuleProps) {
  const [expanded, setExpanded] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 640 : true
  );

  const rangePct =
    ((config.shardCount - MIN_SHARDS) / (MAX_SHARDS - MIN_SHARDS)) * 100;

  const activeBackendLabel =
    telemetry.activeBackend === 'webgpu' ? 'WebGPU' : 'WebGL 2';

  const fallbackNotice =
    telemetry.backendNotice ??
    (!telemetry.webgpuSupported
      ? 'WebGPU is unavailable in this browser. Rendering on WebGL 2.'
      : null);

  return (
    <aside
      className={`engine-capsule${expanded ? ' is-expanded' : ' is-collapsed'}`}
      data-ui-interactive="true"
      data-capsule="true"
      aria-label="Spatial engine controls and telemetry"
    >
      <div className="engine-capsule__telemetry">
        <div className="engine-capsule__metrics">
          <span
            className={`engine-capsule__badge engine-capsule__badge--${telemetry.activeBackend}${
              telemetry.backendSwitching ? ' is-switching' : ''
            }`}
          >
            <span className="engine-capsule__badge-dot" aria-hidden="true" />
            <span>
              {telemetry.backendSwitching ? 'Switching' : activeBackendLabel}
            </span>
          </span>

          <span className="engine-capsule__stat">
            {Math.round(telemetry.fps)} fps
          </span>
          <span className="engine-capsule__stat">
            {telemetry.frameTimeMs.toFixed(1)} ms
          </span>
          <span className="engine-capsule__stat">
            {telemetry.shardCount.toLocaleString()} shards
          </span>
        </div>

        <button
          type="button"
          className="engine-capsule__toggle"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          aria-controls="engine-capsule-panel"
          aria-label={
            expanded ? 'Collapse instrument panel' : 'Expand instrument panel'
          }
        >
          <svg
            width="14"
            height="14"
            viewBox="0 0 14 14"
            fill="none"
            aria-hidden="true"
            className="engine-capsule__toggle-icon"
          >
            <path
              d={expanded ? 'M3 5.25L7 9.25L11 5.25' : 'M3 8.75L7 4.75L11 8.75'}
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        </button>
      </div>

      {expanded && (
        <div id="engine-capsule-panel" className="engine-capsule__body">
          <TelemetrySparkline
            frameTimeMs={telemetry.frameTimeMs}
            workerStepMs={telemetry.workerStepMs}
            fps={telemetry.fps}
          />

          {/* Renderer Mode Switch */}
          <div className="engine-capsule__group">
            <div className="engine-capsule__label-row">
              <span className="engine-capsule__label">Renderer</span>
              {telemetry.backendSwitching && (
                <span className="engine-capsule__hint">Rebinding pipeline</span>
              )}
            </div>

            <div
              className="engine-capsule__segmented engine-capsule__segmented--2"
              role="group"
              aria-label="Renderer backend"
            >
              <button
                type="button"
                className={`engine-capsule__segment-btn${
                  config.backend === 'webgpu' && telemetry.webgpuSupported
                    ? ' is-active'
                    : ''
                }`}
                disabled={
                  !telemetry.webgpuSupported || telemetry.backendSwitching
                }
                onClick={() => onChangeBackend('webgpu')}
                aria-pressed={
                  config.backend === 'webgpu' && telemetry.webgpuSupported
                }
              >
                WebGPU
              </button>

              <button
                type="button"
                className={`engine-capsule__segment-btn${
                  config.backend === 'webgl' || !telemetry.webgpuSupported
                    ? ' is-active'
                    : ''
                }`}
                disabled={telemetry.backendSwitching}
                onClick={() => onChangeBackend('webgl')}
                aria-pressed={
                  config.backend === 'webgl' || !telemetry.webgpuSupported
                }
              >
                WebGL 2
              </button>
            </div>

            {fallbackNotice && (
              <p className="engine-capsule__notice" role="status">
                {fallbackNotice}
              </p>
            )}
          </div>

          {/* Lighting Atmosphere Switch */}
          <div className="engine-capsule__group">
            <div className="engine-capsule__label-row">
              <span className="engine-capsule__label">Lighting atmosphere</span>
            </div>

            <div
              className="engine-capsule__segmented engine-capsule__segmented--3"
              role="group"
              aria-label="Lighting atmosphere"
            >
              {LIGHTING_LIST.map((preset) => {
                const isActive = config.lightingPreset === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`engine-capsule__segment-btn${
                      isActive ? ' is-active' : ''
                    }`}
                    onClick={() => onChangeLighting(preset.id)}
                    aria-pressed={isActive}
                    title={preset.summary}
                  >
                    <span
                      className="engine-capsule__swatch"
                      style={{ backgroundColor: preset.rimLightHex }}
                      aria-hidden="true"
                    />
                    <span>{preset.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Fluid Viscosity Switch */}
          <div className="engine-capsule__group">
            <div className="engine-capsule__label-row">
              <span className="engine-capsule__label">Fluid viscosity</span>
            </div>

            <div
              className="engine-capsule__segmented engine-capsule__segmented--3"
              role="group"
              aria-label="Fluid viscosity"
            >
              {VISCOSITY_LIST.map((preset) => {
                const isActive = config.viscosityPreset === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`engine-capsule__segment-btn${
                      isActive ? ' is-active' : ''
                    }`}
                    onClick={() => onChangeViscosity(preset.id)}
                    aria-pressed={isActive}
                    title={preset.summary}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Atmosphere Density Dial */}
          <div className="engine-capsule__group">
            <div className="engine-capsule__label-row">
              <span className="engine-capsule__label">Atmosphere density</span>
              <span className="engine-capsule__hint engine-capsule__hint--quiet">
                {telemetry.moteCount > 0
                  ? `${telemetry.moteCount.toLocaleString()} motes`
                  : 'Compute paused'}
              </span>
            </div>

            <div
              className="engine-capsule__segmented engine-capsule__segmented--3"
              role="group"
              aria-label="Atmosphere density"
            >
              {ATMOSPHERE_OPTIONS.map((opt) => {
                const isActive = config.atmosphereDensity === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    className={`engine-capsule__segment-btn${
                      isActive ? ' is-active' : ''
                    }`}
                    onClick={() => onChangeAtmosphere(opt.id)}
                    aria-pressed={isActive}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Physics Shard Pusher */}
          <div className="engine-capsule__group">
            <div className="engine-capsule__label-row">
              <label
                htmlFor="shard-count-range"
                className="engine-capsule__label"
              >
                Suspended shards
              </label>

              <div className="engine-capsule__presets">
                {SHARD_DENSITY_PRESETS.map((preset) => {
                  const isSelected = config.shardCount === preset.count;
                  return (
                    <button
                      key={preset.count}
                      type="button"
                      className={`engine-capsule__preset-btn${
                        isSelected ? ' is-active' : ''
                      }`}
                      onClick={() => onChangeShardCount(preset.count)}
                      aria-pressed={isSelected}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="engine-capsule__slider-row">
              <input
                id="shard-count-range"
                type="range"
                className="engine-capsule__slider"
                min={MIN_SHARDS}
                max={MAX_SHARDS}
                step={10}
                value={config.shardCount}
                onChange={(e) => onChangeShardCount(Number(e.target.value))}
                style={
                  {
                    '--range-pct': `${Math.min(100, Math.max(0, rangePct)).toFixed(1)}%`,
                  } as CSSProperties
                }
              />
              <span className="engine-capsule__slider-value">
                {config.shardCount.toLocaleString()}
              </span>
            </div>
          </div>

          <div className="engine-capsule__actions-row">
            <button
              type="button"
              className="engine-capsule__pulse-btn"
              onClick={onTriggerShockwave}
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 16 16"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="8" cy="8" r="2.1" fill="currentColor" />
                <circle
                  cx="8"
                  cy="8"
                  r="5.1"
                  stroke="currentColor"
                  strokeWidth="1.2"
                  strokeOpacity="0.72"
                />
                <circle
                  cx="8"
                  cy="8"
                  r="7.3"
                  stroke="currentColor"
                  strokeWidth="1"
                  strokeOpacity="0.36"
                />
              </svg>
              <span>Kinetic pulse</span>
            </button>

            <button
              type="button"
              className={`engine-capsule__cinema-btn${
                config.cinemaMode ? ' is-active' : ''
              }`}
              onClick={onToggleCinemaMode}
              aria-pressed={config.cinemaMode}
            >
              <span className="engine-capsule__cinema-dot" aria-hidden="true" />
              <span>{config.cinemaMode ? 'Stop tour' : 'Cinema tour'}</span>
            </button>
          </div>
        </div>
      )}
    </aside>
  );
}

export default EngineControlCapsule;
