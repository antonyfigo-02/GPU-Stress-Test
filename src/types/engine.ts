export type RendererBackend = 'webgpu' | 'webgl';

export type LightingPresetId =
  | 'dichroic-obsidian'
  | 'sodium-monolith'
  | 'prismatic-mercury';

export type ViscosityPresetId = 'aether' | 'silica' | 'mercury';

export type AtmosphereDensity = 'off' | '50k' | '150k';

export const ATMOSPHERE_COUNTS: Record<AtmosphereDensity, number> = {
  off: 0,
  '50k': 50_000,
  '150k': 150_000,
};

export const MAX_ATMOSPHERE_MOTES = 150_000;

export const MIN_SHARDS = 100;
export const DEFAULT_SHARDS = 360;
export const MAX_SHARDS = 1600;
/** Layout per shard in transferable Float32Array: [x, y, z, qx, qy, qz, qw, scale] */
export const FLOATS_PER_SHARD = 8;

export interface EditorialAnchorLayout {
  align: 'left' | 'right';
  /** Horizontal inset in viewport width percentage (e.g. 7 means 7vw from left or right edge) */
  insetXPct: number;
  /** Top position of the display headline block in viewport height percentage (0..100) */
  headlineTopVh: number;
  /** Top position of the HTML curatorial prose block in viewport height percentage (0..100) */
  proseTopVh: number;
}

export interface AlcoveDefinition {
  id: string;
  index: number;
  title: string;
  subtitle: string;
  description: string;
  materialNote: string;
  /** World-space center of this architectural alcove */
  center: [number, number, number];
  /** Primary camera waypoint for this alcove */
  cameraPos: [number, number, number];
  /** Primary camera look-at focal target */
  lookAt: [number, number, number];
  /** Shared layout coordinates for HeadlineAtlas & EditorialOverlay */
  layout: EditorialAnchorLayout;
  /** 4-voice modal chord frequencies (Hz) for the AudioWorklet scroll resonator */
  chordHz: [number, number, number, number];
  /** Alcove local accent RGB [0..1, 0..1, 0..1] */
  accentRgb: [number, number, number];
  /** Orbital attractor radius for floating shards in this chamber */
  orbitRadius: number;
}

export interface LightingPreset {
  id: LightingPresetId;
  label: string;
  summary: string;
  backgroundHex: string;
  fogHex: string;
  fogDensity: number;
  keyLightHex: string;
  keyIntensity: number;
  rimLightHex: string;
  rimIntensity: number;
  fillLightHex: string;
  fillIntensity: number;
  causticPrimaryRgb: [number, number, number];
  causticSecondaryRgb: [number, number, number];
  bloomStrength: number;
}

export interface ViscosityPreset {
  id: ViscosityPresetId;
  label: string;
  summary: string;
  /** Velocity retention per step (0.90..0.992) */
  velocityDissipation: number;
  /** Dye trail retention per step (0.92..0.994) */
  dyeDissipation: number;
  /** Pointer splat radius in UV space */
  splatRadius: number;
  /** Velocity injection multiplier */
  forceMultiplier: number;
  /** Chromatic glass refraction amplitude over scene & headlines */
  refractionStrength: number;
  /** Rotational curl / swirl strength */
  curlStrength: number;
}

export interface ShardImpactEvent {
  x: number;
  y: number;
  z: number;
  /** 0..1 normalized kinetic energy */
  energy: number;
  isGlass: boolean;
}

export interface GravityWellState {
  active: boolean;
  /** 0..1 normalized hold charge */
  charge: number;
  /** Top-left normalized screen UV [0..1, 0..1] */
  screenUV: [number, number];
  /** Unprojected 3D world-space focal anchor */
  worldPos: [number, number, number];
}

export type PhysicsWorkerInMessage =
  | {
      type: 'INIT';
      initialCount: number;
      alcoveCenters: Array<[number, number, number]>;
    }
  | {
      type: 'RETURN_BUFFER';
      buffer: Float32Array;
    }
  | {
      type: 'SET_COUNT';
      count: number;
    }
  | {
      type: 'POINTER_IMPULSE';
      worldPos: [number, number, number];
      worldVel: [number, number, number];
      radius: number;
    }
  | {
      type: 'SCROLL_STATE';
      scrollProgress: number;
      scrollVelocity: number;
      activeAlcove: number;
    }
  | {
      type: 'SHOCKWAVE';
      origin: [number, number, number];
      strength: number;
    }
  | {
      type: 'GRAVITY_WELL';
      active: boolean;
      worldPos: [number, number, number];
      charge: number;
    }
  | {
      type: 'GRAVITY_SLING';
      worldPos: [number, number, number];
      slingVel: [number, number, number];
      charge: number;
    };

export type PhysicsWorkerOutMessage =
  | {
      type: 'READY';
      count: number;
    }
  | {
      type: 'FRAME';
      buffer: Float32Array;
      count: number;
      impacts: ShardImpactEvent[];
      /** EMA-smoothed Rapier3D WASM step duration in milliseconds */
      workerStepMs: number;
    };

export interface EngineTelemetry {
  fps: number;
  frameTimeMs: number;
  workerStepMs: number;
  activeBackend: RendererBackend;
  webgpuSupported: boolean;
  backendSwitching: boolean;
  backendNotice: string | null;
  shardCount: number;
  moteCount: number;
  activeAlcoveIndex: number;
  scrollProgress: number;
  scrollVelocity: number;
}

export interface EngineConfigState {
  backend: RendererBackend;
  lightingPreset: LightingPresetId;
  viscosityPreset: ViscosityPresetId;
  atmosphereDensity: AtmosphereDensity;
  shardCount: number;
  audioEnabled: boolean;
  cinemaMode: boolean;
}
