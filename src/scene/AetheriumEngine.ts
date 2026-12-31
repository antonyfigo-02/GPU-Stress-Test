import * as THREE from 'three/webgpu';
import {
  ALCOVES,
  LIGHTING_PRESETS,
  VISCOSITY_PRESETS,
} from '../data/alcoves';
import {
  DEFAULT_SHARDS,
  type AtmosphereDensity,
  type EngineTelemetry,
  type LightingPresetId,
  type RendererBackend,
  type ViscosityPresetId,
} from '../types/engine';
import { generateStudioEnvironment } from './StudioEnvironment';
import { CameraRig } from './CameraRig';
import { ShardSwarm } from './ShardSwarm';
import { ArchitecturalVaults } from './alcoves/ArchitecturalVaults';
import { FluidSimulation } from './fluid/FluidSimulation';
import { HeadlineAtlas } from './fluid/HeadlineAtlas';
import { PostPipeline } from './post/PostPipeline';
import { CausticMoteField } from './particles/CausticMoteField';
import { GravityWellVisual } from './GravityWellVisual';

export interface AetheriumEngineOptions {
  container: HTMLElement;
  initialBackend?: RendererBackend;
  initialLighting?: LightingPresetId;
  initialViscosity?: ViscosityPresetId;
  initialAtmosphere?: AtmosphereDensity;
  onTelemetry?: (telemetry: EngineTelemetry) => void;
}

/**
 * Core 3D + TSL Orchestrator for AETHERIUM.
 *
 * Implements Safeguard #1 (Fresh `<canvas>` element on `WebGPU <-> WebGL 2`
 * backend hot-swap with resilient fallback when no WebGPU adapter is available)
 * while preserving the 3D scene graph, camera spline state, Rapier shard swarm,
 * and pre-rasterized editorial headline caches.
 */
export class AetheriumEngine {
  private readonly container: HTMLElement;
  private readonly onTelemetry?: (telemetry: EngineTelemetry) => void;

  private readonly scene: THREE.Scene;
  private readonly sceneBgColor: THREE.Color;
  private readonly sceneFog: THREE.FogExp2;
  private readonly cameraRig: CameraRig;
  private readonly shardSwarm: ShardSwarm;
  private readonly vaults: ArchitecturalVaults;
  private readonly fluidSim: FluidSimulation;
  private readonly headlineAtlas: HeadlineAtlas;
  private readonly moteField: CausticMoteField;
  private readonly gravityWellVisual: GravityWellVisual;

  private canvas: HTMLCanvasElement | null = null;
  private renderer: THREE.WebGPURenderer | null = null;
  private studioEnvTarget: THREE.RenderTarget | null = null;
  private postPipeline: PostPipeline | null = null;

  private width: number;
  private height: number;

  private activeBackend: RendererBackend;
  private requestedBackend: RendererBackend;
  private webgpuSupported: boolean;
  private isSwitching = false;
  private backendNotice: string | null = null;
  private switchChain: Promise<RendererBackend> | null = null;
  private disposed = false;

  private lightingPresetId: LightingPresetId;
  private viscosityPresetId: ViscosityPresetId;

  private shardCount = DEFAULT_SHARDS;
  private workerStepMs = 0;
  private scrollProgress = 0;
  private scrollVelocity = 0;
  private activeAlcoveIndex = 0;

  private pointerNdcX = 0;
  private pointerNdcY = 0;
  private lastPointerWorldPos: [number, number, number] | null = null;
  private lastPointerWorldVel: [number, number, number] = [0, 0, 0];
  private lastPointerTimeMs = 0;

  // Tactile Gravity Well & Sling Shockwave state
  private wellActive = false;
  private wellCharge = 0;
  private wellVisualStrength = 0;
  private wellWorldPos: [number, number, number] = [0, 0.5, 0];
  private wellScreenUV: [number, number] = [0.5, 0.5];
  private slingFlash = 0;
  private shockOriginUV: [number, number] = [0.5, 0.5];
  private shockProgress = 0;
  private slingImpulsePeak: [number, number, number] = [0, 0, 0];
  private slingImpulseVec: [number, number, number] = [0, 0, 0];
  private slingImpulseTimer = 0;

  private startTimeMs = -1;
  private lastFrameMs = -1;
  private smoothedFrameTimeMs = 16.67;
  private fps = 60;
  private lastTelemetryEmitMs = 0;

  constructor(options: AetheriumEngineOptions) {
    this.container = options.container;
    this.onTelemetry = options.onTelemetry;

    const rect = this.container.getBoundingClientRect();
    this.width = Math.max(
      1,
      Math.round(rect.width || window.innerWidth || 1280)
    );
    this.height = Math.max(
      1,
      Math.round(rect.height || window.innerHeight || 720)
    );

    const hasWebGPU =
      typeof navigator !== 'undefined' && 'gpu' in navigator;
    this.webgpuSupported = hasWebGPU;

    this.requestedBackend = options.initialBackend ?? 'webgpu';
    this.activeBackend =
      this.requestedBackend === 'webgpu' && hasWebGPU ? 'webgpu' : 'webgl';

    if (this.requestedBackend === 'webgpu' && !hasWebGPU) {
      this.backendNotice =
        'WebGPU adapter unavailable on this device — running WebGL 2 backend';
    }

    this.lightingPresetId = options.initialLighting ?? 'dichroic-obsidian';
    this.viscosityPresetId = options.initialViscosity ?? 'silica';

    const initialLighting = LIGHTING_PRESETS[this.lightingPresetId];
    const initialViscosity = VISCOSITY_PRESETS[this.viscosityPresetId];
    const initialAtmosphere = options.initialAtmosphere ?? '150k';

    // Persistent scene graph preserved across WebGPU <-> WebGL 2 hot-swaps
    this.scene = new THREE.Scene();
    this.sceneBgColor = new THREE.Color(initialLighting.backgroundHex);
    this.sceneFog = new THREE.FogExp2(
      initialLighting.fogHex,
      initialLighting.fogDensity
    );
    this.scene.background = this.sceneBgColor;
    this.scene.fog = this.sceneFog;

    this.cameraRig = new CameraRig(this.width / Math.max(1, this.height));
    this.cameraRig.resize(this.width, this.height);

    this.vaults = new ArchitecturalVaults(this.scene);
    if (!this.vaults.group.parent) {
      this.scene.add(this.vaults.group);
    }
    this.vaults.applyLightingPreset(initialLighting);

    this.shardSwarm = new ShardSwarm();
    this.scene.add(this.shardSwarm.group);
    this.shardSwarm.applyLightingPreset(initialLighting);

    this.moteField = new CausticMoteField(initialAtmosphere);
    this.scene.add(this.moteField.group);
    this.moteField.applyLightingPreset(initialLighting);

    this.gravityWellVisual = new GravityWellVisual();
    this.scene.add(this.gravityWellVisual.group);
    this.gravityWellVisual.applyLightingPreset(initialLighting);

    this.fluidSim = new FluidSimulation(initialViscosity);
    this.fluidSim.setAspect(this.width, this.height);

    this.headlineAtlas = new HeadlineAtlas(this.width, this.height);
  }

  async init(): Promise<void> {
    if (this.disposed) return;

    // Start font readiness + initial GPU backend mount concurrently
    const fontsPromise = this.headlineAtlas.initFonts();
    await this.setBackend(this.requestedBackend);
    await fontsPromise;

    if (!this.disposed && this.postPipeline) {
      this.postPipeline.setHeadlineTexture(this.headlineAtlas.getTexture());
    }
    this.emitTelemetry(true);
  }

  /**
   * Safeguard #1 — Disposes active GPU resources, removes the locked `<canvas>`,
   * mounts a brand-new `<canvas>`, initializes the requested backend with
   * automatic WebGL 2 fallback if WebGPU initialization fails, and rebuilds
   * renderer-bound targets while preserving the 3D scene & camera state.
   */
  async setBackend(target: RendererBackend): Promise<RendererBackend> {
    if (this.disposed) return this.activeBackend;
    this.requestedBackend = target;

    const runSwitch = async (): Promise<RendererBackend> => {
      if (this.disposed) return this.activeBackend;

      this.isSwitching = true;
      this.emitTelemetry(true);

      // 1. Dispose old renderer-bound pipelines & targets cleanly
      this.teardownRendererResources();

      const hasWebGPU =
        typeof navigator !== 'undefined' && 'gpu' in navigator;
      if (!hasWebGPU) {
        this.webgpuSupported = false;
      }

      let shouldTryWebGPU = target === 'webgpu' && this.webgpuSupported;

      // Pre-probe WebGPU adapter so headless/unsupported devices fall back
      // cleanly without spurious console warnings or half-bound canvases
      if (shouldTryWebGPU) {
        try {
          const gpu = (
            navigator as Navigator & {
              gpu?: {
                requestAdapter: (options?: {
                  powerPreference?: string;
                }) => Promise<unknown>;
              };
            }
          ).gpu;
          const adapter = gpu
            ? await gpu.requestAdapter({
                powerPreference: 'high-performance',
              })
            : null;
          if (!adapter) {
            this.webgpuSupported = false;
            shouldTryWebGPU = false;
          }
        } catch {
          this.webgpuSupported = false;
          shouldTryWebGPU = false;
        }
      }

      if (target === 'webgpu' && !shouldTryWebGPU) {
        this.backendNotice =
          'WebGPU adapter unavailable on this device — running WebGL 2 backend';
      } else if (target === 'webgl') {
        this.backendNotice = null;
      }

      let mountedRenderer: THREE.WebGPURenderer | null = null;
      let mountedCanvas: HTMLCanvasElement | null = null;
      let resolvedBackend: RendererBackend = 'webgl';

      // 2. Attempt WebGPU on a fresh <canvas>
      if (shouldTryWebGPU) {
        const candidateCanvas = this.createFreshCanvas();
        let candidateRenderer: THREE.WebGPURenderer | null = null;
        try {
          candidateRenderer = new THREE.WebGPURenderer({
            canvas: candidateCanvas,
            antialias: true,
            forceWebGL: false,
            powerPreference: 'high-performance',
          });
          await candidateRenderer.init();

          const fellBackToWebGL =
            (
              candidateRenderer.backend as
                | { isWebGLBackend?: boolean }
                | undefined
            )?.isWebGLBackend === true;

          if (fellBackToWebGL) {
            this.webgpuSupported = false;
            this.backendNotice =
              'WebGPU adapter unavailable on this device — running WebGL 2 backend';
            resolvedBackend = 'webgl';
          } else {
            this.backendNotice = null;
            resolvedBackend = 'webgpu';
          }

          mountedRenderer = candidateRenderer;
          mountedCanvas = candidateCanvas;
        } catch {
          try {
            candidateRenderer?.dispose();
          } catch {
            // ignore disposal error on failed renderer init
          }
          this.removeCanvasElement(candidateCanvas);
          this.webgpuSupported = false;
          this.backendNotice =
            'WebGPU adapter unavailable on this device — running WebGL 2 backend';
        }
      }

      // 3. Resilient Fallback (or explicit WebGL 2 target) on a brand-new <canvas>
      if (!mountedRenderer || !mountedCanvas) {
        const fallbackCanvas = this.createFreshCanvas();
        const fallbackRenderer = new THREE.WebGPURenderer({
          canvas: fallbackCanvas,
          antialias: true,
          forceWebGL: true,
          powerPreference: 'high-performance',
        });
        await fallbackRenderer.init();

        mountedRenderer = fallbackRenderer;
        mountedCanvas = fallbackCanvas;
        resolvedBackend = 'webgl';
      }

      if (this.disposed) {
        try {
          mountedRenderer.dispose();
        } catch {
          // ignore
        }
        this.removeCanvasElement(mountedCanvas);
        return this.activeBackend;
      }

      // 4. Configure renderer tone mapping, DPR, and dimensions
      this.canvas = mountedCanvas;
      this.renderer = mountedRenderer;
      this.activeBackend = resolvedBackend;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(this.width, this.height, false);
      this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.1;

      // 5. Rebuild procedural studio PMREM environment, fluid targets, headline texture & TSL post pipeline
      const currentLighting = LIGHTING_PRESETS[this.lightingPresetId];
      const currentViscosity = VISCOSITY_PRESETS[this.viscosityPresetId];

      this.studioEnvTarget = generateStudioEnvironment(
        this.renderer,
        currentLighting
      );
      this.scene.environment = this.studioEnvTarget.texture;

      this.fluidSim.initTargets();
      this.fluidSim.setAspect(this.width, this.height);
      this.fluidSim.setViscosityPreset(currentViscosity);

      // Safeguard #1 — Re-bind GPU compute / particle buffers to the freshly mounted renderer
      this.moteField.initForRenderer(
        this.renderer,
        this.fluidSim.getCurrentTexture()
      );

      const freshHeadlineTex = this.headlineAtlas.recreateTextureForBackend();

      this.postPipeline = new PostPipeline({
        renderer: this.renderer,
        scene: this.scene,
        camera: this.cameraRig.camera,
        fluidTexture: this.fluidSim.getCurrentTexture(),
        headlineTexture: freshHeadlineTex,
        lightingPreset: currentLighting,
        viscosityPreset: currentViscosity,
      });
      this.postPipeline.setSize(this.width, this.height);

      this.isSwitching = false;
      this.emitTelemetry(true);

      return this.activeBackend;
    };

    const nextSwitch = (this.switchChain ?? Promise.resolve(this.activeBackend))
      .catch(() => this.activeBackend)
      .then(() => runSwitch());

    this.switchChain = nextSwitch;
    return nextSwitch;
  }

  setLightingPreset(id: LightingPresetId): void {
    const preset = LIGHTING_PRESETS[id];
    if (!preset) return;

    this.lightingPresetId = id;
    this.sceneBgColor.set(preset.backgroundHex);
    this.sceneFog.color.set(preset.fogHex);
    this.sceneFog.density = preset.fogDensity;

    this.vaults.applyLightingPreset(preset);
    this.shardSwarm.applyLightingPreset(preset);
    this.moteField.applyLightingPreset(preset);
    this.gravityWellVisual.applyLightingPreset(preset);
    this.postPipeline?.setLightingPreset(preset);

    if (this.renderer && !this.isSwitching && !this.disposed) {
      const prevEnv = this.studioEnvTarget;
      this.studioEnvTarget = generateStudioEnvironment(this.renderer, preset);
      this.scene.environment = this.studioEnvTarget.texture;
      prevEnv?.dispose();
    }
  }

  setViscosityPreset(id: ViscosityPresetId): void {
    const preset = VISCOSITY_PRESETS[id];
    if (!preset) return;

    this.viscosityPresetId = id;
    this.fluidSim.setViscosityPreset(preset);
    this.postPipeline?.setViscosityPreset(preset);
  }

  setAtmosphereDensity(density: AtmosphereDensity): void {
    if (this.disposed) return;
    this.moteField.setDensity(density);
    this.emitTelemetry(true);
  }

  setWorkerStepMs(ms: number): void {
    if (!Number.isFinite(ms)) return;
    this.workerStepMs = Number(Math.max(0, ms).toFixed(2));
  }

  setGravityWell(
    active: boolean,
    clientX: number,
    clientY: number,
    charge: number
  ): {
    worldPos: [number, number, number];
    screenUV: [number, number];
    pan: number;
  } | null {
    if (this.disposed) return null;

    if (!active) {
      this.wellActive = false;
      this.wellCharge = 0;
      this.fluidSim.setGravityWell(false, this.wellScreenUV, 0);
      return {
        worldPos: [
          this.wellWorldPos[0],
          this.wellWorldPos[1],
          this.wellWorldPos[2],
        ],
        screenUV: [this.wellScreenUV[0], this.wellScreenUV[1]],
        pan: THREE.MathUtils.clamp(this.pointerNdcX, -0.95, 0.95),
      };
    }

    const projected = this.projectClientCoordinates(clientX, clientY);
    if (!projected) return null;

    const clampedCharge = THREE.MathUtils.clamp(charge, 0, 1);
    this.pointerNdcX = projected.ndcX;
    this.pointerNdcY = projected.ndcY;
    this.wellActive = true;
    this.wellCharge = clampedCharge;
    this.wellWorldPos = projected.worldPos;
    this.wellScreenUV = projected.screenUVTopLeft;

    this.fluidSim.setGravityWell(
      true,
      projected.screenUVTopLeft,
      clampedCharge
    );

    return {
      worldPos: projected.worldPos,
      screenUV: projected.screenUVTopLeft,
      pan: THREE.MathUtils.clamp(projected.ndcX, -0.95, 0.95),
    };
  }

  triggerGravitySling(
    clientX: number,
    clientY: number,
    releaseWorldVel: [number, number, number],
    releaseScreenDelta: [number, number],
    charge: number
  ): void {
    if (this.disposed) return;

    const clampedCharge = THREE.MathUtils.clamp(charge, 0, 1);
    const projected = this.projectClientCoordinates(clientX, clientY);
    const screenUVTopLeft: [number, number] = projected
      ? projected.screenUVTopLeft
      : [this.wellScreenUV[0], this.wellScreenUV[1]];

    if (projected) {
      this.wellWorldPos = projected.worldPos;
      this.wellScreenUV = projected.screenUVTopLeft;
    }

    this.wellActive = false;
    this.wellCharge = 0;

    this.fluidSim.setGravityWell(false, screenUVTopLeft, 0);
    this.fluidSim.triggerSlingJet(
      screenUVTopLeft,
      releaseScreenDelta,
      clampedCharge
    );

    this.slingFlash = 1.0;
    this.shockOriginUV = [screenUVTopLeft[0], screenUVTopLeft[1]];
    this.shockProgress = 0.01;

    // 0.25s decaying 3D velocity impulse fed to CausticMoteField.step()
    const rawVx = releaseWorldVel[0];
    const rawVy = releaseWorldVel[1];
    const rawVz = releaseWorldVel[2];
    const rawSpeed = Math.hypot(rawVx, rawVy, rawVz);
    const chargeGain = 0.8 + clampedCharge * 0.9;

    if (rawSpeed > 0.25) {
      const maxSlingSpeed = 52;
      const scale =
        rawSpeed * chargeGain > maxSlingSpeed
          ? maxSlingSpeed / rawSpeed
          : chargeGain;
      this.slingImpulsePeak = [rawVx * scale, rawVy * scale, rawVz * scale];
    } else {
      // Stationary charged release: propel gathered motes forward from camera toward well anchor
      const camPos = this.cameraRig.camera.position;
      const dx = this.wellWorldPos[0] - camPos.x;
      const dy = this.wellWorldPos[1] - camPos.y;
      const dz = this.wellWorldPos[2] - camPos.z;
      const len = Math.max(0.001, Math.hypot(dx, dy, dz));
      const radialSpeed = (6 + clampedCharge * 14) * chargeGain;
      this.slingImpulsePeak = [
        (dx / len) * radialSpeed,
        (dy / len) * radialSpeed,
        (dz / len) * radialSpeed,
      ];
    }

    this.slingImpulseVec = [
      this.slingImpulsePeak[0],
      this.slingImpulsePeak[1],
      this.slingImpulsePeak[2],
    ];
    this.slingImpulseTimer = 0.25;
  }

  updateShards(buffer: Float32Array, count: number): void {
    if (this.disposed) return;
    this.shardCount = count;
    this.shardSwarm.updateFromBuffer(buffer, count);
  }

  onPointerMove(
    clientX: number,
    clientY: number
  ): {
    worldPos: [number, number, number];
    worldVel: [number, number, number];
    ndcX: number;
    ndcY: number;
  } | null {
    if (this.disposed) return null;

    const projected = this.projectClientCoordinates(clientX, clientY);
    if (!projected) return null;

    const { normX, normY, ndcX, ndcY, worldPos } = projected;

    this.pointerNdcX = ndcX;
    this.pointerNdcY = ndcY;

    this.fluidSim.onPointerMove(normX, normY);

    const now = performance.now();
    let worldVel: [number, number, number] = [0, 0, 0];

    if (this.lastPointerWorldPos && this.lastPointerTimeMs > 0) {
      const dtSec = THREE.MathUtils.clamp(
        (now - this.lastPointerTimeMs) / 1000,
        0.004,
        0.1
      );
      const vx = (worldPos[0] - this.lastPointerWorldPos[0]) / dtSec;
      const vy = (worldPos[1] - this.lastPointerWorldPos[1]) / dtSec;
      const vz = (worldPos[2] - this.lastPointerWorldPos[2]) / dtSec;

      const speed = Math.hypot(vx, vy, vz);
      const maxSpeed = 42;
      const scale = speed > maxSpeed ? maxSpeed / speed : 1;
      worldVel = [vx * scale, vy * scale, vz * scale];
    }

    this.lastPointerWorldPos = worldPos;
    this.lastPointerWorldVel = [worldVel[0], worldVel[1], worldVel[2]];
    this.lastPointerTimeMs = now;

    return {
      worldPos,
      worldVel,
      ndcX,
      ndcY,
    };
  }

  resize(width: number, height: number): void {
    if (this.disposed) return;

    const nextW = Math.max(1, Math.round(width));
    const nextH = Math.max(1, Math.round(height));
    this.width = nextW;
    this.height = nextH;

    this.cameraRig.resize(nextW, nextH);
    this.fluidSim.setAspect(nextW, nextH);

    const resizedHeadlineTex = this.headlineAtlas.resize(nextW, nextH);

    if (this.renderer && !this.isSwitching) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(nextW, nextH, false);
    }

    if (this.postPipeline) {
      this.postPipeline.setSize(nextW, nextH);
      this.postPipeline.setHeadlineTexture(resizedHeadlineTex);
    }
  }

  stepFrame(
    nowMs: number,
    scrollProgress: number,
    scrollVelocity: number,
    audioLevel: number
  ): void {
    if (
      this.disposed ||
      this.isSwitching ||
      !this.renderer ||
      !this.postPipeline
    ) {
      return;
    }

    if (this.startTimeMs < 0) {
      this.startTimeMs = nowMs;
      this.lastFrameMs = nowMs - 16.67;
    }

    const rawDtMs = Math.max(0.5, nowMs - this.lastFrameMs);
    this.lastFrameMs = nowMs;

    const clampedDtSec = Math.min(0.05, rawDtMs / 1000);
    const elapsedSec = (nowMs - this.startTimeMs) / 1000;

    // Exponential moving average for stable HUD telemetry
    if (rawDtMs < 250) {
      this.smoothedFrameTimeMs =
        this.smoothedFrameTimeMs * 0.9 + rawDtMs * 0.1;
      this.fps = Math.round(1000 / Math.max(1, this.smoothedFrameTimeMs));
    }

    const clampedProgress = THREE.MathUtils.clamp(scrollProgress, 0, 1);
    const chamberSpan = Math.max(1, ALCOVES.length - 1);
    const scaledAlcove = clampedProgress * chamberSpan;
    const nextAlcoveIndex = Math.min(
      ALCOVES.length - 1,
      Math.max(0, Math.round(scaledAlcove))
    );
    const alcoveChanged = nextAlcoveIndex !== this.activeAlcoveIndex;

    this.scrollProgress = clampedProgress;
    this.scrollVelocity = scrollVelocity;
    this.activeAlcoveIndex = nextAlcoveIndex;

    // Smooth inter-alcove transition envelope (0 at chamber centers, 1 midway between chambers)
    const chamberFrac = scaledAlcove - Math.floor(scaledAlcove);
    const transitionEnvelope = Math.pow(
      Math.sin(Math.PI * THREE.MathUtils.clamp(chamberFrac, 0, 1)),
      1.35
    );

    // 1. Decay pointer velocity & Gravity Well / Sling envelopes
    const ptrVelDecay = Math.exp(-12.0 * clampedDtSec);
    this.lastPointerWorldVel[0] *= ptrVelDecay;
    this.lastPointerWorldVel[1] *= ptrVelDecay;
    this.lastPointerWorldVel[2] *= ptrVelDecay;
    if (
      Math.abs(this.lastPointerWorldVel[0]) +
        Math.abs(this.lastPointerWorldVel[1]) +
        Math.abs(this.lastPointerWorldVel[2]) <
      0.005
    ) {
      this.lastPointerWorldVel[0] = 0;
      this.lastPointerWorldVel[1] = 0;
      this.lastPointerWorldVel[2] = 0;
    }

    const targetWellStrength = this.wellActive
      ? THREE.MathUtils.clamp(0.18 + this.wellCharge * 0.82, 0, 1)
      : 0;
    const wellRate = this.wellActive ? 14.0 : 9.5;
    this.wellVisualStrength = THREE.MathUtils.lerp(
      this.wellVisualStrength,
      targetWellStrength,
      1 - Math.exp(-wellRate * clampedDtSec)
    );
    if (!this.wellActive && this.wellVisualStrength < 0.0008) {
      this.wellVisualStrength = 0;
    }

    if (this.slingFlash > 0) {
      this.slingFlash = Math.max(0, this.slingFlash - clampedDtSec * 3.2);
      if (this.slingFlash < 0.001) {
        this.slingFlash = 0;
      }
    }

    if (this.shockProgress > 0) {
      this.shockProgress += clampedDtSec / 0.55;
      if (this.shockProgress >= 1.0) {
        this.shockProgress = 0;
      }
    }

    if (this.slingImpulseTimer > 0) {
      this.slingImpulseTimer = Math.max(
        0,
        this.slingImpulseTimer - clampedDtSec
      );
      const env = this.slingImpulseTimer / 0.25;
      const ease = env * env;
      this.slingImpulseVec[0] = this.slingImpulsePeak[0] * ease;
      this.slingImpulseVec[1] = this.slingImpulsePeak[1] * ease;
      this.slingImpulseVec[2] = this.slingImpulsePeak[2] * ease;
    } else {
      this.slingImpulseVec[0] = 0;
      this.slingImpulseVec[1] = 0;
      this.slingImpulseVec[2] = 0;
    }

    // 2. Update spline camera rig, architectural vaults, shard iridescence & Gravity Well visual
    this.cameraRig.update(
      clampedProgress,
      scrollVelocity,
      this.pointerNdcX,
      this.pointerNdcY,
      clampedDtSec
    );
    this.vaults.update(elapsedSec, clampedProgress, scrollVelocity, audioLevel);
    this.shardSwarm.updateTime(elapsedSec, audioLevel);
    this.gravityWellVisual.update(
      clampedDtSec,
      elapsedSec,
      this.wellActive,
      this.wellWorldPos,
      this.wellCharge,
      this.slingFlash
    );

    // 3. Composite offscreen headline atlas (only uploads when scrollProgress actually moved)
    this.headlineAtlas.updateScroll(clampedProgress);

    // 4. Step GPU TSL ping-pong fluid solver
    this.fluidSim.step(this.renderer, clampedDtSec, scrollVelocity);

    // 5. Step 150k GPU TSL Caustic Dust Mote Field coupled to fluid, cursor, well & sling
    const currentFluidTexture = this.fluidSim.getCurrentTexture();
    const pointerWorldPos =
      this.lastPointerWorldPos ?? this.getActiveAlcoveCenter();

    this.moteField.step({
      renderer: this.renderer,
      dt: clampedDtSec,
      elapsed: elapsedSec,
      cameraPos: this.cameraRig.camera.position,
      pointerWorldPos,
      pointerWorldVel: this.lastPointerWorldVel,
      wellActive: this.wellActive,
      wellWorldPos: this.wellWorldPos,
      wellCharge: this.wellCharge,
      slingImpulseVec: this.slingImpulseVec,
      fluidTexture: currentFluidTexture,
      audioLevel,
    });

    // 6. Update post-processing uniforms & execute TSL RenderPipeline
    this.postPipeline.updateUniforms({
      elapsed: elapsedSec,
      scrollVelocity,
      transitionEnvelope,
      audioLevel,
      fluidTexture: currentFluidTexture,
      headlineTexture: this.headlineAtlas.getTexture(),
      wellUV: this.wellScreenUV,
      wellStrength: this.wellVisualStrength,
      shockOriginUV: this.shockOriginUV,
      shockProgress: this.shockProgress,
    });
    this.postPipeline.render();

    if (alcoveChanged || nowMs - this.lastTelemetryEmitMs >= 140) {
      this.lastTelemetryEmitMs = nowMs;
      this.emitTelemetry(false);
    }
  }

  getActiveAlcoveCenter(): [number, number, number] {
    const alcove = ALCOVES[this.activeAlcoveIndex] ?? ALCOVES[0];
    return [alcove.center[0], alcove.center[1], alcove.center[2]];
  }

  getTelemetry(): EngineTelemetry {
    return {
      fps: this.fps,
      frameTimeMs: Number(this.smoothedFrameTimeMs.toFixed(2)),
      workerStepMs: this.workerStepMs,
      activeBackend: this.activeBackend,
      webgpuSupported: this.webgpuSupported,
      backendSwitching: this.isSwitching,
      backendNotice: this.backendNotice,
      shardCount: this.shardCount,
      moteCount: this.moteField.getActiveCount(),
      activeAlcoveIndex: this.activeAlcoveIndex,
      scrollProgress: this.scrollProgress,
      scrollVelocity: this.scrollVelocity,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    this.teardownRendererResources();
    this.moteField.dispose();
    this.gravityWellVisual.dispose();
    this.headlineAtlas.dispose();
    this.shardSwarm.dispose();
    this.vaults.dispose();
  }

  private teardownRendererResources(): void {
    if (this.postPipeline) {
      this.postPipeline.dispose();
      this.postPipeline = null;
    }

    this.moteField.disposeForRenderer();
    this.fluidSim.disposeTargets();

    if (this.studioEnvTarget) {
      this.studioEnvTarget.dispose();
      this.studioEnvTarget = null;
    }
    this.scene.environment = null;

    if (this.renderer) {
      try {
        this.renderer.dispose();
      } catch {
        // ignore backend teardown errors
      }
      this.renderer = null;
    }

    if (this.canvas) {
      this.removeCanvasElement(this.canvas);
      this.canvas = null;
    }
  }

  private createFreshCanvas(): HTMLCanvasElement {
    const canvas = document.createElement('canvas');
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    this.container.appendChild(canvas);
    return canvas;
  }

  private removeCanvasElement(canvas: HTMLCanvasElement): void {
    if (canvas.parentNode) {
      canvas.parentNode.removeChild(canvas);
    }
  }

  private emitTelemetry(force: boolean): void {
    if (!this.onTelemetry) return;
    if (force) {
      this.lastTelemetryEmitMs = performance.now();
    }
    this.onTelemetry(this.getTelemetry());
  }

  private projectClientCoordinates(
    clientX: number,
    clientY: number
  ): {
    screenUVTopLeft: [number, number];
    normX: number;
    normY: number;
    ndcX: number;
    ndcY: number;
    worldPos: [number, number, number];
  } | null {
    const rect = this.container.getBoundingClientRect();
    const w = rect.width > 0 ? rect.width : this.width;
    const h = rect.height > 0 ? rect.height : this.height;
    if (w <= 0 || h <= 0) return null;

    const localX = clientX - rect.left;
    const localY = clientY - rect.top;

    const screenU = THREE.MathUtils.clamp(localX / w, 0, 1);
    const screenV = THREE.MathUtils.clamp(localY / h, 0, 1);
    const screenUVTopLeft: [number, number] = [screenU, screenV];

    const normX = screenU;
    const normY = THREE.MathUtils.clamp(1.0 - localY / h, 0, 1);

    const ndcX = normX * 2 - 1;
    const ndcY = normY * 2 - 1;

    // Unproject pointer ray to the active alcove's orbital plane distance
    const center = this.getActiveAlcoveCenter();
    const camPos = this.cameraRig.camera.position;
    const distToAlcove = THREE.MathUtils.clamp(
      Math.hypot(
        center[0] - camPos.x,
        center[1] - camPos.y,
        center[2] - camPos.z
      ),
      10,
      26
    );

    const worldPos = this.cameraRig.projectPointerToWorld(
      ndcX,
      ndcY,
      distToAlcove
    );

    return {
      screenUVTopLeft,
      normX,
      normY,
      ndcX,
      ndcY,
      worldPos,
    };
  }
}
