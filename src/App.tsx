import { useCallback, useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import { ALCOVES } from './data/alcoves';
import {
  ATMOSPHERE_COUNTS,
  DEFAULT_SHARDS,
  type AtmosphereDensity,
  type EngineConfigState,
  type EngineTelemetry,
  type LightingPresetId,
  type RendererBackend,
  type ShardImpactEvent,
  type ViscosityPresetId,
} from './types/engine';
import { AetheriumEngine } from './scene/AetheriumEngine';
import { PhysicsBridge } from './workers/PhysicsBridge';
import { AudioEngine } from './audio/AudioEngine';
import { TopBar } from './components/TopBar';
import { EditorialOverlay } from './components/EditorialOverlay';
import { EngineControlCapsule } from './components/EngineControlCapsule';
import { AperturePreloader } from './components/AperturePreloader';
import { MagneticCursor } from './components/MagneticCursor';

gsap.registerPlugin(ScrollTrigger);

const INITIAL_WEBGPU_AVAILABLE =
  typeof navigator !== 'undefined' && 'gpu' in navigator;

const INITIAL_ATMOSPHERE: AtmosphereDensity = '150k';
const HOLD_ACTIVATION_MS = 110;
const FULL_CHARGE_MS = 1350;

interface PointerHoldState {
  pointerDown: boolean;
  wellSpawned: boolean;
  pointerId: number;
  startMs: number;
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  prevMoveMs: number;
  screenDeltaX: number;
  screenDeltaY: number;
  worldPos: [number, number, number];
  worldVel: [number, number, number];
  ndcX: number;
  charge: number;
}

export default function App() {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const scrollTrackRef = useRef<HTMLElement | null>(null);

  const engineRef = useRef<AetheriumEngine | null>(null);
  const physicsRef = useRef<PhysicsBridge | null>(null);
  const audioRef = useRef<AudioEngine | null>(null);
  const lenisRef = useRef<Lenis | null>(null);

  const scrollProgressRef = useRef<number>(0);
  const prevScrollProgressRef = useRef<number>(0);
  const scrollVelocityRef = useRef<number>(0);
  const activeAlcoveRef = useRef<number>(0);
  const shardCountRef = useRef<number>(DEFAULT_SHARDS);
  const autoUnlockedAudioRef = useRef<boolean>(false);

  const cinemaModeRef = useRef<boolean>(false);
  const cinemaDirRef = useRef<1 | -1>(1);
  const cinemaLastPulseAlcoveRef = useRef<number>(-1);
  const cinemaLastPulseMsRef = useRef<number>(0);

  const holdRef = useRef<PointerHoldState>({
    pointerDown: false,
    wellSpawned: false,
    pointerId: -1,
    startMs: 0,
    x: 0,
    y: 0,
    prevX: 0,
    prevY: 0,
    prevMoveMs: 0,
    screenDeltaX: 0,
    screenDeltaY: 0,
    worldPos: [0, 0.5, 0],
    worldVel: [0, 0, 0],
    ndcX: 0,
    charge: 0,
  });

  const [bootReady, setBootReady] = useState<boolean>(false);
  const [wellUi, setWellUi] = useState<{ active: boolean; charge: number }>({
    active: false,
    charge: 0,
  });

  const [config, setConfig] = useState<EngineConfigState>({
    backend: INITIAL_WEBGPU_AVAILABLE ? 'webgpu' : 'webgl',
    lightingPreset: 'dichroic-obsidian',
    viscosityPreset: 'silica',
    atmosphereDensity: INITIAL_ATMOSPHERE,
    shardCount: DEFAULT_SHARDS,
    audioEnabled: false,
    cinemaMode: false,
  });

  const [telemetry, setTelemetry] = useState<EngineTelemetry>({
    fps: 120,
    frameTimeMs: 8.3,
    workerStepMs: 0.6,
    activeBackend: INITIAL_WEBGPU_AVAILABLE ? 'webgpu' : 'webgl',
    webgpuSupported: INITIAL_WEBGPU_AVAILABLE,
    backendSwitching: false,
    backendNotice: INITIAL_WEBGPU_AVAILABLE
      ? null
      : 'WebGPU unavailable in this browser — running WebGL 2 backend',
    shardCount: DEFAULT_SHARDS,
    moteCount: ATMOSPHERE_COUNTS[INITIAL_ATMOSPHERE],
    activeAlcoveIndex: 0,
    scrollProgress: 0,
    scrollVelocity: 0,
  });

  const [uiScrollProgress, setUiScrollProgress] = useState<number>(0);
  const [uiActiveAlcove, setUiActiveAlcove] = useState<number>(0);

  const stopCinemaMode = useCallback(() => {
    if (!cinemaModeRef.current) return;
    cinemaModeRef.current = false;
    setConfig((prev) => (prev.cinemaMode ? { ...prev, cinemaMode: false } : prev));
  }, []);

  useEffect(() => {
    const stageEl = stageRef.current;
    const trackEl = scrollTrackRef.current;
    if (!stageEl || !trackEl) return;

    let disposed = false;
    let rafId = 0;

    // 1. Spatial AudioWorklet Engine
    const audio = new AudioEngine();
    audioRef.current = audio;

    // 2. Off-thread Rapier3D Physics Bridge (with readiness promise)
    let resolvePhysicsReady: (() => void) | null = null;
    const physicsReadyPromise = new Promise<void>((resolve) => {
      resolvePhysicsReady = resolve;
    });

    const alcoveCenters = ALCOVES.map((a) => a.center);
    const physics = new PhysicsBridge({
      initialCount: shardCountRef.current,
      alcoveCenters,
      onReady: () => {
        resolvePhysicsReady?.();
      },
      onImpacts: (impacts: ShardImpactEvent[]) => {
        if (!audio.isEnabled()) return;
        for (let i = 0; i < impacts.length; i++) {
          const imp = impacts[i];
          const pan = Math.max(-0.95, Math.min(0.95, imp.x / 14));
          audio.triggerShardChime(pan, imp.energy, imp.isGlass);
        }
      },
    });
    physicsRef.current = physics;

    // 3. WebGPURenderer + TSL Fluid, 150k Compute Motes & Post-Processing Engine
    const engine = new AetheriumEngine({
      container: stageEl,
      initialBackend: INITIAL_WEBGPU_AVAILABLE ? 'webgpu' : 'webgl',
      initialLighting: 'dichroic-obsidian',
      initialViscosity: 'silica',
      initialAtmosphere: INITIAL_ATMOSPHERE,
      onTelemetry: (nextTelemetry) => {
        if (disposed) return;
        setTelemetry((prev) => ({
          ...prev,
          ...nextTelemetry,
          shardCount: shardCountRef.current,
        }));
        setConfig((prev) =>
          prev.backend !== nextTelemetry.activeBackend
            ? { ...prev, backend: nextTelemetry.activeBackend }
            : prev
        );
      },
    });
    engineRef.current = engine;

    // 4. Lenis Smooth Scroll + GSAP ScrollTrigger
    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    const lenis = new Lenis({
      autoRaf: false,
      lerp: prefersReducedMotion ? 0.18 : 0.085,
      smoothWheel: !prefersReducedMotion,
      wheelMultiplier: 0.95,
    });
    lenisRef.current = lenis;

    lenis.on('scroll', ScrollTrigger.update);

    const st = ScrollTrigger.create({
      trigger: trackEl,
      start: 'top top',
      end: 'bottom bottom',
      scrub: true,
      onUpdate: (self) => {
        scrollProgressRef.current = self.progress;
      },
    });

    // Safeguard #4: Bulletproof force-cancel helper for Gravity Well & AudioWorklet tension
    const forceCancelGravityWell = () => {
      const hold = holdRef.current;
      const wasWell = hold.wellSpawned;
      hold.pointerDown = false;
      hold.wellSpawned = false;
      hold.pointerId = -1;
      hold.charge = 0;

      if (wasWell) {
        engine.setGravityWell(false, hold.x, hold.y, 0);
        physics.setGravityWell(false, hold.worldPos, 0);
      }
      audio.updateGravityWell(false, 0, 0);
      setWellUi((prev) =>
        prev.active || prev.charge > 0 ? { active: false, charge: 0 } : prev
      );
    };

    const isInteractiveUiTarget = (target: EventTarget | null): boolean => {
      const el = target as HTMLElement | null;
      if (!el || typeof el.closest !== 'function') return false;
      return Boolean(
        el.closest(
          '[data-ui-interactive], [data-capsule], button, input, a, label, select, [role="button"]'
        )
      );
    };

    // 5. Window-level pointer interaction: fluid wakes, shard flinging, and Gravity Well hold/sling
    let lastImpulseSentMs = 0;
    const handlePointerMove = (e: PointerEvent) => {
      const hit = engine.onPointerMove(e.clientX, e.clientY);
      if (!hit) return;

      const now = performance.now();
      const hold = holdRef.current;

      if (hold.pointerDown) {
        const dtMove = Math.max(4, now - hold.prevMoveMs);
        const rawDx = (e.clientX - hold.prevX) / Math.max(1, window.innerWidth);
        const rawDy = (e.clientY - hold.prevY) / Math.max(1, window.innerHeight);
        const normScale = 16 / dtMove;

        hold.screenDeltaX = hold.screenDeltaX * 0.45 + rawDx * normScale * 0.55;
        hold.screenDeltaY = hold.screenDeltaY * 0.45 + rawDy * normScale * 0.55;
        hold.prevX = e.clientX;
        hold.prevY = e.clientY;
        hold.prevMoveMs = now;
        hold.x = e.clientX;
        hold.y = e.clientY;
        hold.worldPos = hit.worldPos;
        hold.worldVel = [
          hold.worldVel[0] * 0.35 + hit.worldVel[0] * 0.65,
          hold.worldVel[1] * 0.35 + hit.worldVel[1] * 0.65,
          hold.worldVel[2] * 0.35 + hit.worldVel[2] * 0.65,
        ];
        hold.ndcX = hit.ndcX;
      }

      if (hold.wellSpawned) {
        // Gravity well handles shard attraction directly inside the RAF loop
        return;
      }

      const speedSq =
        hit.worldVel[0] * hit.worldVel[0] +
        hit.worldVel[1] * hit.worldVel[1] +
        hit.worldVel[2] * hit.worldVel[2];

      if (now - lastImpulseSentMs > 22) {
        lastImpulseSentMs = now;
        physics.sendPointerImpulse(hit.worldPos, hit.worldVel, 6.4);
      }

      if (speedSq > 28 && audio.isEnabled()) {
        audio.triggerHoverPing(hit.ndcX, activeAlcoveRef.current);
      }
    };

    const handlePointerDown = (e: PointerEvent) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      if (isInteractiveUiTarget(e.target)) return;

      // Auto-unlock spatial audio gently on first 3D canvas gesture
      if (!autoUnlockedAudioRef.current) {
        autoUnlockedAudioRef.current = true;
        audio.unlockAndStart().then((ok) => {
          if (!disposed && ok) {
            setConfig((prev) => ({ ...prev, audioEnabled: true }));
          }
        });
      }

      const hit = engine.onPointerMove(e.clientX, e.clientY);
      const now = performance.now();
      const hold = holdRef.current;

      hold.pointerDown = true;
      hold.wellSpawned = false;
      hold.pointerId = e.pointerId;
      hold.startMs = now;
      hold.x = e.clientX;
      hold.y = e.clientY;
      hold.prevX = e.clientX;
      hold.prevY = e.clientY;
      hold.prevMoveMs = now;
      hold.screenDeltaX = 0;
      hold.screenDeltaY = 0;
      hold.charge = 0;
      if (hit) {
        hold.worldPos = hit.worldPos;
        hold.worldVel = hit.worldVel;
        hold.ndcX = hit.ndcX;
      }
    };

    const handlePointerUp = (e: PointerEvent) => {
      const hold = holdRef.current;
      if (!hold.pointerDown) return;
      if (hold.pointerId !== -1 && e.pointerId !== hold.pointerId) return;

      const wasWell = hold.wellSpawned;
      const finalCharge = Math.max(0.15, hold.charge);
      const releaseX = Number.isFinite(e.clientX) ? e.clientX : hold.x;
      const releaseY = Number.isFinite(e.clientY) ? e.clientY : hold.y;

      const hit = engine.onPointerMove(releaseX, releaseY);
      const releaseWorldPos = hit ? hit.worldPos : hold.worldPos;
      const releaseWorldVel: [number, number, number] = hit
        ? [
            hold.worldVel[0] * 0.5 + hit.worldVel[0] * 0.5,
            hold.worldVel[1] * 0.5 + hit.worldVel[1] * 0.5,
            hold.worldVel[2] * 0.5 + hit.worldVel[2] * 0.5,
          ]
        : hold.worldVel;
      const releasePan = Math.max(
        -0.95,
        Math.min(0.95, hit ? hit.ndcX : hold.ndcX)
      );

      hold.pointerDown = false;
      hold.wellSpawned = false;
      hold.pointerId = -1;
      hold.charge = 0;

      if (wasWell) {
        // Detonate directional sling impulse + polyphonic glass cascade!
        const slingScreenDelta: [number, number] = [
          hold.screenDeltaX,
          hold.screenDeltaY,
        ];
        engine.triggerGravitySling(
          releaseX,
          releaseY,
          releaseWorldVel,
          slingScreenDelta,
          finalCharge
        );
        physics.triggerGravitySling(
          releaseWorldPos,
          releaseWorldVel,
          finalCharge
        );

        const speedMag = Math.hypot(
          releaseWorldVel[0],
          releaseWorldVel[1],
          releaseWorldVel[2]
        );
        if (audio.isEnabled()) {
          audio.triggerSlingCascade(
            releasePan,
            finalCharge,
            speedMag,
            activeAlcoveRef.current
          );
        } else {
          audio.updateGravityWell(false, 0, 0);
        }

        setWellUi({ active: false, charge: 0 });
      } else {
        // Short tap (< 110ms): crisp localized shard nudge
        if (hit) {
          physics.sendPointerImpulse(
            hit.worldPos,
            [
              hit.worldVel[0] * 1.8,
              hit.worldVel[1] * 1.8 + 3.0,
              hit.worldVel[2] * 1.8,
            ],
            8.5
          );
          if (audio.isEnabled()) {
            audio.triggerShardChime(hit.ndcX, 0.72, true);
          }
        }
      }
    };

    const handleVisibilityChange = () => {
      if (document.hidden) {
        forceCancelGravityWell();
      }
    };

    const handleManualScrollInterrupt = (e: Event) => {
      if (!cinemaModeRef.current) return;
      if (isInteractiveUiTarget(e.target)) return;
      cinemaModeRef.current = false;
      setConfig((prev) =>
        prev.cinemaMode ? { ...prev, cinemaMode: false } : prev
      );
    };

    const handleKeyInterrupt = (e: KeyboardEvent) => {
      if (!cinemaModeRef.current) return;
      if (
        e.key === 'ArrowDown' ||
        e.key === 'ArrowUp' ||
        e.key === 'PageDown' ||
        e.key === 'PageUp' ||
        e.key === 'Home' ||
        e.key === 'End' ||
        e.key === ' '
      ) {
        cinemaModeRef.current = false;
        setConfig((prev) =>
          prev.cinemaMode ? { ...prev, cinemaMode: false } : prev
        );
      }
    };

    const handleResize = () => {
      engine.resize(window.innerWidth, window.innerHeight);
      ScrollTrigger.refresh();
    };

    window.addEventListener('pointermove', handlePointerMove, { passive: true });
    window.addEventListener('pointerdown', handlePointerDown, { passive: true });
    window.addEventListener('pointerup', handlePointerUp, { passive: true });
    window.addEventListener('pointercancel', forceCancelGravityWell);
    window.addEventListener('blur', forceCancelGravityWell);
    window.addEventListener('contextmenu', forceCancelGravityWell);
    document.addEventListener('visibilitychange', handleVisibilityChange);
    window.addEventListener('wheel', handleManualScrollInterrupt, {
      passive: true,
    });
    window.addEventListener('touchstart', handleManualScrollInterrupt, {
      passive: true,
    });
    window.addEventListener('keydown', handleKeyInterrupt);
    window.addEventListener('resize', handleResize);

    // Safeguard #5: Race document.fonts.ready + engine/physics boot against 2000ms fallback timeout
    const fontsReadyGuarded =
      typeof document !== 'undefined' && document.fonts?.ready
        ? Promise.race([
            document.fonts.ready.then(() => undefined).catch(() => undefined),
            new Promise<void>((resolve) => window.setTimeout(resolve, 2000)),
          ])
        : Promise.resolve();

    const engineInitPromise = engine.init().then(() => {
      if (disposed) return;
      const initialTel = engine.getTelemetry();
      setTelemetry((prev) => ({
        ...prev,
        ...initialTel,
        shardCount: shardCountRef.current,
      }));
      setConfig((prev) => ({ ...prev, backend: initialTel.activeBackend }));
    });

    Promise.race([
      Promise.all([engineInitPromise, physicsReadyPromise, fontsReadyGuarded]),
      new Promise<void>((resolve) => window.setTimeout(resolve, 2200)),
    ]).then(() => {
      if (!disposed) {
        setBootReady(true);
      }
    });

    // Unified 120fps master loop
    let lastFrameMs = performance.now();
    let lastWorkerScrollSyncMs = 0;
    let lastWorkerWellSyncMs = 0;
    let lastUiSyncMs = 0;

    const tick = (nowMs: number) => {
      if (disposed) return;
      rafId = window.requestAnimationFrame(tick);

      const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
      lastFrameMs = nowMs;

      const maxScroll = Math.max(
        1,
        document.documentElement.scrollHeight - window.innerHeight
      );

      // Auto-Flythrough Cinema Mode pilot
      if (cinemaModeRef.current) {
        // Gentle curatorial slow-down near chamber focal points (0, 0.25, 0.5, 0.75, 1.0)
        const curP = scrollProgressRef.current;
        const chamberPhase = Math.cos(curP * (ALCOVES.length - 1) * Math.PI * 2);
        const speedScale = 0.78 - 0.32 * chamberPhase; // slower inside alcoves, brisker in corridors
        let nextP = curP + cinemaDirRef.current * dt * 0.055 * speedScale;

        if (nextP >= 1) {
          nextP = 1;
          cinemaDirRef.current = -1;
        } else if (nextP <= 0) {
          nextP = 0;
          cinemaDirRef.current = 1;
        }

        scrollProgressRef.current = nextP;
        const targetScrollY = nextP * maxScroll;
        lenis.scrollTo(targetScrollY, { immediate: true });
        ScrollTrigger.update();
      } else {
        lenis.raf(nowMs);
      }

      // Compute exact normalized scroll progress
      const nativeProgress = Math.max(0, Math.min(1, window.scrollY / maxScroll));
      const progress = cinemaModeRef.current
        ? scrollProgressRef.current
        : Math.abs(nativeProgress - scrollProgressRef.current) > 0.02
          ? nativeProgress
          : scrollProgressRef.current;
      scrollProgressRef.current = progress;

      // Damped scroll velocity combining Lenis velocity & progress derivative
      const rawDerivVel = (progress - prevScrollProgressRef.current) / dt;
      prevScrollProgressRef.current = progress;
      const lenisVel = lenis.velocity * 0.018;
      const targetVel =
        Math.abs(lenisVel) > Math.abs(rawDerivVel * 2.2)
          ? lenisVel
          : rawDerivVel * 2.2;
      scrollVelocityRef.current +=
        (Math.max(-3.5, Math.min(3.5, targetVel)) - scrollVelocityRef.current) *
        Math.min(1, dt * 12);

      const alcoveIdx = Math.min(
        ALCOVES.length - 1,
        Math.max(0, Math.round(progress * (ALCOVES.length - 1)))
      );
      activeAlcoveRef.current = alcoveIdx;

      // Periodic Cinema Mode kinetic pulses upon entering each chamber
      if (cinemaModeRef.current) {
        const distToChamberCenter = Math.abs(
          progress * (ALCOVES.length - 1) - alcoveIdx
        );
        if (
          distToChamberCenter < 0.08 &&
          (alcoveIdx !== cinemaLastPulseAlcoveRef.current ||
            nowMs - cinemaLastPulseMsRef.current > 5200) &&
          nowMs - cinemaLastPulseMsRef.current > 2400
        ) {
          cinemaLastPulseAlcoveRef.current = alcoveIdx;
          cinemaLastPulseMsRef.current = nowMs;
          physics.triggerShockwave(ALCOVES[alcoveIdx].center, 0.9);
          if (audio.isEnabled()) {
            audio.triggerShardChime(-0.4, 0.68, true);
            audio.triggerShardChime(0.4, 0.62, false);
          }
        }
      }

      // Evaluate Gravity Well hold promotion & active vortex tension
      const hold = holdRef.current;
      if (hold.pointerDown) {
        const heldMs = nowMs - hold.startMs;
        if (!hold.wellSpawned && heldMs >= HOLD_ACTIVATION_MS) {
          hold.wellSpawned = true;
          // Cleanly disengage Cinema tour when user takes tactile control
          if (cinemaModeRef.current) {
            cinemaModeRef.current = false;
            setConfig((prev) =>
              prev.cinemaMode ? { ...prev, cinemaMode: false } : prev
            );
          }
        }

        if (hold.wellSpawned) {
          const charge = Math.max(
            0.04,
            Math.min(1, (heldMs - HOLD_ACTIVATION_MS) / FULL_CHARGE_MS)
          );
          hold.charge = charge;

          const wellInfo = engine.setGravityWell(
            true,
            hold.x,
            hold.y,
            charge
          );
          if (wellInfo) {
            hold.worldPos = wellInfo.worldPos;
            if (nowMs - lastWorkerWellSyncMs >= 16) {
              lastWorkerWellSyncMs = nowMs;
              physics.setGravityWell(true, wellInfo.worldPos, charge);
            }
            audio.updateGravityWell(true, charge, wellInfo.pan);
          }
        }
      }

      // Upload latest off-thread Rapier3D shard transforms & worker step timing
      const snapshot = physics.getLatestSnapshot();
      if (snapshot) {
        engine.updateShards(snapshot.buffer, snapshot.count);
        engine.setWorkerStepMs(snapshot.workerStepMs);
      }

      // Sync scroll state to physics worker at ~30Hz
      if (nowMs - lastWorkerScrollSyncMs > 32) {
        lastWorkerScrollSyncMs = nowMs;
        physics.sendScrollState(progress, scrollVelocityRef.current, alcoveIdx);
      }

      // Update AudioWorklet harmonic scroll swell
      audio.updateScroll(Math.abs(scrollVelocityRef.current), alcoveIdx);
      const audioLevel = audio.getAudioLevel();

      // Render WebGPU/WebGL TSL frame (150k compute motes + fluid + shards + post)
      engine.stepFrame(nowMs, progress, scrollVelocityRef.current, audioLevel);

      // Sync floating React editorial, cursor charge & progress UI (~30Hz)
      if (nowMs - lastUiSyncMs > 28) {
        lastUiSyncMs = nowMs;
        setUiScrollProgress((prev) =>
          Math.abs(prev - progress) > 0.0005 ? progress : prev
        );
        setUiActiveAlcove((prev) => (prev !== alcoveIdx ? alcoveIdx : prev));

        if (hold.wellSpawned) {
          setWellUi((prev) =>
            !prev.active || Math.abs(prev.charge - hold.charge) > 0.015
              ? { active: true, charge: hold.charge }
              : prev
          );
        }
      }
    };

    rafId = window.requestAnimationFrame(tick);

    return () => {
      disposed = true;
      window.cancelAnimationFrame(rafId);
      window.removeEventListener('pointermove', handlePointerMove);
      window.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('pointerup', handlePointerUp);
      window.removeEventListener('pointercancel', forceCancelGravityWell);
      window.removeEventListener('blur', forceCancelGravityWell);
      window.removeEventListener('contextmenu', forceCancelGravityWell);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      window.removeEventListener('wheel', handleManualScrollInterrupt);
      window.removeEventListener('touchstart', handleManualScrollInterrupt);
      window.removeEventListener('keydown', handleKeyInterrupt);
      window.removeEventListener('resize', handleResize);
      st.kill();
      lenis.destroy();
      physics.dispose();
      audio.dispose();
      engine.dispose();
    };
  }, []);

  const handleToggleAudio = useCallback(async () => {
    const audio = audioRef.current;
    if (!audio) return;
    autoUnlockedAudioRef.current = true;
    const next = !config.audioEnabled;
    const active = await audio.setEnabled(next);
    setConfig((prev) => ({ ...prev, audioEnabled: active }));
  }, [config.audioEnabled]);

  const handleSelectAlcove = useCallback(
    (index: number) => {
      stopCinemaMode();
      const clamped = Math.max(0, Math.min(ALCOVES.length - 1, index));
      const maxScroll = Math.max(
        0,
        document.documentElement.scrollHeight - window.innerHeight
      );
      const targetY = (clamped / (ALCOVES.length - 1)) * maxScroll;
      if (lenisRef.current) {
        lenisRef.current.scrollTo(targetY, { duration: 1.5 });
      } else {
        window.scrollTo({ top: targetY, behavior: 'smooth' });
      }
    },
    [stopCinemaMode]
  );

  const handleChangeBackend = useCallback(async (target: RendererBackend) => {
    const engine = engineRef.current;
    if (!engine) return;
    setTelemetry((prev) => ({ ...prev, backendSwitching: true }));
    const actual = await engine.setBackend(target);
    const latestTel = engine.getTelemetry();
    setConfig((prev) => ({ ...prev, backend: actual }));
    setTelemetry((prev) => ({
      ...prev,
      ...latestTel,
      activeBackend: actual,
      backendSwitching: false,
      shardCount: shardCountRef.current,
    }));
  }, []);

  const handleChangeLighting = useCallback((preset: LightingPresetId) => {
    setConfig((prev) => ({ ...prev, lightingPreset: preset }));
    engineRef.current?.setLightingPreset(preset);
  }, []);

  const handleChangeViscosity = useCallback((preset: ViscosityPresetId) => {
    setConfig((prev) => ({ ...prev, viscosityPreset: preset }));
    engineRef.current?.setViscosityPreset(preset);
  }, []);

  const handleChangeAtmosphere = useCallback((density: AtmosphereDensity) => {
    setConfig((prev) => ({ ...prev, atmosphereDensity: density }));
    engineRef.current?.setAtmosphereDensity(density);
    setTelemetry((prev) => ({
      ...prev,
      moteCount: ATMOSPHERE_COUNTS[density],
    }));
  }, []);

  const handleChangeShardCount = useCallback((count: number) => {
    shardCountRef.current = count;
    setConfig((prev) => ({ ...prev, shardCount: count }));
    setTelemetry((prev) => ({ ...prev, shardCount: count }));
    physicsRef.current?.setShardCount(count);
  }, []);

  const handleTriggerShockwave = useCallback(() => {
    const center =
      engineRef.current?.getActiveAlcoveCenter() ??
      ALCOVES[activeAlcoveRef.current].center;
    physicsRef.current?.triggerShockwave(center, 1.0);
    if (audioRef.current?.isEnabled()) {
      audioRef.current.triggerShardChime(-0.45, 0.85, true);
      audioRef.current.triggerShardChime(0.45, 0.8, false);
    }
  }, []);

  const handleToggleCinemaMode = useCallback(() => {
    const next = !cinemaModeRef.current;
    cinemaModeRef.current = next;
    if (next) {
      cinemaDirRef.current = scrollProgressRef.current >= 0.96 ? -1 : 1;
      cinemaLastPulseAlcoveRef.current = activeAlcoveRef.current;
      cinemaLastPulseMsRef.current = performance.now() - 1800;
      handleTriggerShockwave();
    }
    setConfig((prev) => ({ ...prev, cinemaMode: next }));
  }, [handleTriggerShockwave]);

  return (
    <div className="aetherium-root">
      {/* 1.2s Architectural Oculus Iris Preloader */}
      <AperturePreloader ready={bootReady} />

      {/* Lag-free desktop velocity-stretching magnetic reticle */}
      <MagneticCursor wellActive={wellUi.active} wellCharge={wellUi.charge} />

      {/* Full-bleed fixed 3D WebGPURenderer + TSL stage */}
      <div ref={stageRef} className="aetherium-stage" aria-hidden="true" />

      {/* Minimal architectural top navigation & spatial progress hairline */}
      <TopBar
        activeAlcoveIndex={uiActiveAlcove}
        scrollProgress={uiScrollProgress}
        audioEnabled={config.audioEnabled}
        onToggleAudio={handleToggleAudio}
        onSelectAlcove={handleSelectAlcove}
      />

      {/* Pointer-transparent floating curatorial prose & semantic headings */}
      <EditorialOverlay
        scrollProgress={uiScrollProgress}
        activeAlcoveIndex={uiActiveAlcove}
      />

      {/* Bottom-right Hardware Pusher, 60px Sparkline & Cinema Tour Capsule */}
      <EngineControlCapsule
        config={config}
        telemetry={telemetry}
        onChangeBackend={handleChangeBackend}
        onChangeLighting={handleChangeLighting}
        onChangeViscosity={handleChangeViscosity}
        onChangeAtmosphere={handleChangeAtmosphere}
        onChangeShardCount={handleChangeShardCount}
        onTriggerShockwave={handleTriggerShockwave}
        onToggleCinemaMode={handleToggleCinemaMode}
      />

      {/* Continuous 5-chamber scroll promenade spacer track */}
      <main
        ref={scrollTrackRef}
        className="aetherium-scroll-track"
        aria-label="Aetherium five-chamber spatial promenade"
      >
        {ALCOVES.map((alcove) => (
          <section
            key={alcove.id}
            id={`chamber-${alcove.index + 1}`}
            className="aetherium-alcove-spacer"
            data-alcove-index={alcove.index}
          />
        ))}
      </main>
    </div>
  );
}
