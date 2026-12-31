import {
  DEFAULT_SHARDS,
  MAX_SHARDS,
  MIN_SHARDS,
  type PhysicsWorkerInMessage,
  type PhysicsWorkerOutMessage,
  type ShardImpactEvent,
} from '../types/engine';

export interface PhysicsFrameSnapshot {
  buffer: Float32Array;
  count: number;
  workerStepMs: number;
}

export class PhysicsBridge {
  private readonly worker: Worker;
  private readonly onReady?: (count: number) => void;
  private readonly onImpacts?: (impacts: ShardImpactEvent[]) => void;

  private latestBuffer: Float32Array | null = null;
  private latestCount: number;
  private latestWorkerStepMs = 0.6;
  private requestedCount: number;
  private readonly snapshot: PhysicsFrameSnapshot = {
    buffer: new Float32Array(0),
    count: 0,
    workerStepMs: 0.6,
  };
  private hasFrame = false;
  private disposed = false;

  constructor(options: {
    initialCount: number;
    alcoveCenters: Array<[number, number, number]>;
    onReady?: (count: number) => void;
    onImpacts?: (impacts: ShardImpactEvent[]) => void;
  }) {
    const initialCount = PhysicsBridge.clampShardCount(options.initialCount);
    this.latestCount = initialCount;
    this.requestedCount = initialCount;
    this.onReady = options.onReady;
    this.onImpacts = options.onImpacts;

    this.worker = new Worker(
      new URL('./physics.worker.ts', import.meta.url),
      { type: 'module' }
    );

    this.worker.onmessage = (event: MessageEvent<PhysicsWorkerOutMessage>) => {
      if (this.disposed) return;
      const data = event.data;
      if (!data) return;

      if (data.type === 'READY') {
        this.latestCount = data.count;
        this.onReady?.(data.count);
        return;
      }

      if (data.type === 'FRAME') {
        const prev = this.latestBuffer;
        if (prev !== null && prev.buffer.byteLength > 0) {
          const returnMsg: PhysicsWorkerInMessage = {
            type: 'RETURN_BUFFER',
            buffer: prev,
          };
          this.worker.postMessage(returnMsg, [prev.buffer as ArrayBuffer]);
        }

        this.latestBuffer = data.buffer;
        this.latestCount = data.count;
        this.latestWorkerStepMs = data.workerStepMs;
        this.snapshot.buffer = data.buffer;
        this.snapshot.count = data.count;
        this.snapshot.workerStepMs = data.workerStepMs;
        this.hasFrame = true;

        if (data.impacts.length > 0) {
          this.onImpacts?.(data.impacts);
        }
      }
    };

    const initMsg: PhysicsWorkerInMessage = {
      type: 'INIT',
      initialCount,
      alcoveCenters: options.alcoveCenters,
    };
    this.worker.postMessage(initMsg);
  }

  private static clampShardCount(count: number): number {
    if (!Number.isFinite(count)) return DEFAULT_SHARDS;
    return Math.max(MIN_SHARDS, Math.min(MAX_SHARDS, Math.round(count)));
  }

  getLatestSnapshot(): PhysicsFrameSnapshot | null {
    if (
      this.disposed ||
      !this.hasFrame ||
      this.latestBuffer === null ||
      this.latestBuffer.buffer.byteLength === 0
    ) {
      return null;
    }
    return this.snapshot;
  }

  getLatestWorkerStepMs(): number {
    return this.latestWorkerStepMs;
  }

  setShardCount(count: number): void {
    if (this.disposed) return;
    const clamped = PhysicsBridge.clampShardCount(count);
    if (clamped === this.requestedCount) return;
    this.requestedCount = clamped;

    const msg: PhysicsWorkerInMessage = {
      type: 'SET_COUNT',
      count: clamped,
    };
    this.worker.postMessage(msg);
  }

  sendPointerImpulse(
    worldPos: [number, number, number],
    worldVel: [number, number, number],
    radius = 6.0
  ): void {
    if (this.disposed) return;
    if (
      !Number.isFinite(worldPos[0]) ||
      !Number.isFinite(worldPos[1]) ||
      !Number.isFinite(worldPos[2]) ||
      !Number.isFinite(worldVel[0]) ||
      !Number.isFinite(worldVel[1]) ||
      !Number.isFinite(worldVel[2])
    ) {
      return;
    }

    const msg: PhysicsWorkerInMessage = {
      type: 'POINTER_IMPULSE',
      worldPos,
      worldVel,
      radius: Number.isFinite(radius) && radius > 0 ? radius : 6.0,
    };
    this.worker.postMessage(msg);
  }

  sendScrollState(
    scrollProgress: number,
    scrollVelocity: number,
    activeAlcove: number
  ): void {
    if (this.disposed) return;
    const msg: PhysicsWorkerInMessage = {
      type: 'SCROLL_STATE',
      scrollProgress: Number.isFinite(scrollProgress) ? scrollProgress : 0,
      scrollVelocity: Number.isFinite(scrollVelocity) ? scrollVelocity : 0,
      activeAlcove: Number.isFinite(activeAlcove) ? Math.round(activeAlcove) : 0,
    };
    this.worker.postMessage(msg);
  }

  triggerShockwave(origin: [number, number, number], strength = 1.0): void {
    if (this.disposed) return;
    if (
      !Number.isFinite(origin[0]) ||
      !Number.isFinite(origin[1]) ||
      !Number.isFinite(origin[2])
    ) {
      return;
    }

    const msg: PhysicsWorkerInMessage = {
      type: 'SHOCKWAVE',
      origin,
      strength: Number.isFinite(strength) ? strength : 1.0,
    };
    this.worker.postMessage(msg);
  }

  setGravityWell(
    active: boolean,
    worldPos: [number, number, number],
    charge: number
  ): void {
    if (this.disposed) return;
    const posFinite =
      Number.isFinite(worldPos[0]) &&
      Number.isFinite(worldPos[1]) &&
      Number.isFinite(worldPos[2]);

    if (active && !posFinite) {
      return;
    }

    const safePos: [number, number, number] = posFinite
      ? [worldPos[0], worldPos[1], worldPos[2]]
      : [0, 0, 0];
    const safeCharge = Number.isFinite(charge)
      ? Math.max(0, Math.min(1, charge))
      : 0;

    const msg: PhysicsWorkerInMessage = {
      type: 'GRAVITY_WELL',
      active: Boolean(active),
      worldPos: safePos,
      charge: safeCharge,
    };
    this.worker.postMessage(msg);
  }

  triggerGravitySling(
    worldPos: [number, number, number],
    slingVel: [number, number, number],
    charge: number
  ): void {
    if (this.disposed) return;
    if (
      !Number.isFinite(worldPos[0]) ||
      !Number.isFinite(worldPos[1]) ||
      !Number.isFinite(worldPos[2])
    ) {
      this.setGravityWell(false, [0, 0, 0], 0);
      return;
    }

    const safeVel: [number, number, number] = [
      Number.isFinite(slingVel[0]) ? slingVel[0] : 0,
      Number.isFinite(slingVel[1]) ? slingVel[1] : 0,
      Number.isFinite(slingVel[2]) ? slingVel[2] : 0,
    ];
    const safeCharge = Number.isFinite(charge)
      ? Math.max(0, Math.min(1, charge))
      : 0;

    const msg: PhysicsWorkerInMessage = {
      type: 'GRAVITY_SLING',
      worldPos: [worldPos[0], worldPos[1], worldPos[2]],
      slingVel: safeVel,
      charge: safeCharge,
    };
    this.worker.postMessage(msg);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.worker.onmessage = null;
    this.worker.onerror = null;
    this.worker.terminate();
    this.latestBuffer = null;
    this.hasFrame = false;
  }
}
