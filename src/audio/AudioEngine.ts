import { ALCOVES } from '../data/alcoves';

const MASTER_ACTIVE_GAIN = 0.88;
const HOVER_MIN_INTERVAL_MS = 90;
const CHIME_BURST_WINDOW_MS = 18;

function clamp(val: number, min: number, max: number): number {
  if (!Number.isFinite(val)) return min;
  return Math.min(max, Math.max(min, val));
}

export class AudioEngine {
  private ctx: AudioContext | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private masterGain: GainNode | null = null;
  private initPromise: Promise<boolean> | null = null;

  private enabled = false;
  private disposed = false;

  private activeAlcoveIndex = 0;
  private lastScrollVelocity = 0;
  private audioLevel = 0;

  private lastHoverPingMs = 0;
  private lastShardChimeMs = 0;
  private arpeggioStep = 0;
  private shardVoiceCursor = 0;

  private wellTensionActive = false;
  private lastWellPostMs = 0;
  private cascadeTimers: number[] = [];

  async unlockAndStart(): Promise<boolean> {
    if (this.disposed) return false;

    if (this.workletNode && this.ctx && this.masterGain) {
      if (this.ctx.state === 'suspended') {
        try {
          await this.ctx.resume();
        } catch {
          return false;
        }
      }
      this.rampMasterGain(true);
      this.enabled = true;
      this.pushAlcoveState();
      return true;
    }

    if (this.initPromise) {
      return this.initPromise;
    }

    this.initPromise = this.initializeAudioGraph();
    const ok = await this.initPromise;
    this.initPromise = null;
    return ok;
  }

  private async initializeAudioGraph(): Promise<boolean> {
    if (typeof window === 'undefined') return false;

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;

    if (!AudioCtx) return false;

    try {
      const ctx = new AudioCtx({ latencyHint: 'interactive' });
      this.ctx = ctx;

      if (!ctx.audioWorklet) {
        await ctx.close();
        this.ctx = null;
        return false;
      }

      const masterGain = ctx.createGain();
      masterGain.gain.setValueAtTime(0.0001, ctx.currentTime);
      masterGain.connect(ctx.destination);
      this.masterGain = masterGain;

      await this.ctx.audioWorklet.addModule(
        `${import.meta.env.BASE_URL}aetherium.worklet.js`
      );

      if (this.disposed || !this.ctx) {
        return false;
      }

      const workletNode = new AudioWorkletNode(
        this.ctx,
        'aetherium-processor',
        {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        }
      );

      workletNode.port.onmessage = (
        event: MessageEvent<{ type?: string; rms?: number }>
      ) => {
        const data = event.data;
        if (data && data.type === 'LEVEL' && Number.isFinite(data.rms)) {
          // Normalize RMS (~0..0.28) into responsive 0..1 telemetry for vault pulsing
          const scaled = clamp((data.rms ?? 0) * 4.2, 0, 1);
          this.audioLevel = this.audioLevel * 0.35 + scaled * 0.65;
        }
      };

      workletNode.connect(masterGain);
      this.workletNode = workletNode;

      if (this.ctx.state === 'suspended') {
        await this.ctx.resume();
      }

      this.enabled = true;
      this.rampMasterGain(true);
      this.pushAlcoveState();

      // Subtle opening harmonic confirmation ping
      this.postChime(this.quantizePitch(0.55, true), 0.0, 0.09, true);
      return true;
    } catch {
      this.enabled = false;
      return false;
    }
  }

  async setEnabled(enabled: boolean): Promise<boolean> {
    if (this.disposed) return false;

    if (enabled) {
      const started = await this.unlockAndStart();
      if (started && this.workletNode) {
        this.postChime(this.quantizePitch(0.62, true), 0.0, 0.085, true);
      }
      return started;
    }

    this.enabled = false;
    this.audioLevel = 0;
    this.clearCascadeTimers();
    this.postWellOff();
    this.rampMasterGain(false);
    return false;
  }

  /**
   * Drives the AudioWorklet rising harmonic tension layer while a Gravity Well
   * is charging. Any inactive / disabled call always posts a clean ramp-down so
   * tension can never remain stuck on.
   */
  updateGravityWell(active: boolean, charge: number, pan: number): void {
    if (!this.workletNode) {
      this.wellTensionActive = false;
      return;
    }

    if (!active || !this.enabled) {
      this.postWellOff();
      return;
    }

    const now = performance.now();
    // Throttle to ~60Hz; the worklet smooths between updates at audio rate
    if (this.wellTensionActive && now - this.lastWellPostMs < 15) return;
    this.lastWellPostMs = now;
    this.wellTensionActive = true;

    this.workletNode.port.postMessage({
      type: 'WELL',
      active: true,
      charge: clamp(charge, 0, 1),
      pan: clamp(pan, -1, 1),
    });
  }

  /**
   * Releases the tension layer and fires a staggered 6-note rising borosilicate
   * glass cascade fanned across the stereo field along the sling trajectory.
   */
  triggerSlingCascade(
    pan: number,
    charge: number,
    releaseSpeed: number,
    activeAlcoveIndex?: number
  ): void {
    this.updateGravityWell(false, 0, pan);
    if (!this.enabled || !this.workletNode) return;

    if (typeof activeAlcoveIndex === 'number') {
      this.activeAlcoveIndex = clamp(
        Math.round(activeAlcoveIndex),
        0,
        ALCOVES.length - 1
      );
    }

    this.clearCascadeTimers();

    const scale = this.buildHarmonicScale(this.activeAlcoveIndex, true);
    const ascending = [0, 1, 3, 4, 6, 7];
    const offsets = [0, 36, 74, 115, 160, 210];
    const normCharge = clamp(charge, 0.1, 1);
    const speedBoost = clamp(releaseSpeed / 30, 0, 1);
    const basePan = clamp(pan, -0.9, 0.9);
    const fanDir = basePan >= 0 ? 1 : -1;

    for (let i = 0; i < ascending.length; i++) {
      const timer = window.setTimeout(() => {
        if (!this.enabled || !this.workletNode || this.disposed) return;
        const degree = Math.min(scale.length - 1, ascending[i]);
        const microDetune = 1 + (Math.random() - 0.5) * 0.002;
        const freq = scale[degree] * microDetune;
        const notePan = clamp(basePan + fanDir * (i / 5) * 0.55 - fanDir * 0.2, -1, 1);
        const decayShape = 1 - i * 0.09;
        const gain =
          (0.07 + 0.11 * normCharge + 0.04 * speedBoost) * decayShape;
        this.postChime(freq, notePan, gain, i % 3 !== 2);
      }, offsets[i]);
      this.cascadeTimers.push(timer);
    }
  }

  isEnabled(): boolean {
    return this.enabled && !this.disposed;
  }

  updateScroll(scrollVelocity: number, activeAlcoveIndex: number): void {
    const safeIndex = clamp(
      Math.round(activeAlcoveIndex),
      0,
      ALCOVES.length - 1
    );
    this.activeAlcoveIndex = safeIndex;
    this.lastScrollVelocity = clamp(Math.abs(scrollVelocity), 0, 1);

    if (!this.enabled || !this.workletNode) return;
    this.pushAlcoveState();
  }

  triggerShardChime(screenPan: number, energy: number, isGlass: boolean): void {
    if (!this.enabled || !this.workletNode) return;

    const now = performance.now();
    if (now - this.lastShardChimeMs < CHIME_BURST_WINDOW_MS) {
      return;
    }
    this.lastShardChimeMs = now;

    const normEnergy = clamp(energy, 0.05, 1.0);
    const freq = this.quantizePitch(normEnergy, isGlass);
    const pan = clamp(screenPan, -1.0, 1.0);
    const gain = isGlass
      ? 0.045 + normEnergy * 0.165
      : 0.055 + normEnergy * 0.175;

    this.postChime(freq, pan, gain, isGlass);
  }

  triggerHoverPing(screenPan: number, activeAlcoveIndex?: number): void {
    if (!this.enabled || !this.workletNode) return;

    const now = performance.now();
    if (now - this.lastHoverPingMs < HOVER_MIN_INTERVAL_MS) {
      return;
    }
    this.lastHoverPingMs = now;

    if (typeof activeAlcoveIndex === 'number') {
      this.activeAlcoveIndex = clamp(
        Math.round(activeAlcoveIndex),
        0,
        ALCOVES.length - 1
      );
    }

    const scale = this.buildHarmonicScale(this.activeAlcoveIndex, true);
    // Arch arpeggio pattern across crystalline modal degrees
    const pattern = [0, 2, 4, 5, 7, 6, 4, 2];
    const degree = pattern[this.arpeggioStep % pattern.length] % scale.length;
    this.arpeggioStep = (this.arpeggioStep + 1) % pattern.length;

    const microDetune = 1 + (Math.random() - 0.5) * 0.0022;
    const freq = scale[degree] * microDetune;
    const pan = clamp(screenPan, -1.0, 1.0);
    const isGlass = this.arpeggioStep % 4 !== 0;
    const gain = isGlass ? 0.072 : 0.064;

    this.postChime(freq, pan, gain, isGlass);
  }

  getAudioLevel(): number {
    if (!this.enabled || this.disposed) return 0;
    return clamp(this.audioLevel, 0, 1);
  }

  dispose(): void {
    if (this.disposed) return;
    this.clearCascadeTimers();
    this.postWellOff();
    this.disposed = true;
    this.enabled = false;
    this.audioLevel = 0;

    if (this.workletNode) {
      try {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // Ignore disconnect errors on teardown
      }
      this.workletNode = null;
    }

    if (this.masterGain) {
      try {
        this.masterGain.disconnect();
      } catch {
        // Ignore disconnect errors on teardown
      }
      this.masterGain = null;
    }

    if (this.ctx) {
      const ctxToClose = this.ctx;
      this.ctx = null;
      void ctxToClose.close().catch(() => {});
    }
  }

  private postWellOff(): void {
    this.wellTensionActive = false;
    if (!this.workletNode) return;
    this.workletNode.port.postMessage({
      type: 'WELL',
      active: false,
      charge: 0,
      pan: 0,
    });
  }

  private clearCascadeTimers(): void {
    for (let i = 0; i < this.cascadeTimers.length; i++) {
      window.clearTimeout(this.cascadeTimers[i]);
    }
    this.cascadeTimers.length = 0;
  }

  private rampMasterGain(unmute: boolean): void {
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const param = this.masterGain.gain;
    param.cancelScheduledValues(now);
    param.setValueAtTime(param.value, now);
    param.setTargetAtTime(
      unmute ? MASTER_ACTIVE_GAIN : 0.0,
      now,
      unmute ? 0.045 : 0.035
    );
  }

  private pushAlcoveState(): void {
    if (!this.workletNode) return;
    const alcove = ALCOVES[this.activeAlcoveIndex] ?? ALCOVES[0];
    this.workletNode.port.postMessage({
      type: 'STATE',
      scrollVelocity: this.lastScrollVelocity,
      chordHz: alcove.chordHz,
    });
  }

  private postChime(
    freq: number,
    pan: number,
    gain: number,
    isGlass: boolean
  ): void {
    if (!this.workletNode) return;
    this.workletNode.port.postMessage({
      type: 'CHIME',
      freq,
      pan,
      gain,
      isGlass,
    });
  }

  private buildHarmonicScale(
    alcoveIndex: number,
    crystallineRegister: boolean
  ): number[] {
    const alcove = ALCOVES[alcoveIndex] ?? ALCOVES[0];
    const [f0, f1, f2, f3] = alcove.chordHz;

    if (crystallineRegister) {
      // Upper harmonic & pentatonic octaves for borosilicate glass chimes
      return [
        f2 * 2.0,
        f3 * 1.5,
        f0 * 4.0,
        f1 * 3.0,
        f3 * 2.0,
        f2 * 4.0,
        f1 * 6.0,
        f3 * 4.0,
      ];
    }

    // Warmer resonant bell register for mirror-chrome polyhedra
    return [
      f0 * 2.0,
      f1 * 2.0,
      f2 * 2.0,
      f3 * 1.5,
      f3 * 2.0,
      f2 * 3.0,
      f1 * 4.0,
      f3 * 3.0,
    ];
  }

  private quantizePitch(energy: number, isGlass: boolean): number {
    const scale = this.buildHarmonicScale(this.activeAlcoveIndex, isGlass);
    this.shardVoiceCursor = (this.shardVoiceCursor + 1) % scale.length;

    // Higher impact energy reaches higher into the alcove's harmonic series
    const energyBand = Math.floor(
      clamp(energy, 0, 0.999) * (scale.length - 2)
    );
    const offset = this.shardVoiceCursor % 3;
    const idx = Math.min(scale.length - 1, energyBand + offset);

    // Subtle +-1.8 cent organic detune prevents phase comb-filtering on dense clusters
    const microVariance = 1 + (Math.random() - 0.5) * 0.0021;
    return scale[idx] * microVariance;
  }
}

export default AudioEngine;
