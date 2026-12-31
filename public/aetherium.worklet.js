/**
 * AETHERIUM — Spatial Modal AudioWorklet Processor
 * Pure zero-dependency audio-rate synthesizer:
 * 1) 4-voice Scroll-Velocity Harmonic Resonator routed through a zero-delay Cytomic TPT SVF
 * 2) 12-voice Polyphonic Tactile Borosilicate Glass & Mirror Chrome Modal Chimes
 * 3) Soft tanh master limiter + ~30Hz RMS energy telemetry for 3D Acoustic Vault pulsing
 */

const TWO_PI = Math.PI * 2;
const VOICE_COUNT = 12;

const GLASS_RATIOS = [1.0, 2.756, 5.404];
const GLASS_WEIGHTS = [0.62, 0.25, 0.13];

const CHROME_RATIOS = [1.0, 2.0, 3.01];
const CHROME_WEIGHTS = [0.58, 0.27, 0.15];

const RESONATOR_WEIGHTS = [0.34, 0.28, 0.22, 0.16];
const RESONATOR_STEREO_OFFSET = [0.07, 0.18, 0.29, 0.41];
const RESONATOR_DETUNE = [0.0014, 0.0019, 0.0024, 0.0029];

function clamp(val, min, max) {
  if (!Number.isFinite(val)) return min;
  return val < min ? min : val > max ? max : val;
}

class AetheriumProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    const sr = Number.isFinite(sampleRate) && sampleRate > 8000 ? sampleRate : 48000;
    this.sr = sr;
    this.invSr = 1 / sr;
    this.nyquistGuard = 0.42 * sr;

    // Layer 1: 4-voice Scroll-Velocity Harmonic Resonator
    this.targetChordHz = [110.0, 164.81, 220.0, 329.63];
    this.currentChordHz = [110.0, 164.81, 220.0, 329.63];
    this.oscPhaseL = [0.0, 0.23, 0.47, 0.71];
    this.oscPhaseR = [0.07, 0.41, 0.76, 0.12];
    this.lfoPhase = [0.0, 0.25, 0.5, 0.75];

    this.targetScrollVel = 0.0;
    this.smoothScrollVel = 0.0;

    // One-pole smoothing coefficients
    this.freqGlideCoeff = 1 - Math.exp(-1 / (0.18 * sr));
    this.velAttackCoeff = 1 - Math.exp(-1 / (0.045 * sr));
    this.velReleaseCoeff = 1 - Math.exp(-1 / (0.22 * sr));

    // Cytomic TPT SVF states (stereo)
    this.ic1eqL = 0.0;
    this.ic2eqL = 0.0;
    this.ic1eqR = 0.0;
    this.ic2eqR = 0.0;

    // Layer 2: 12-voice polyphonic modal chime pool
    this.attackSamples = Math.max(1, Math.round(0.003 * sr));
    this.voices = new Array(VOICE_COUNT);
    for (let i = 0; i < VOICE_COUNT; i++) {
      this.voices[i] = {
        active: false,
        isGlass: true,
        age: 0,
        attackPos: 0,
        gain: 0.0,
        panL: 0.7071,
        panR: 0.7071,
        p0: 0.0,
        p1: 0.0,
        p2: 0.0,
        inc0: 0.0,
        inc1: 0.0,
        inc2: 0.0,
        w0: 0.0,
        w1: 0.0,
        w2: 0.0,
        env0: 0.0,
        env1: 0.0,
        env2: 0.0,
        dec0: 0.9999,
        dec1: 0.9998,
        dec2: 0.9997,
        shimmerPhase: 0.0,
        shimmerInc: 4.2 / sr,
      };
    }

    // Layer 3: Gravity Well rising harmonic tension pair
    this.wellActive = false;
    this.wellTargetEnv = 0.0;
    this.wellEnv = 0.0;
    this.wellTargetCharge = 0.0;
    this.wellCharge = 0.0;
    this.wellTargetPan = 0.0;
    this.wellPan = 0.0;
    this.wellPhaseA = 0.0;
    this.wellPhaseB = 0.31;
    this.wellPhaseC = 0.57;
    this.wellShimmerPhase = 0.0;
    this.wellAttackCoeff = 1 - Math.exp(-1 / (0.06 * sr));
    this.wellReleaseCoeff = 1 - Math.exp(-1 / (0.08 * sr));
    this.wellChargeCoeff = 1 - Math.exp(-1 / (0.05 * sr));
    this.wellPanCoeff = 1 - Math.exp(-1 / (0.04 * sr));

    // Telemetry accumulator (~30Hz at 44.1-48kHz)
    this.rmsAccum = 0.0;
    this.rmsCount = 0;
    this.rmsReportInterval = 1500;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;

      if (msg.type === 'STATE') {
        if (Number.isFinite(msg.scrollVelocity)) {
          this.targetScrollVel = clamp(Math.abs(msg.scrollVelocity), 0.0, 1.0);
        }
        if (Array.isArray(msg.chordHz) && msg.chordHz.length >= 4) {
          for (let i = 0; i < 4; i++) {
            const hz = msg.chordHz[i];
            if (Number.isFinite(hz)) {
              this.targetChordHz[i] = clamp(hz, 40.0, this.nyquistGuard);
            }
          }
        }
      } else if (msg.type === 'CHIME') {
        this.triggerChime(msg);
      } else if (msg.type === 'WELL') {
        const active = Boolean(msg.active);
        const charge = clamp(msg.charge, 0.0, 1.0);
        this.wellActive = active;
        this.wellTargetCharge = active ? charge : this.wellTargetCharge;
        this.wellTargetEnv = active ? 0.03 + 0.11 * charge : 0.0;
        if (Number.isFinite(msg.pan)) {
          this.wellTargetPan = clamp(msg.pan, -1.0, 1.0);
        }
      }
    };
  }

  triggerChime(msg) {
    const baseFreq = clamp(msg.freq, 55.0, this.nyquistGuard);
    const pan = clamp(msg.pan, -1.0, 1.0);
    const gain = clamp(msg.gain, 0.005, 0.45);
    const isGlass = Boolean(msg.isGlass);

    // Select an inactive voice, or steal the quietest / oldest active voice
    let chosen = null;
    let lowestScore = Infinity;

    for (let i = 0; i < VOICE_COUNT; i++) {
      const v = this.voices[i];
      if (!v.active) {
        chosen = v;
        break;
      }
      const level = v.gain * (v.env0 + 0.35 * v.env1 + 0.15 * v.env2);
      const score = level - v.age * 1e-9;
      if (score < lowestScore) {
        lowestScore = score;
        chosen = v;
      }
    }

    if (!chosen) chosen = this.voices[0];

    const wasActive = chosen.active;
    const ratios = isGlass ? GLASS_RATIOS : CHROME_RATIOS;
    const weights = isGlass ? GLASS_WEIGHTS : CHROME_WEIGHTS;

    // Constant-power stereo pan
    const panAngle = (pan + 1.0) * 0.25 * Math.PI;
    chosen.panL = Math.cos(panAngle);
    chosen.panR = Math.sin(panAngle);

    // Nyquist-safe clamped partial frequencies
    const rawF0 = baseFreq * ratios[0];
    const rawF1 = baseFreq * ratios[1];
    const rawF2 = baseFreq * ratios[2];

    const f0 = Math.min(this.nyquistGuard, rawF0);
    const f1 = Math.min(this.nyquistGuard, rawF1);
    const f2 = Math.min(this.nyquistGuard, rawF2);

    chosen.inc0 = f0 * this.invSr;
    chosen.inc1 = f1 * this.invSr;
    chosen.inc2 = f2 * this.invSr;

    // Gently taper partial weight if raw overtone exceeded Nyquist guard
    chosen.w0 = weights[0];
    chosen.w1 = rawF1 <= this.nyquistGuard ? weights[1] : weights[1] * 0.25;
    chosen.w2 = rawF2 <= this.nyquistGuard ? weights[2] : weights[2] * 0.1;

    // Exponential decay constants (~1.1s for glass, ~1.4s for chrome)
    const decayTime = isGlass ? 1.1 : 1.4;
    chosen.dec0 = Math.exp(-5.6 / (decayTime * this.sr));
    chosen.dec1 = Math.exp(-5.6 / (decayTime * 0.68 * this.sr));
    chosen.dec2 = Math.exp(-5.6 / (decayTime * 0.44 * this.sr));

    if (!wasActive) {
      chosen.p0 = 0.0;
      chosen.p1 = 0.0;
      chosen.p2 = 0.0;
      chosen.shimmerPhase = 0.0;
    }

    chosen.active = true;
    chosen.isGlass = isGlass;
    chosen.age = 0;
    chosen.attackPos = 0;
    chosen.gain = gain;
    chosen.env0 = 1.0;
    chosen.env1 = 1.0;
    chosen.env2 = 1.0;
    chosen.shimmerInc = (isGlass ? 5.4 : 2.6) * this.invSr;
  }

  resetFilterIfUnstable() {
    if (
      !Number.isFinite(this.ic1eqL) ||
      !Number.isFinite(this.ic2eqL) ||
      !Number.isFinite(this.ic1eqR) ||
      !Number.isFinite(this.ic2eqR)
    ) {
      this.ic1eqL = 0.0;
      this.ic2eqL = 0.0;
      this.ic1eqR = 0.0;
      this.ic2eqR = 0.0;
    } else {
      this.ic1eqL = clamp(this.ic1eqL, -8.0, 8.0);
      this.ic2eqL = clamp(this.ic2eqL, -8.0, 8.0);
      this.ic1eqR = clamp(this.ic1eqR, -8.0, 8.0);
      this.ic2eqR = clamp(this.ic2eqR, -8.0, 8.0);
    }
  }

  process(_inputs, outputs) {
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const outChL = output[0];
    const outChR = output.length > 1 ? output[1] : null;
    const frames = outChL.length;

    const invSr = this.invSr;
    const attackLen = this.attackSamples;
    const k = 0.76; // Cytomic SVF damping (Q ~ 1.32)

    this.resetFilterIfUnstable();

    for (let s = 0; s < frames; s++) {
      // Smooth scroll velocity envelope
      const velCoeff =
        this.targetScrollVel > this.smoothScrollVel
          ? this.velAttackCoeff
          : this.velReleaseCoeff;
      this.smoothScrollVel +=
        (this.targetScrollVel - this.smoothScrollVel) * velCoeff;
      const vel = clamp(this.smoothScrollVel, 0.0, 1.0);

      // Layer 1: 4-voice modal resonator (detuned sine + triangle partials)
      let resRawL = 0.0;
      let resRawR = 0.0;

      for (let i = 0; i < 4; i++) {
        this.currentChordHz[i] +=
          (this.targetChordHz[i] - this.currentChordHz[i]) *
          this.freqGlideCoeff;
        const baseHz = this.currentChordHz[i];

        // Subtle organic drift LFO
        let lp = this.lfoPhase[i] + (0.06 + i * 0.027) * invSr;
        if (lp >= 1.0) lp -= 1.0;
        this.lfoPhase[i] = lp;
        const drift = 1.0 + 0.0008 * Math.sin(TWO_PI * lp);

        const detune = RESONATOR_DETUNE[i];
        const freqL = Math.min(this.nyquistGuard, baseHz * drift * (1.0 - detune));
        const freqR = Math.min(this.nyquistGuard, baseHz * drift * (1.0 + detune));

        let pL = this.oscPhaseL[i] + freqL * invSr;
        if (pL >= 1.0) pL -= Math.floor(pL);
        this.oscPhaseL[i] = pL;

        let pR = this.oscPhaseR[i] + freqR * invSr;
        if (pR >= 1.0) pR -= Math.floor(pR);
        this.oscPhaseR[i] = pR;

        // Stereo phase-offset triangle + pure sine core
        let triPhaseR = pR + RESONATOR_STEREO_OFFSET[i];
        if (triPhaseR >= 1.0) triPhaseR -= 1.0;

        const sineL = Math.sin(TWO_PI * pL);
        const sineR = Math.sin(TWO_PI * pR);
        const triL = 1.0 - 4.0 * Math.abs(pL - 0.5);
        const triR = 1.0 - 4.0 * Math.abs(triPhaseR - 0.5);

        const weight = RESONATOR_WEIGHTS[i];
        resRawL += weight * (0.64 * sineL + 0.36 * triL);
        resRawR += weight * (0.64 * sineR + 0.36 * triR);
      }

      // Cytomic zero-delay State-Variable Low-Pass Filter (130 Hz -> 2,100 Hz)
      const cutoff = clamp(
        130.0 + (2100.0 - 130.0) * Math.pow(vel, 0.85),
        60.0,
        this.nyquistGuard
      );
      const g = Math.tan(Math.PI * cutoff * invSr);
      const a1 = 1.0 / (1.0 + g * (g + k));
      const a2 = g * a1;
      const a3 = g * a2;

      const v3L = resRawL - this.ic2eqL;
      const v1L = a1 * this.ic1eqL + a2 * v3L;
      const v2L = this.ic2eqL + a2 * this.ic1eqL + a3 * v3L;
      this.ic1eqL = 2.0 * v1L - this.ic1eqL;
      this.ic2eqL = 2.0 * v2L - this.ic2eqL;

      const v3R = resRawR - this.ic2eqR;
      const v1R = a1 * this.ic1eqR + a2 * v3R;
      const v2R = this.ic2eqR + a2 * this.ic1eqR + a3 * v3R;
      this.ic1eqR = 2.0 * v1R - this.ic1eqR;
      this.ic2eqR = 2.0 * v2R - this.ic2eqR;

      // Room floor 0.022 swelling gently up to 0.16 during fast flythroughs
      const resAmp = 0.022 + (0.16 - 0.022) * vel;
      let mixL = v2L * resAmp;
      let mixR = v2R * resAmp;

      // Layer 3: Gravity Well rising harmonic tension (clickless attack/release)
      const wellCoeff =
        this.wellTargetEnv > this.wellEnv
          ? this.wellAttackCoeff
          : this.wellReleaseCoeff;
      this.wellEnv += (this.wellTargetEnv - this.wellEnv) * wellCoeff;
      if (this.wellEnv < 1e-6 && this.wellTargetEnv === 0.0) {
        this.wellEnv = 0.0;
      }

      if (this.wellEnv > 0.0) {
        this.wellCharge +=
          (this.wellTargetCharge - this.wellCharge) * this.wellChargeCoeff;
        this.wellPan += (this.wellTargetPan - this.wellPan) * this.wellPanCoeff;

        // Pitch glides up a full octave as the vortex tightens
        const pitchMul = 1.0 + clamp(this.wellCharge, 0.0, 1.0);
        const baseA = this.currentChordHz[1] * 2.0 * pitchMul;
        const baseB = this.currentChordHz[2] * 2.0 * pitchMul;
        const baseC = baseA * 1.5;

        // 5..11Hz stereo phase shimmer accelerating with charge
        const shimmerHz = 5.0 + 6.0 * this.wellCharge;
        this.wellShimmerPhase += shimmerHz * invSr;
        if (this.wellShimmerPhase >= 1.0) this.wellShimmerPhase -= 1.0;
        const shimmer = Math.sin(TWO_PI * this.wellShimmerPhase);

        this.wellPhaseA += Math.min(this.nyquistGuard, baseA) * invSr;
        if (this.wellPhaseA >= 1.0) this.wellPhaseA -= Math.floor(this.wellPhaseA);
        this.wellPhaseB += Math.min(this.nyquistGuard, baseB) * invSr;
        if (this.wellPhaseB >= 1.0) this.wellPhaseB -= Math.floor(this.wellPhaseB);
        this.wellPhaseC += Math.min(this.nyquistGuard, baseC) * invSr;
        if (this.wellPhaseC >= 1.0) this.wellPhaseC -= Math.floor(this.wellPhaseC);

        const toneA = Math.sin(TWO_PI * this.wellPhaseA);
        const toneB = Math.sin(TWO_PI * this.wellPhaseB);
        const toneC = Math.sin(TWO_PI * this.wellPhaseC);
        const tension =
          (0.52 * toneA + 0.33 * toneB + 0.15 * toneC * this.wellCharge) *
          this.wellEnv;

        const wellPanAngle = (this.wellPan + 1.0) * 0.25 * Math.PI;
        const wPanL = Math.cos(wellPanAngle);
        const wPanR = Math.sin(wellPanAngle);
        mixL += tension * wPanL * (1.0 + 0.14 * shimmer);
        mixR += tension * wPanR * (1.0 - 0.14 * shimmer);
      }

      // Layer 2: 12-voice Polyphonic Glass & Chrome Modal Chimes
      for (let i = 0; i < VOICE_COUNT; i++) {
        const v = this.voices[i];
        if (!v.active) continue;

        v.age++;

        // Clickless 3ms raised-cosine attack ramp
        let attackEnv = 1.0;
        if (v.attackPos < attackLen) {
          v.attackPos++;
          attackEnv =
            0.5 * (1.0 - Math.cos(Math.PI * (v.attackPos / attackLen)));
        }

        v.p0 += v.inc0;
        if (v.p0 >= 1.0) v.p0 -= Math.floor(v.p0);
        v.p1 += v.inc1;
        if (v.p1 >= 1.0) v.p1 -= Math.floor(v.p1);
        v.p2 += v.inc2;
        if (v.p2 >= 1.0) v.p2 -= Math.floor(v.p2);

        v.shimmerPhase += v.shimmerInc;
        if (v.shimmerPhase >= 1.0) v.shimmerPhase -= 1.0;
        const shimmer = v.isGlass
          ? 1.0 + 0.09 * Math.sin(TWO_PI * v.shimmerPhase)
          : 1.0 + 0.04 * Math.sin(TWO_PI * v.shimmerPhase);

        const partialSum =
          v.w0 * v.env0 * Math.sin(TWO_PI * v.p0) +
          v.w1 * v.env1 * shimmer * Math.sin(TWO_PI * v.p1) +
          v.w2 * v.env2 * Math.sin(TWO_PI * v.p2);

        const sample = partialSum * v.gain * attackEnv;
        mixL += sample * v.panL;
        mixR += sample * v.panR;

        v.env0 *= v.dec0;
        v.env1 *= v.dec1;
        v.env2 *= v.dec2;

        if (v.env0 < 0.00012 && v.attackPos >= attackLen) {
          v.active = false;
        }
      }

      // Soft tanh master limiter
      const limitedL = Number.isFinite(mixL) ? Math.tanh(mixL) : 0.0;
      const limitedR = Number.isFinite(mixR) ? Math.tanh(mixR) : 0.0;

      if (outChR) {
        outChL[s] = limitedL;
        outChR[s] = limitedR;
      } else {
        outChL[s] = 0.5 * (limitedL + limitedR);
      }

      // RMS energy accumulation
      this.rmsAccum += 0.5 * (limitedL * limitedL + limitedR * limitedR);
      this.rmsCount++;

      if (this.rmsCount >= this.rmsReportInterval) {
        const rms = Math.sqrt(this.rmsAccum / this.rmsCount);
        this.port.postMessage({
          type: 'LEVEL',
          rms: Number.isFinite(rms) ? rms : 0.0,
        });
        this.rmsAccum = 0.0;
        this.rmsCount = 0;
      }
    }

    this.resetFilterIfUnstable();
    return true;
  }
}

registerProcessor('aetherium-processor', AetheriumProcessor);
