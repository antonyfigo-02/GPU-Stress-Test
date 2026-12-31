import * as THREE from 'three/webgpu';
import {
  Fn,
  uniform,
  uniformTexture,
  uv,
  vec2,
  vec4,
  float,
  mix,
  smoothstep,
  clamp,
  sin,
  cos,
  dot,
  length,
  max,
  pow,
  abs,
  exp,
} from 'three/tsl';
import { VISCOSITY_PRESETS } from '../../data/alcoves';
import type { ViscosityPreset } from '../../types/engine';

const FLUID_RES = 256;

/**
 * Pure TSL GPU ping-pong interactive fluid velocity & spectral wake solver.
 *
 * Packing in a single `256x256` `RGBA` `HalfFloatType` RenderTarget pair:
 * - `.rg`: signed 2D fluid velocity `(vx, vy)` in screen/render-target UV space
 *          (`(0, 0)` top-left -> `(1, 1)` bottom-right, native negative/positive floats)
 * - `.b`:  spectral wake intensity (`0 .. 2.2`)
 * - `.a`:  spectral hue/phase mix (`0 .. 1`, shifting with pointer angle & speed)
 */
export class FluidSimulation {
  private rtA: THREE.RenderTarget | null = null;
  private rtB: THREE.RenderTarget | null = null;
  private placeholderTex: THREE.DataTexture;

  private material: THREE.NodeMaterial | null = null;
  private quad: THREE.QuadMesh | null = null;
  private uPrevTex = uniformTexture();

  // TSL solver uniforms
  private readonly uTexelSize = uniform(1.0 / FLUID_RES);
  private readonly uDt = uniform(1.0 / 60.0);
  private readonly uTime = uniform(0.0);
  private readonly uAspect = uniform(16.0 / 9.0);

  private readonly uVelocityDissipation = uniform(
    VISCOSITY_PRESETS.silica.velocityDissipation
  );
  private readonly uDyeDissipation = uniform(
    VISCOSITY_PRESETS.silica.dyeDissipation
  );
  private readonly uSplatRadius = uniform(VISCOSITY_PRESETS.silica.splatRadius);
  private readonly uForceMultiplier = uniform(
    VISCOSITY_PRESETS.silica.forceMultiplier
  );
  private readonly uCurlStrength = uniform(
    VISCOSITY_PRESETS.silica.curlStrength
  );
  private readonly uViscosityDiffusion = uniform(0.15);

  private readonly uPointerUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uPrevPointerUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uPointerDelta = uniform(new THREE.Vector2(0, 0));
  private readonly uSplatActive = uniform(0.0);
  private readonly uSplatPhase = uniform(0.35);
  private readonly uScrollImpulse = uniform(0.0);

  // Tactile Gravity Well & Sling Jet solver uniforms (top-left screenUV space)
  private readonly uWellUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uWellActive = uniform(0.0);
  private readonly uWellCharge = uniform(0.0);
  private readonly uSlingUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uSlingVel = uniform(new THREE.Vector2(0, 0));
  private readonly uSlingActive = uniform(0.0);
  private readonly uSlingCharge = uniform(0.0);

  // CPU pointer tracking state (in render-target UV space: (0,0) top-left -> (1,1) bottom-right)
  private hasPointer = false;
  private lastRtX = 0.5;
  private lastRtY = 0.5;
  private pendingStartX = 0.5;
  private pendingStartY = 0.5;
  private pendingEndX = 0.5;
  private pendingEndY = 0.5;
  private pendingDx = 0;
  private pendingDy = 0;
  private pendingMoved = false;
  private phaseAccumulator = 0.25;
  private elapsedTime = 0;
  private needsInitialClear = true;

  // CPU Gravity Well & 2-frame Sling Jet state
  private wellIsActive = false;
  private wellTargetCharge = 0;
  private wellSmoothedActive = 0;
  private wellSmoothedCharge = 0;
  private slingFramesRemaining = 0;
  private slingPendingCharge = 0;
  private readonly slingPendingUV = new THREE.Vector2(0.5, 0.5);
  private readonly slingPendingVel = new THREE.Vector2(0, 0);

  constructor(initialPreset: ViscosityPreset = VISCOSITY_PRESETS.silica) {
    this.placeholderTex = this.createPlaceholderTexture();
    this.uPrevTex.value = this.placeholderTex;
    this.setViscosityPreset(initialPreset);
  }

  /**
   * Allocates (or re-allocates after a WebGPU <-> WebGL 2 hot-swap) the
   * HalfFloat ping-pong RenderTargets and TSL solver QuadMesh.
   */
  initTargets(): void {
    this.disposeTargets();

    this.placeholderTex = this.createPlaceholderTexture();
    this.rtA = this.createFluidTarget();
    this.rtB = this.createFluidTarget();
    this.uPrevTex = uniformTexture(this.placeholderTex);

    this.buildSolverMaterial();
    this.needsInitialClear = true;
  }

  /**
   * Disposes GPU RenderTargets and TSL solver material prior to renderer
   * teardown or backend hot-swap.
   */
  disposeTargets(): void {
    this.rtA?.dispose();
    this.rtB?.dispose();
    this.rtA = null;
    this.rtB = null;

    if (this.material) {
      this.material.dispose();
      this.material = null;
    }
    this.quad = null;

    this.placeholderTex?.dispose();
  }

  setAspect(width: number, height: number): void {
    if (width > 0 && height > 0) {
      this.uAspect.value = width / height;
    }
  }

  setViscosityPreset(preset: ViscosityPreset): void {
    this.uVelocityDissipation.value = preset.velocityDissipation;
    this.uDyeDissipation.value = preset.dyeDissipation;
    this.uSplatRadius.value = preset.splatRadius;
    this.uForceMultiplier.value = preset.forceMultiplier;
    this.uCurlStrength.value = preset.curlStrength;

    // Higher viscosity (lower velocityDissipation) diffuses velocity more strongly across neighbors
    const diffusion = THREE.MathUtils.clamp(
      (1.0 - preset.velocityDissipation) * 3.4,
      0.06,
      0.28
    );
    this.uViscosityDiffusion.value = diffusion;
  }

  /**
   * Records normalized pointer coordinates (`normX = clientX / width`,
   * `normY = 1.0 - clientY / height`) and converts into render-target UV space
   * (`(0, 0)` top-left, `(1, 1)` bottom-right) matching `QuadMesh` `uv()` and `screenUV`.
   */
  onPointerMove(normX: number, normY: number): void {
    const rtX = THREE.MathUtils.clamp(normX, 0, 1);
    const rtY = THREE.MathUtils.clamp(1.0 - normY, 0, 1);

    if (!this.hasPointer) {
      this.hasPointer = true;
      this.lastRtX = rtX;
      this.lastRtY = rtY;
      this.pendingStartX = rtX;
      this.pendingStartY = rtY;
      this.pendingEndX = rtX;
      this.pendingEndY = rtY;
      return;
    }

    const dx = rtX - this.lastRtX;
    const dy = rtY - this.lastRtY;
    const dist = Math.hypot(dx, dy);

    if (dist > 0.00015) {
      if (!this.pendingMoved) {
        this.pendingStartX = this.lastRtX;
        this.pendingStartY = this.lastRtY;
      }
      this.pendingEndX = rtX;
      this.pendingEndY = rtY;
      this.pendingDx += dx;
      this.pendingDy += dy;
      this.pendingMoved = true;

      // Smoothly modulate spectral hue phase from stroke angle + speed
      const anglePhase = (Math.atan2(dy, dx) + Math.PI) / (Math.PI * 2);
      this.phaseAccumulator =
        this.phaseAccumulator * 0.72 +
        ((anglePhase + this.elapsedTime * 0.08) % 1.0) * 0.28;
    }

    this.lastRtX = rtX;
    this.lastRtY = rtY;
  }

  /**
   * Couples the Tactile Gravity Well into the 256x256 TSL fluid solver.
   * `screenUVTopLeft` uses `(0, 0)` top-left -> `(1, 1)` bottom-right.
   */
  setGravityWell(
    active: boolean,
    screenUVTopLeft: [number, number],
    charge: number
  ): void {
    this.wellIsActive = active;
    if (active) {
      this.uWellUV.value.set(
        THREE.MathUtils.clamp(screenUVTopLeft[0], 0, 1),
        THREE.MathUtils.clamp(screenUVTopLeft[1], 0, 1)
      );
      this.wellTargetCharge = THREE.MathUtils.clamp(charge, 0, 1);
      this.wellSmoothedActive = Math.max(this.wellSmoothedActive, 0.35);
    } else {
      this.wellTargetCharge = 0;
    }
  }

  /**
   * Triggers a 2-frame directional burst jet + radial spectral dye ring at
   * `screenUVTopLeft` propelled along `screenVelDelta`.
   */
  triggerSlingJet(
    screenUVTopLeft: [number, number],
    screenVelDelta: [number, number],
    charge: number
  ): void {
    const clampedCharge = THREE.MathUtils.clamp(charge, 0, 1);
    const u = THREE.MathUtils.clamp(screenUVTopLeft[0], 0, 1);
    const v = THREE.MathUtils.clamp(screenUVTopLeft[1], 0, 1);

    const rawDx = screenVelDelta[0];
    const rawDy = screenVelDelta[1];
    const rawMag = Math.hypot(rawDx, rawDy);

    let jetVx = 0;
    let jetVy = 0;
    if (rawMag > 0.0004) {
      const dirX = rawDx / rawMag;
      const dirY = rawDy / rawMag;
      // Gracefully normalize either screen-UV delta/vel or CSS pixel delta
      const normalizedSpeed =
        rawMag > 3.5
          ? Math.min(1.35, 0.45 + (rawMag / 180) * 0.9)
          : THREE.MathUtils.clamp(rawMag * 7.5, 0.38, 1.35);
      const chargeBoost = 0.75 + clampedCharge * 0.85;
      jetVx = dirX * normalizedSpeed * chargeBoost;
      jetVy = dirY * normalizedSpeed * chargeBoost;
    }

    this.slingPendingUV.set(u, v);
    this.slingPendingVel.set(jetVx, jetVy);
    this.slingPendingCharge = clampedCharge;
    this.slingFramesRemaining = 2;
  }

  /**
   * Executes one single-pass GPU TSL ping-pong step into `rtB`, then swaps `rtA <-> rtB`.
   */
  step(
    renderer: THREE.WebGPURenderer,
    dt: number,
    scrollVelocity: number
  ): void {
    if (!this.rtA || !this.rtB || !this.quad || !this.material) {
      return;
    }

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;

    if (this.needsInitialClear) {
      const prevClearColor = new THREE.Color();
      renderer.getClearColor(prevClearColor);
      const prevClearAlpha = renderer.getClearAlpha();

      renderer.setClearColor(0x000000, 0.5);
      renderer.setRenderTarget(this.rtA);
      renderer.clear(true, false, false);
      renderer.setRenderTarget(this.rtB);
      renderer.clear(true, false, false);

      renderer.setClearColor(prevClearColor, prevClearAlpha);
      this.needsInitialClear = false;
    }

    const safeDt = THREE.MathUtils.clamp(dt, 1 / 240, 0.05);
    this.elapsedTime += safeDt;

    this.uDt.value = safeDt;
    this.uTime.value = this.elapsedTime;

    if (this.pendingMoved) {
      const clampedDx = THREE.MathUtils.clamp(this.pendingDx, -0.18, 0.18);
      const clampedDy = THREE.MathUtils.clamp(this.pendingDy, -0.18, 0.18);

      this.uPrevPointerUV.value.set(this.pendingStartX, this.pendingStartY);
      this.uPointerUV.value.set(this.pendingEndX, this.pendingEndY);
      this.uPointerDelta.value.set(clampedDx * 14.5, clampedDy * 14.5);
      this.uSplatActive.value = 1.0;
      this.uSplatPhase.value = THREE.MathUtils.clamp(
        this.phaseAccumulator,
        0.02,
        0.98
      );

      this.pendingDx = 0;
      this.pendingDy = 0;
      this.pendingMoved = false;
      this.pendingStartX = this.lastRtX;
      this.pendingStartY = this.lastRtY;
    } else {
      this.uSplatActive.value = 0.0;
      this.uPointerDelta.value.set(0, 0);
    }

    // Gentle central ripple during brisk scroll flythroughs between chambers
    const absScrollVel = Math.abs(scrollVelocity);
    this.uScrollImpulse.value = THREE.MathUtils.clamp(
      (absScrollVel - 0.06) * 0.65,
      0,
      0.55
    );

    // Smooth Gravity Well vortex engagement & dissipation
    if (this.wellIsActive) {
      const ramp = 1 - Math.exp(-20 * safeDt);
      this.wellSmoothedActive = THREE.MathUtils.lerp(
        this.wellSmoothedActive,
        1.0,
        ramp
      );
      this.wellSmoothedCharge = THREE.MathUtils.lerp(
        this.wellSmoothedCharge,
        this.wellTargetCharge,
        ramp
      );
    } else if (this.wellSmoothedActive > 0) {
      const decay = 1 - Math.exp(-14 * safeDt);
      this.wellSmoothedActive = THREE.MathUtils.lerp(
        this.wellSmoothedActive,
        0.0,
        decay
      );
      this.wellSmoothedCharge = THREE.MathUtils.lerp(
        this.wellSmoothedCharge,
        0.0,
        decay
      );
      if (this.wellSmoothedActive < 0.002) {
        this.wellSmoothedActive = 0;
        this.wellSmoothedCharge = 0;
      }
    }
    this.uWellActive.value = this.wellSmoothedActive;
    this.uWellCharge.value = this.wellSmoothedCharge;

    // 2-frame Gravity Sling burst jet & radial dye ring injection
    if (this.slingFramesRemaining > 0) {
      const frameGain = this.slingFramesRemaining === 2 ? 1.0 : 0.65;
      this.uSlingUV.value.copy(this.slingPendingUV);
      this.uSlingVel.value.copy(this.slingPendingVel);
      this.uSlingCharge.value = this.slingPendingCharge;
      this.uSlingActive.value = frameGain;
      this.slingFramesRemaining -= 1;
    } else {
      this.uSlingActive.value = 0.0;
    }

    this.uPrevTex.value = this.rtA.texture;

    renderer.autoClear = false;
    renderer.setRenderTarget(this.rtB);
    this.quad.render(renderer);

    // Swap ping-pong targets so rtA always holds the freshest fluid state
    const temp = this.rtA;
    this.rtA = this.rtB;
    this.rtB = temp;

    renderer.setRenderTarget(prevTarget);
    renderer.autoClear = prevAutoClear;
  }

  getCurrentTexture(): THREE.Texture {
    return this.rtA ? this.rtA.texture : this.placeholderTex;
  }

  private createFluidTarget(): THREE.RenderTarget {
    return new THREE.RenderTarget(FLUID_RES, FLUID_RES, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
      depthBuffer: false,
      stencilBuffer: false,
      generateMipmaps: false,
    });
  }

  private createPlaceholderTexture(): THREE.DataTexture {
    const data = new Uint8Array([0, 0, 0, 128]);
    const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    tex.needsUpdate = true;
    return tex;
  }

  private buildSolverMaterial(): void {
    const prevTex = this.uPrevTex;
    const texel = this.uTexelSize;
    const dt = this.uDt;
    const time = this.uTime;
    const aspect = this.uAspect;

    const velDiss = this.uVelocityDissipation;
    const dyeDiss = this.uDyeDissipation;
    const splatRadius = this.uSplatRadius;
    const forceMult = this.uForceMultiplier;
    const curlStrength = this.uCurlStrength;
    const viscDiff = this.uViscosityDiffusion;

    const pointerUV = this.uPointerUV;
    const prevPointerUV = this.uPrevPointerUV;
    const pointerDelta = this.uPointerDelta;
    const splatActive = this.uSplatActive;
    const splatPhase = this.uSplatPhase;
    const scrollImpulse = this.uScrollImpulse;

    const wellUV = this.uWellUV;
    const wellActive = this.uWellActive;
    const wellCharge = this.uWellCharge;
    const slingUV = this.uSlingUV;
    const slingVel = this.uSlingVel;
    const slingActive = this.uSlingActive;
    const slingCharge = this.uSlingCharge;

    const fluidStepFn = Fn(() => {
      // QuadMesh uv() has (0,0) at top-left and (1,1) at bottom-right,
      // matching RenderTarget.texture coordinates across both WebGPU & WebGL2.
      const fragUV = uv();

      const uvL = clamp(fragUV.sub(vec2(texel, 0.0)), 0.002, 0.998);
      const uvR = clamp(fragUV.add(vec2(texel, 0.0)), 0.002, 0.998);
      const uvT = clamp(fragUV.sub(vec2(0.0, texel)), 0.002, 0.998);
      const uvB = clamp(fragUV.add(vec2(0.0, texel)), 0.002, 0.998);

      const center = prevTex.sample(fragUV);
      const left = prevTex.sample(uvL);
      const right = prevTex.sample(uvR);
      const top = prevTex.sample(uvT);
      const bottom = prevTex.sample(uvB);

      // 1. Neighbor average for smooth viscous diffusion + pseudo-pressure damping
      const avgNeighborVel = left.xy
        .add(right.xy)
        .add(top.xy)
        .add(bottom.xy)
        .mul(0.25);
      const avgNeighborDye = left.z
        .add(right.z)
        .add(top.z)
        .add(bottom.z)
        .mul(0.25);

      // Divergence approximation (dVx/dx + dVy/dy) to gently relax compressive pile-up
      const divergence = right.x
        .sub(left.x)
        .add(bottom.y.sub(top.y))
        .mul(0.5);

      // Local 2D scalar vorticity / curl (dVy/dx - dVx/dy)
      const curl = right.y.sub(left.y).sub(bottom.x.sub(top.x)).mul(0.5);

      // Tangential swirl direction from neighbor shear gradient
      const vortGrad = vec2(
        abs(bottom.x).sub(abs(top.x)),
        abs(left.y).sub(abs(right.y))
      );
      const vortDir = vortGrad.div(length(vortGrad).add(0.0002));
      const swirlForce = vortDir
        .mul(curl)
        .mul(curlStrength)
        .mul(dt)
        .mul(2.15);

      // 2. Semi-Lagrangian back-trace advection
      const diffusedVel = mix(center.xy, avgNeighborVel, viscDiff);
      const aspectCorrection = vec2(
        float(1.0).div(max(aspect, 0.25)),
        float(1.0)
      );
      const backTraceUV = clamp(
        fragUV.sub(diffusedVel.mul(aspectCorrection).mul(dt).mul(1.25)),
        0.002,
        0.998
      );
      const advected = prevTex.sample(backTraceUV);

      // 3. Apply swirl, viscous coupling, divergence relief, and dissipation
      const divRelief = vec2(right.z.sub(left.z), bottom.z.sub(top.z)).mul(
        divergence.mul(-0.08)
      );
      const nextVelBase = mix(advected.xy, avgNeighborVel, viscDiff.mul(0.55))
        .add(swirlForce)
        .add(divRelief)
        .mul(velDiss);

      const nextDyeBase = mix(advected.z, avgNeighborDye, 0.045).mul(dyeDiss);
      const nextPhaseBase = mix(advected.w, float(0.5), 0.004);

      // 4. Continuous capsule Gaussian splat between prevPointerUV and pointerUV
      const seg = pointerUV.sub(prevPointerUV);
      const toFrag = fragUV.sub(prevPointerUV);
      const segLenSq = dot(seg, seg).add(0.000001);
      const projT = clamp(dot(toFrag, seg).div(segLenSq), 0.0, 1.0);
      const closestPt = prevPointerUV.add(seg.mul(projT));

      const diff = fragUV.sub(closestPt);
      const aspectDiff = vec2(diff.x.mul(aspect), diff.y);
      const distSq = dot(aspectDiff, aspectDiff);
      const gauss = exp(distSq.negate().div(max(splatRadius, 0.0004))).mul(
        splatActive
      );

      const pointerSpeed = length(pointerDelta);
      const wakeEnergyInject = gauss.mul(
        clamp(pointerSpeed.mul(0.52).add(0.28), 0.0, 1.45)
      );
      const velInject = pointerDelta.mul(forceMult).mul(gauss);

      // 5. Ambient central vortex ripple during high-velocity scroll transitions
      const centerOffset = fragUV.sub(vec2(0.5, 0.5));
      const aspectCenter = vec2(centerOffset.x.mul(aspect), centerOffset.y);
      const radius = length(aspectCenter);
      const safeDir = aspectCenter.div(radius.add(0.001));
      const tangentDir = vec2(safeDir.y.negate(), safeDir.x);

      const ringCenter = float(0.18).add(sin(time.mul(1.8)).mul(0.06));
      const ringMask = exp(
        pow(radius.sub(ringCenter), 2.0).negate().div(0.009)
      ).mul(scrollImpulse);

      const scrollStirVel = safeDir
        .mul(0.35)
        .add(tangentDir.mul(cos(time.mul(0.9)).mul(0.65)))
        .mul(ringMask.mul(0.42));
      const scrollStirDye = ringMask.mul(0.28);
      const scrollPhase = sin(time.mul(0.75).add(radius.mul(4.0)))
        .mul(0.5)
        .add(0.5);

      // 6. Tactile Gravity Well: aspect-corrected inward spiral vortex + glowing spectral ring
      const wellOffset = fragUV.sub(wellUV);
      const wellAspect = vec2(wellOffset.x.mul(aspect), wellOffset.y);
      const wellDist = length(wellAspect);
      const wellRadialDir = wellAspect.div(wellDist.add(0.0015));
      const wellTangentDir = vec2(wellRadialDir.y.negate(), wellRadialDir.x);

      const wellVortexRadius = float(0.085).add(wellCharge.mul(0.08));
      const wellCoreSoft = smoothstep(0.004, 0.032, wellDist);
      const wellVortexMask = exp(
        wellDist
          .mul(wellDist)
          .negate()
          .div(wellVortexRadius.mul(wellVortexRadius).mul(1.3))
      )
        .mul(wellCoreSoft)
        .mul(wellActive);

      const dtScale = dt.mul(60.0);
      const swirlGain = float(0.048).add(wellCharge.mul(0.092));
      const pullGain = float(0.018).add(wellCharge.mul(0.034));
      const wellVelInject = wellTangentDir
        .mul(swirlGain)
        .sub(wellRadialDir.mul(pullGain))
        .mul(wellVortexMask)
        .mul(dtScale);

      const wellRingRadius = float(0.038)
        .add(wellCharge.mul(0.046))
        .add(sin(time.mul(5.2)).mul(0.003));
      const wellRingMask = exp(
        pow(wellDist.sub(wellRingRadius), 2.0).negate().div(0.00058)
      )
        .add(exp(wellDist.mul(wellDist).negate().div(0.0024)).mul(0.32))
        .mul(wellActive);

      const wellDyeInject = wellRingMask
        .mul(float(0.035).add(wellCharge.mul(0.072)))
        .mul(dtScale);
      const wellPhase = sin(
        time.mul(2.4).add(wellDist.mul(18.0)).add(wellRadialDir.x.mul(1.7))
      )
        .mul(0.5)
        .add(0.5);

      // 7. Gravity Sling: 1-2 frame directional burst jet + radial spectral dye ring
      const slingOffset = fragUV.sub(slingUV);
      const slingAspect = vec2(slingOffset.x.mul(aspect), slingOffset.y);
      const slingDist = length(slingAspect);
      const slingRadialDir = slingAspect.div(slingDist.add(0.0015));

      const slingCoreMask = exp(
        slingDist
          .mul(slingDist)
          .negate()
          .div(float(0.0038).add(slingCharge.mul(0.0045)))
      ).mul(slingActive);

      const slingRingRadius = float(0.048).add(slingCharge.mul(0.044));
      const slingRingMask = exp(
        pow(slingDist.sub(slingRingRadius), 2.0).negate().div(0.00085)
      ).mul(slingActive);

      const radialBurstAmp = float(0.42).add(slingCharge.mul(0.58));
      const slingVelInject = slingVel
        .mul(forceMult)
        .mul(slingCoreMask)
        .add(slingRadialDir.mul(radialBurstAmp).mul(slingRingMask));

      const slingDyeInject = slingCoreMask
        .mul(float(0.85).add(slingCharge.mul(0.75)))
        .add(slingRingMask.mul(float(0.95).add(slingCharge.mul(0.85))));
      const slingPhase = clamp(float(0.86).sub(slingDist.mul(2.5)), 0.05, 0.95);

      // Smooth boundary damping so velocity never accumulates along viewport edges
      const borderMask = smoothstep(0.0, 0.03, fragUV.x)
        .mul(smoothstep(0.0, 0.03, float(1.0).sub(fragUV.x)))
        .mul(smoothstep(0.0, 0.03, fragUV.y))
        .mul(smoothstep(0.0, 0.03, float(1.0).sub(fragUV.y)));

      const finalVel = clamp(
        nextVelBase
          .add(velInject)
          .add(scrollStirVel)
          .add(wellVelInject)
          .add(slingVelInject)
          .mul(borderMask),
        -1.8,
        1.8
      );
      const finalDye = clamp(
        nextDyeBase
          .add(wakeEnergyInject)
          .add(scrollStirDye)
          .add(wellDyeInject)
          .add(slingDyeInject),
        0.0,
        2.2
      );

      const phaseBlendPointer = clamp(gauss.mul(1.35), 0.0, 1.0);
      const phaseBlendScroll = clamp(ringMask.mul(0.45), 0.0, 1.0);
      const phaseBlendWell = clamp(wellRingMask.mul(0.72), 0.0, 1.0);
      const phaseBlendSling = clamp(
        max(slingCoreMask, slingRingMask),
        0.0,
        1.0
      );

      const phaseWithScroll = mix(nextPhaseBase, scrollPhase, phaseBlendScroll);
      const phaseWithWell = mix(phaseWithScroll, wellPhase, phaseBlendWell);
      const phaseWithPointer = mix(
        phaseWithWell,
        splatPhase,
        phaseBlendPointer
      );
      const finalPhase = clamp(
        mix(phaseWithPointer, slingPhase, phaseBlendSling),
        0.0,
        1.0
      );

      return vec4(finalVel.x, finalVel.y, finalDye, finalPhase);
    });

    const mat = new THREE.NodeMaterial();
    mat.name = 'AetheriumFluidSolver';
    mat.fragmentNode = fluidStepFn();
    mat.depthTest = false;
    mat.depthWrite = false;
    mat.needsUpdate = true;

    this.material = mat;
    this.quad = new THREE.QuadMesh(mat);
  }
}
