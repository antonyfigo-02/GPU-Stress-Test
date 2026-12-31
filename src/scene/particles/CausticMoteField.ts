import * as THREE from 'three/webgpu';
import {
  Fn,
  abs,
  clamp,
  cos,
  dot,
  float,
  fract,
  instanceIndex,
  instancedArray,
  length,
  max,
  mix,
  pow,
  screenUV,
  sin,
  smoothstep,
  uniform,
  uniformTexture,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { LIGHTING_PRESETS } from '../../data/alcoves';
import {
  ATMOSPHERE_COUNTS,
  MAX_ATMOSPHERE_MOTES,
  type AtmosphereDensity,
  type LightingPreset,
} from '../../types/engine';

export interface CausticMoteStepParams {
  renderer: THREE.WebGPURenderer;
  dt: number;
  elapsed: number;
  cameraPos: THREE.Vector3;
  pointerWorldPos: [number, number, number];
  pointerWorldVel: [number, number, number];
  wellActive: boolean;
  wellWorldPos: [number, number, number];
  wellCharge: number;
  slingImpulseVec: [number, number, number];
  fluidTexture: THREE.Texture;
  audioLevel: number;
}

const VOLUME_WIDTH = 38.0;
const VOLUME_HEIGHT = 24.0;
const VOLUME_DEPTH = 68.0;
const SEED_BOX_CENTER_X = 0.0;
const SEED_BOX_CENTER_Y = 1.2;
const SEED_BOX_CENTER_Z = -6.0;

/**
 * Deterministic Mulberry32 PRNG so 150,000 atmospheric motes re-seed identically
 * across initial mount and WebGPU <-> WebGL 2 renderer hot-swaps.
 */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createFallbackFluidTexture(): THREE.DataTexture {
  const data = new Uint8Array([0, 0, 0, 0]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

function crossVec3(
  a: THREE.Node<'vec3'>,
  b: THREE.Node<'vec3'>
): THREE.Node<'vec3'> {
  return vec3(
    a.y.mul(b.z).sub(a.z.mul(b.y)),
    a.z.mul(b.x).sub(a.x.mul(b.z)),
    a.x.mul(b.y).sub(a.y.mul(b.x))
  );
}

/**
 * Cross-backend GPU atmospheric caustic dust mote field (50k / 150k instances).
 * Executes on WebGPU (@compute storage buffers) and WebGL 2 (Transform Feedback)
 * via TSL `instancedArray`, coupled to 3D cursor wakes, the 3D Gravity Well cyclone
 * & sling burst, and fragment-stage 2D fluid wake illumination.
 */
export class CausticMoteField {
  readonly group: THREE.Group;

  private density: AtmosphereDensity;

  // Safeguard #1: Immutable deterministic seed arrays preserved across hot-swaps
  private readonly seedPositions: Float32Array;
  private readonly seedVelocities: Float32Array;
  private readonly fallbackFluidTexture: THREE.DataTexture;

  // Per-renderer GPU storage buffers, compute nodes, material, and instanced sprite
  private posBuffer: THREE.StorageBufferNode<'vec4'> | null = null;
  private velBuffer: THREE.StorageBufferNode<'vec4'> | null = null;
  private compute50k: THREE.ComputeNode | null = null;
  private compute150k: THREE.ComputeNode | null = null;
  private moteMaterial: THREE.SpriteNodeMaterial | null = null;
  private sprite: THREE.Sprite | null = null;

  // TSL simulation & rendering uniforms
  private readonly uDt = uniform(0.016);
  private readonly uElapsed = uniform(0.0);
  private readonly uCameraPos = uniform(new THREE.Vector3(0, 1.2, 16.5));
  private readonly uPointerWorldPos = uniform(new THREE.Vector3(0, 0, 0));
  private readonly uPointerWorldVel = uniform(new THREE.Vector3(0, 0, 0));
  private readonly uWellWorldPos = uniform(new THREE.Vector3(0, 0, 0));
  private readonly uWellStrength = uniform(0.0);
  private readonly uSlingImpulse = uniform(new THREE.Vector3(0, 0, 0));
  private readonly uAudioLevel = uniform(0.0);
  private readonly uCausticPrimary = uniform(new THREE.Vector3(0.408, 0.71, 0.788));
  private readonly uCausticSecondary = uniform(new THREE.Vector3(0.847, 0.604, 0.357));
  private readonly uFluidTex: THREE.TextureNode;

  // Zero-allocation scratch helpers for smooth sling envelope & sRGB conversion
  private readonly slingEnvelope = new THREE.Vector3();
  private readonly scratchSling = new THREE.Vector3();
  private readonly srgbHelper = new THREE.Color();
  private hasWellAnchor = false;

  constructor(initialDensity: AtmosphereDensity = '50k') {
    this.density = initialDensity;

    this.group = new THREE.Group();
    this.group.name = 'AetheriumCausticMoteField';

    this.fallbackFluidTexture = createFallbackFluidTexture();
    this.uFluidTex = uniformTexture(this.fallbackFluidTexture);

    // Pre-compute deterministic 150,000-mote seed arrays across 38 x 24 x 68 around (0, 1.2, -6)
    this.seedPositions = new Float32Array(MAX_ATMOSPHERE_MOTES * 4);
    this.seedVelocities = new Float32Array(MAX_ATMOSPHERE_MOTES * 4);

    const rng = createSeededRng(0xa37e91c5);
    for (let i = 0; i < MAX_ATMOSPHERE_MOTES; i++) {
      const idx = i * 4;

      this.seedPositions[idx] = SEED_BOX_CENTER_X + (rng() - 0.5) * VOLUME_WIDTH;
      this.seedPositions[idx + 1] = SEED_BOX_CENTER_Y + (rng() - 0.5) * VOLUME_HEIGHT;
      this.seedPositions[idx + 2] = SEED_BOX_CENTER_Z + (rng() - 0.5) * VOLUME_DEPTH;
      this.seedPositions[idx + 3] = rng(); // randomSeed01

      this.seedVelocities[idx] = (rng() - 0.5) * 0.08;
      this.seedVelocities[idx + 1] = 0.03 + rng() * 0.08;
      this.seedVelocities[idx + 2] = (rng() - 0.5) * 0.08;
      this.seedVelocities[idx + 3] = 0.08 + rng() * 0.14; // initial luminescence
    }

    this.applyLightingPreset(LIGHTING_PRESETS['dichroic-obsidian']);
  }

  setDensity(density: AtmosphereDensity): void {
    this.density = density;
    const activeCount = ATMOSPHERE_COUNTS[density];
    if (this.sprite) {
      this.sprite.count = activeCount;
      this.sprite.visible = activeCount > 0;
    }
  }

  getDensity(): AtmosphereDensity {
    return this.density;
  }

  getActiveCount(): number {
    return ATMOSPHERE_COUNTS[this.density];
  }

  applyLightingPreset(preset: LightingPreset): void {
    this.srgbHelper.setRGB(
      preset.causticPrimaryRgb[0],
      preset.causticPrimaryRgb[1],
      preset.causticPrimaryRgb[2],
      THREE.SRGBColorSpace
    );
    this.uCausticPrimary.value.set(
      this.srgbHelper.r,
      this.srgbHelper.g,
      this.srgbHelper.b
    );

    this.srgbHelper.setRGB(
      preset.causticSecondaryRgb[0],
      preset.causticSecondaryRgb[1],
      preset.causticSecondaryRgb[2],
      THREE.SRGBColorSpace
    );
    this.uCausticSecondary.value.set(
      this.srgbHelper.r,
      this.srgbHelper.g,
      this.srgbHelper.b
    );
  }

  initForRenderer(
    _renderer: THREE.WebGPURenderer,
    fluidTexture: THREE.Texture
  ): void {
    // Safeguard #1: Dispose previous renderer-bound buffers, compute pipelines, and sprite
    this.disposeForRenderer();

    this.uFluidTex.value = fluidTexture || this.fallbackFluidTexture;
    this.slingEnvelope.set(0, 0, 0);

    // Allocate fresh pre-seeded cross-backend storage buffers (cloned so seed arrays stay immutable)
    const posBuffer = instancedArray(new Float32Array(this.seedPositions), 'vec4');
    const velBuffer = instancedArray(new Float32Array(this.seedVelocities), 'vec4');
    this.posBuffer = posBuffer;
    this.velBuffer = velBuffer;

    const uDt = this.uDt;
    const uElapsed = this.uElapsed;
    const uCameraPos = this.uCameraPos;
    const uPointerWorldPos = this.uPointerWorldPos;
    const uPointerWorldVel = this.uPointerWorldVel;
    const uWellWorldPos = this.uWellWorldPos;
    const uWellStrength = this.uWellStrength;
    const uSlingImpulse = this.uSlingImpulse;
    const uAudioLevel = this.uAudioLevel;

    // Cross-backend GPU compute kernel (strictly per-instance: NO neighbor reads, NO texture sampling)
    const updateFn = Fn(() => {
      const posElem = posBuffer.element(instanceIndex);
      const velElem = velBuffer.element(instanceIndex);

      const pos4 = posElem.toVar();
      const vel4 = velElem.toVar();

      const pos = pos4.xyz.toVar();
      const seed = pos4.w;
      const vel = vel4.xyz.toVar();
      const glow = vel4.w.toVar();

      // 1. Analytic 3D divergence-free trigonometric curl-noise flow field: curl(p * 0.14 + time * 0.18)
      const flowTime = uElapsed.mul(0.18);
      const q = pos.mul(0.14).add(vec3(flowTime, flowTime.mul(-0.79), flowTime.mul(1.07)));

      // Exact partial derivatives of 2-octave trigonometric vector potential Psi = (Psi_x(y,z), Psi_y(z,x), Psi_z(x,y))
      const dPsiX_dy = cos(q.y)
        .mul(cos(q.z.mul(1.13)))
        .sub(sin(q.y.mul(1.91).add(q.z.mul(1.37))).mul(0.955));
      const dPsiX_dz = sin(q.y)
        .mul(sin(q.z.mul(1.13)))
        .mul(-1.13)
        .sub(sin(q.y.mul(1.91).add(q.z.mul(1.37))).mul(0.685));

      const dPsiY_dz = cos(q.z)
        .mul(cos(q.x.mul(1.17)))
        .sub(sin(q.z.mul(1.83).add(q.x.mul(1.41))).mul(0.915));
      const dPsiY_dx = sin(q.z)
        .mul(sin(q.x.mul(1.17)))
        .mul(-1.17)
        .sub(sin(q.z.mul(1.83).add(q.x.mul(1.41))).mul(0.705));

      const dPsiZ_dx = cos(q.x)
        .mul(cos(q.y.mul(1.09)))
        .sub(sin(q.x.mul(1.97).add(q.y.mul(1.33))).mul(0.985));
      const dPsiZ_dy = sin(q.x)
        .mul(sin(q.y.mul(1.09)))
        .mul(-1.09)
        .sub(sin(q.x.mul(1.97).add(q.y.mul(1.33))).mul(0.665));

      const curlFlow = vec3(
        dPsiZ_dy.sub(dPsiY_dz),
        dPsiX_dz.sub(dPsiZ_dx),
        dPsiY_dx.sub(dPsiX_dy)
      );

      // Gentle upward cathedral thermal drift + subtle audio acoustic lift
      const upwardDrift = vec3(
        0.0,
        mix(float(0.11), float(0.28), seed).add(uAudioLevel.mul(0.16)),
        0.0
      );
      const targetAmbientVel = curlFlow
        .mul(mix(float(0.32), float(0.68), seed))
        .add(upwardDrift);

      // Viscous relaxation toward ambient curl field so wakes & bursts carry smooth inertia
      const dragBlend = clamp(uDt.mul(2.35), 0.0, 1.0);
      const nextVel = mix(vel, targetAmbientVel, dragBlend).toVar();

      // 2. 3D Cursor Velocity Wake Coupling (within ~7.5 units)
      const fromPointer = pos.sub(uPointerWorldPos);
      const ptrDist = length(fromPointer);
      const ptrFalloff = float(1.0).sub(smoothstep(0.0, 7.5, ptrDist));
      const ptrFalloffSq = ptrFalloff.mul(ptrFalloff);
      const ptrRadial = fromPointer.div(max(ptrDist, 0.18));
      const ptrSpeed = length(uPointerWorldVel);
      const ptrSwirl = crossVec3(uPointerWorldVel, ptrRadial);

      const wakeAccel = uPointerWorldVel
        .mul(2.85)
        .add(ptrSwirl.mul(1.55))
        .add(ptrRadial.mul(ptrSpeed.mul(0.55)))
        .mul(ptrFalloffSq);
      nextVel.addAssign(wakeAccel.mul(uDt));

      // 3. 3D Gravity Well Cyclone Swirl & Inward Pull + Outward Sling Burst
      const toWell = uWellWorldPos.sub(pos);
      const wellDist = length(toWell);
      const wellDir = toWell.div(max(wellDist, 0.24));
      const wellFalloff = float(1.0).sub(smoothstep(0.35, 22.0, wellDist));

      // Soften inward pull inside orbital event-horizon shell (0.75..2.2u) so motes form a dense glowing accretion ring
      const inwardShell = smoothstep(0.72, 2.25, wellDist);
      const cycloneAxis = vec3(0.139, 0.962, 0.188);
      const tangentRaw = crossVec3(cycloneAxis, wellDir.negate());
      const tangentDir = tangentRaw.div(max(length(tangentRaw), 0.001));

      const inwardPull = wellDir.mul(
        uWellStrength.mul(wellFalloff).mul(inwardShell).mul(11.5)
      );
      const cycloneSwirl = tangentDir.mul(
        uWellStrength
          .mul(wellFalloff)
          .mul(16.8)
          .div(max(wellDist.mul(0.38), 0.55))
      );
      // Gentle equatorial disc compression around the tilted cyclone plane
      const planeOffset = dot(toWell.negate(), cycloneAxis);
      const discFocus = cycloneAxis
        .mul(planeOffset.negate())
        .mul(uWellStrength.mul(wellFalloff).mul(2.8));

      nextVel.addAssign(inwardPull.add(cycloneSwirl).add(discFocus).mul(uDt));

      // Outward Sling Burst (directional throw + radial shockwave detonation)
      const slingMag = length(uSlingImpulse);
      const slingFalloff = float(1.0).sub(smoothstep(0.0, 21.0, wellDist));
      const slingAccel = uSlingImpulse
        .mul(5.4)
        .add(wellDir.negate().mul(slingMag.mul(3.8)))
        .mul(slingFalloff);
      nextVel.addAssign(slingAccel.mul(uDt));

      // Clamp maximum velocity for numerical stability at any frame spike
      const speed = length(nextVel);
      const clampedVel = nextVel.mul(minSafeSpeedScale(speed, 26.0));

      // Integrate position & apply seamless sliding camera-volume modular wrap (38 x 24 x 68 around uCameraPos + (0, 0, -16))
      const rawPos = pos.add(clampedVel.mul(uDt));
      const boxSize = vec3(VOLUME_WIDTH, VOLUME_HEIGHT, VOLUME_DEPTH);
      const boxCenter = uCameraPos.add(vec3(0.0, 0.0, -16.0));
      const boxMin = boxCenter.sub(boxSize.mul(0.5));
      const wrappedPos = boxMin.add(
        fract(rawPos.sub(boxMin).div(boxSize)).mul(boxSize)
      );

      // Update kinetic glow luminescence stored in vel.w
      const baseGlow = float(0.08).add(seed.mul(0.14));
      const excitedGlow = baseGlow
        .add(ptrFalloff.mul(clamp(ptrSpeed.mul(0.055), 0.0, 0.85)))
        .add(uWellStrength.mul(wellFalloff).mul(0.95))
        .add(slingFalloff.mul(clamp(slingMag.mul(0.1), 0.0, 1.15)))
        .add(clamp(speed.mul(0.045), 0.0, 0.45));
      const glowBlend = clamp(uDt.mul(5.2), 0.0, 1.0);
      const nextGlow = clamp(mix(glow, excitedGlow, glowBlend), 0.0, 1.4);

      posElem.assign(vec4(wrappedPos, seed));
      velElem.assign(vec4(clampedVel, nextGlow));
    });

    // Critical TSL Rule #4: Two pre-bound compute nodes dispatched with NO second count argument
    this.compute50k = updateFn().compute(50_000);
    this.compute150k = updateFn().compute(150_000);

    // Build instanced SpriteNodeMaterial enforcing Safeguards #2 and #3
    const material = new THREE.SpriteNodeMaterial();
    material.transparent = true;
    material.depthWrite = false;
    material.blending = THREE.AdditiveBlending;

    const posSeed = posBuffer.toAttribute();
    const velGlow = velBuffer.toAttribute();

    material.positionNode = posSeed.xyz;

    const camDist = length(posSeed.xyz.sub(this.uCameraPos));
    const kineticGlow = clamp(velGlow.w, 0.0, 1.4);

    // Safeguard #2 (Near-Camera Overdraw Guard): shrink motes smoothly inside 1.0..2.8u of camera
    const baseMoteScale = mix(float(0.022), float(0.072), posSeed.w);
    const dynamicScaleBoost = float(1.0)
      .add(kineticGlow.mul(0.38))
      .add(this.uAudioLevel.mul(0.08));
    const nearScaleGuard = smoothstep(1.0, 2.8, camDist);
    material.scaleNode = baseMoteScale.mul(dynamicScaleBoost).mul(nearScaleGuard);

    // Safeguard #3 (Distinct Bokeh vs. Fluid UVs):
    // Local sprite uv() for soft circular bokeh falloff
    const d = length(uv().sub(vec2(0.5, 0.5))).mul(2.0);
    const radialClamped = clamp(float(1.0).sub(d), 0.0, 1.0);
    const bokeh = pow(radialClamped, 2.2);
    const pinpointCore = pow(radialClamped, 7.0).mul(0.32);

    // Screen-space fluid texture sample in fragment stage (never inside compute!)
    const fluidSample = vec4(this.uFluidTex.sample(screenUV));
    const fluidRgb = abs(fluidSample.xyz);
    const fluidWake = clamp(
      dot(fluidRgb, vec3(0.3333, 0.3333, 0.3333)).mul(2.1),
      0.0,
      1.25
    );

    // Iridescent dichroic caustic shimmer modulated by seed, altitude, time, and 2D fluid wake
    const shimmerPhase = posSeed.w
      .mul(6.283185)
      .add(posSeed.y.mul(0.26))
      .add(this.uElapsed.mul(0.42))
      .add(fluidWake.mul(2.8));
    const shimmerMix = sin(shimmerPhase).mul(0.5).add(0.5);
    const causticColor = mix(
      this.uCausticPrimary,
      this.uCausticSecondary,
      shimmerMix
    );

    // Delicate alabaster cathedral dust base elevating into vivid prismatic caustics inside wakes
    const cathedralDustBase = mix(vec3(0.76, 0.81, 0.88), causticColor, 0.58);
    const wakeExcitation = clamp(
      kineticGlow.mul(0.62).add(fluidWake.mul(0.85)),
      0.0,
      1.0
    );
    const illuminatedColor = mix(
      cathedralDustBase,
      causticColor.mul(1.38).add(fluidRgb.mul(0.42)),
      wakeExcitation
    );
    material.colorNode = illuminatedColor.add(vec3(pinpointCore));

    // Cathedral grazing light-column modulation + near/far distance fades
    const shaftPhase = posSeed.x
      .mul(0.21)
      .add(posSeed.z.mul(0.085))
      .add(this.uElapsed.mul(0.11));
    const shaftBeam = mix(
      float(0.72),
      float(1.16),
      sin(shaftPhase).mul(0.5).add(0.5)
    );

    const nearFade = smoothstep(1.4, 3.2, camDist);
    const farFade = float(1.0).sub(smoothstep(32.0, 48.0, camDist));
    const energyOpacityBoost = float(1.0)
      .add(kineticGlow.mul(0.58))
      .add(fluidWake.mul(0.78))
      .add(this.uAudioLevel.mul(0.22));

    material.opacityNode = clamp(
      bokeh
        .mul(0.31)
        .mul(shaftBeam)
        .mul(energyOpacityBoost)
        .mul(nearFade)
        .mul(farFade),
      0.0,
      0.85
    );

    this.moteMaterial = material;

    const activeCount = this.getActiveCount();
    const sprite = new THREE.Sprite(material);
    sprite.name = 'CausticMoteInstancedSprite';
    sprite.count = activeCount;
    sprite.visible = activeCount > 0;
    sprite.frustumCulled = false;
    sprite.renderOrder = 3;

    this.sprite = sprite;
    this.group.add(sprite);
  }

  disposeForRenderer(): void {
    if (this.sprite) {
      this.group.remove(this.sprite);
      this.sprite.geometry.dispose();
      this.sprite = null;
    }
    if (this.moteMaterial) {
      this.moteMaterial.dispose();
      this.moteMaterial = null;
    }
    if (this.compute50k) {
      this.compute50k.dispose();
      this.compute50k = null;
    }
    if (this.compute150k) {
      this.compute150k.dispose();
      this.compute150k = null;
    }
    if (this.posBuffer) {
      this.posBuffer.dispose();
      this.posBuffer = null;
    }
    if (this.velBuffer) {
      this.velBuffer.dispose();
      this.velBuffer = null;
    }
  }

  step(params: CausticMoteStepParams): void {
    // Safeguard #1: Immediate zero-cost skip when density === 'off'
    if (this.density === 'off') {
      if (this.sprite) {
        this.sprite.visible = false;
      }
      return;
    }

    if (!this.sprite || !this.compute50k || !this.compute150k) {
      return;
    }

    const safeDt = THREE.MathUtils.clamp(params.dt, 0.0005, 0.05);
    this.uDt.value = safeDt;
    this.uElapsed.value = params.elapsed;
    this.uCameraPos.value.copy(params.cameraPos);

    this.uPointerWorldPos.value.set(
      params.pointerWorldPos[0],
      params.pointerWorldPos[1],
      params.pointerWorldPos[2]
    );
    this.uPointerWorldVel.value.set(
      params.pointerWorldVel[0],
      params.pointerWorldVel[1],
      params.pointerWorldVel[2]
    );

    this.scratchSling.set(
      params.slingImpulseVec[0],
      params.slingImpulseVec[1],
      params.slingImpulseVec[2]
    );
    const incomingSlingSq = this.scratchSling.lengthSq();

    if (params.wellActive || incomingSlingSq > 1e-6 || !this.hasWellAnchor) {
      this.uWellWorldPos.value.set(
        params.wellWorldPos[0],
        params.wellWorldPos[1],
        params.wellWorldPos[2]
      );
      this.hasWellAnchor = true;
    }

    const clampedCharge = THREE.MathUtils.clamp(params.wellCharge, 0.0, 1.0);
    this.uWellStrength.value = params.wellActive
      ? 0.24 + 0.76 * clampedCharge
      : 0.0;

    // Frame-rate independent sling shockwave envelope (supports both 1-frame impulse & decayed vectors)
    if (incomingSlingSq > this.slingEnvelope.lengthSq()) {
      this.slingEnvelope.copy(this.scratchSling);
    } else {
      this.slingEnvelope.multiplyScalar(Math.exp(-safeDt * 9.0));
      if (this.slingEnvelope.lengthSq() < 1e-6) {
        this.slingEnvelope.set(0, 0, 0);
      }
    }
    this.uSlingImpulse.value.copy(this.slingEnvelope);

    if (params.fluidTexture) {
      this.uFluidTex.value = params.fluidTexture;
    }
    this.uAudioLevel.value = THREE.MathUtils.clamp(params.audioLevel, 0.0, 1.5);

    const activeCount = ATMOSPHERE_COUNTS[this.density];
    this.sprite.count = activeCount;
    this.sprite.visible = activeCount > 0;

    const computeNode =
      this.density === '150k' ? this.compute150k : this.compute50k;
    params.renderer.compute(computeNode);
  }

  dispose(): void {
    this.disposeForRenderer();
    this.fallbackFluidTexture.dispose();
    this.group.clear();
  }
}

function minSafeSpeedScale(
  speed: THREE.Node<'float'>,
  maxSpeed: number
): THREE.Node<'float'> {
  const safeDenom = max(speed, maxSpeed);
  return float(maxSpeed).div(safeDenom);
}
