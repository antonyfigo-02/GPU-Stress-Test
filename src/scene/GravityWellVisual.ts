import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  length,
  max,
  mix,
  normalView,
  normalWorld,
  positionLocal,
  positionViewDirection,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import { LIGHTING_PRESETS } from '../data/alcoves';
import type { LightingPreset } from '../types/engine';

/**
 * Architectural optical gravity singularity rendered at the 3D press-and-hold
 * focal anchor. Comprises:
 *  1. A dark refractive obsidian-glass core sphere with a razor-sharp TSL Fresnel photon rim.
 *  2. Two counter-rotating ultra-thin additive TSL caustic accretion torus rings.
 *  3. An equatorial logarithmic-spiral caustic halo that accelerates with charge
 *     and flares outward on sling detonation, collapsing to 0 draw calls at rest.
 */
export class GravityWellVisual {
  readonly group: THREE.Group;

  private readonly coreGeometry: THREE.BufferGeometry;
  private readonly primaryRingGeometry: THREE.BufferGeometry;
  private readonly secondaryRingGeometry: THREE.BufferGeometry;
  private readonly haloGeometry: THREE.BufferGeometry;

  private readonly coreMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly primaryRingMaterial: THREE.MeshBasicNodeMaterial;
  private readonly secondaryRingMaterial: THREE.MeshBasicNodeMaterial;
  private readonly haloMaterial: THREE.MeshBasicNodeMaterial;

  private readonly coreMesh: THREE.Mesh;
  private readonly primaryRingPivot: THREE.Group;
  private readonly secondaryRingPivot: THREE.Group;
  private readonly primaryRingMesh: THREE.Mesh;
  private readonly secondaryRingMesh: THREE.Mesh;
  private readonly haloMesh: THREE.Mesh;

  // Dynamic TSL uniforms
  private readonly uElapsed = uniform(0.0);
  private readonly uCharge = uniform(0.0);
  private readonly uSlingFlash = uniform(0.0);
  private readonly uEnvelope = uniform(0.0);
  private readonly uCausticPrimary = uniform(new THREE.Vector3(0.408, 0.71, 0.788));
  private readonly uCausticSecondary = uniform(new THREE.Vector3(0.847, 0.604, 0.357));

  private readonly srgbHelper = new THREE.Color();

  // Smooth animation state
  private presence = 0.0;
  private flashDecay = 0.0;
  private peakCharge = 0.0;
  private primarySpinAngle = 0.0;
  private secondarySpinAngle = 0.0;
  private haloSpinAngle = 0.0;
  private hasAnchor = false;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'AetheriumGravityWellVisual';
    this.group.visible = false;

    // 1. Dark Refractive Obsidian-Glass Core Singularity Sphere
    this.coreGeometry = new THREE.IcosahedronGeometry(0.38, 4);
    this.coreMaterial = new THREE.MeshPhysicalNodeMaterial({
      roughness: 0.03,
      metalness: 0.16,
      clearcoat: 1.0,
      clearcoatRoughness: 0.018,
      envMapIntensity: 2.15,
      transparent: true,
      depthWrite: true,
    });

    const viewCos = abs(dot(normalView, positionViewDirection));
    const fresnelRim = pow(clamp(float(1.0).sub(viewCos), 0.0, 1.0), 3.4);
    const photonHorizon = pow(clamp(float(1.0).sub(viewCos), 0.0, 1.0), 7.8);

    const coreIridescencePhase = viewCos
      .mul(6.4)
      .add(dot(normalWorld, vec3(0.577, 0.577, 0.577)).mul(2.8))
      .add(this.uElapsed.mul(1.8))
      .add(this.uCharge.mul(2.4));
    const coreTintMix = sin(coreIridescencePhase).mul(0.5).add(0.5);
    const dichroicRimTint = mix(
      this.uCausticPrimary,
      this.uCausticSecondary,
      coreTintMix
    );

    const abyssalObsidian = vec3(0.01, 0.014, 0.022);
    const flareWhite = vec3(0.96, 0.98, 1.0);
    const rimColor = mix(
      dichroicRimTint,
      flareWhite,
      clamp(photonHorizon.mul(0.48).add(this.uSlingFlash.mul(0.65)), 0.0, 1.0)
    );

    this.coreMaterial.colorNode = mix(
      abyssalObsidian,
      rimColor.mul(0.45),
      fresnelRim
    );

    const rimIntensity = float(0.85)
      .add(this.uCharge.mul(1.85))
      .add(this.uSlingFlash.mul(3.4));
    this.coreMaterial.emissiveNode = rimColor
      .mul(fresnelRim.mul(0.75).add(photonHorizon.mul(1.45)))
      .mul(rimIntensity)
      .mul(this.uEnvelope);

    this.coreMaterial.opacityNode = clamp(
      this.uEnvelope.mul(mix(float(0.86), float(1.0), fresnelRim)),
      0.0,
      1.0
    );

    this.coreMesh = new THREE.Mesh(this.coreGeometry, this.coreMaterial);
    this.coreMesh.name = 'GravityWellObsidianCore';
    this.coreMesh.renderOrder = 4;

    // 2. Primary Ultra-Thin Additive Caustic Accretion Torus Ring
    this.primaryRingGeometry = new THREE.TorusGeometry(1.14, 0.015, 20, 128);
    this.primaryRingMaterial = this.createAccretionRingMaterial(1.0, 3.0, 7.0);
    this.primaryRingMesh = new THREE.Mesh(
      this.primaryRingGeometry,
      this.primaryRingMaterial
    );
    this.primaryRingMesh.renderOrder = 5;

    this.primaryRingPivot = new THREE.Group();
    this.primaryRingPivot.rotation.set(Math.PI * 0.41, 0.16, -0.18);
    this.primaryRingPivot.add(this.primaryRingMesh);

    // 3. Secondary Counter-Rotating Ultra-Thin Additive Caustic Accretion Torus Ring
    this.secondaryRingGeometry = new THREE.TorusGeometry(1.52, 0.011, 16, 128);
    this.secondaryRingMaterial = this.createAccretionRingMaterial(-1.0, 4.0, 9.0);
    this.secondaryRingMesh = new THREE.Mesh(
      this.secondaryRingGeometry,
      this.secondaryRingMaterial
    );
    this.secondaryRingMesh.renderOrder = 5;

    this.secondaryRingPivot = new THREE.Group();
    this.secondaryRingPivot.rotation.set(-Math.PI * 0.33, -0.22, 0.44);
    this.secondaryRingPivot.add(this.secondaryRingMesh);

    // 4. Equatorial Logarithmic-Spiral Caustic Accretion Halo
    this.haloGeometry = new THREE.RingGeometry(0.46, 2.32, 96, 4);
    this.haloMaterial = this.createSpiralHaloMaterial();
    this.haloMesh = new THREE.Mesh(this.haloGeometry, this.haloMaterial);
    this.haloMesh.rotation.set(-Math.PI * 0.44, 0.08, 0.14);
    this.haloMesh.renderOrder = 4;

    this.group.add(
      this.coreMesh,
      this.haloMesh,
      this.primaryRingPivot,
      this.secondaryRingPivot
    );

    this.applyLightingPreset(LIGHTING_PRESETS['dichroic-obsidian']);
  }

  private createAccretionRingMaterial(
    directionSign: number,
    primaryHarmonic: number,
    secondaryHarmonic: number
  ): THREE.MeshBasicNodeMaterial {
    const material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    const ringUv = uv();
    const tau = 6.2831853;
    const angle = ringUv.x.mul(tau);

    // Soft cross-sectional tube filament profile so the torus reads like a focused optical laser caustic
    const tubeProfile = sin(ringUv.y.mul(3.14159265));
    const coreFilament = pow(max(tubeProfile, 0.0), 1.65);

    const spinRate = float(2.8).add(this.uCharge.mul(4.6)).mul(directionSign);
    const waveA = sin(
      angle.mul(primaryHarmonic).sub(this.uElapsed.mul(spinRate))
    )
      .mul(0.5)
      .add(0.5);
    const waveB = sin(
      angle
        .mul(secondaryHarmonic)
        .add(this.uElapsed.mul(spinRate.mul(1.37)))
    )
      .mul(0.5)
      .add(0.5);

    const causticPulse = mix(float(0.42), float(1.35), waveA.mul(0.62).add(waveB.mul(0.38)));
    const spectralTint = mix(
      directionSign > 0 ? this.uCausticPrimary : this.uCausticSecondary,
      directionSign > 0 ? this.uCausticSecondary : this.uCausticPrimary,
      waveB
    );
    const hotCrest = mix(
      spectralTint,
      vec3(0.96, 0.98, 1.0),
      clamp(pow(waveA, 3.0).mul(0.42).add(this.uSlingFlash.mul(0.7)), 0.0, 1.0)
    );

    const brightness = float(0.75)
      .add(this.uCharge.mul(1.35))
      .add(this.uSlingFlash.mul(2.8));
    material.colorNode = hotCrest.mul(causticPulse).mul(brightness);

    material.opacityNode = clamp(
      coreFilament
        .mul(causticPulse)
        .mul(float(0.34).add(this.uCharge.mul(0.46)).add(this.uSlingFlash.mul(0.35)))
        .mul(this.uEnvelope),
      0.0,
      0.95
    );

    return material;
  }

  private createSpiralHaloMaterial(): THREE.MeshBasicNodeMaterial {
    const material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });

    const xy = positionLocal.xy;
    const radius = length(xy);
    const normR = clamp(radius.sub(0.46).div(1.86), 0.0, 1.0);

    // Smooth zero-seam inner and outer radial envelope
    const innerEdge = smoothstep(0.0, 0.16, normR);
    const outerDecay = pow(float(1.0).sub(normR), 1.95);
    const radialEnvelope = innerEdge.mul(outerDecay);

    // Continuous C-infinity logarithmic spiral arms via 2D rotation of unit direction (no atan2 seam!)
    const unitDir = xy.div(max(radius, 0.001));
    const twistAngle = radius
      .mul(4.8)
      .sub(this.uElapsed.mul(float(2.4).add(this.uCharge.mul(4.2))));
    const cosTwist = cos(twistAngle);
    const sinTwist = sin(twistAngle);

    // rotatedDir = (cos(theta + twist), sin(theta + twist))
    const rotX = unitDir.x.mul(cosTwist).sub(unitDir.y.mul(sinTwist));
    const rotY = unitDir.x.mul(sinTwist).add(unitDir.y.mul(cosTwist));

    // Double-arm spiral cos(2 * phi) = rotX^2 - rotY^2; Triple-arm harmonic cos(3 * phi) = rotX * (4*rotX^2 - 3)
    const arm2 = rotX.mul(rotX).sub(rotY.mul(rotY)).mul(0.5).add(0.5);
    const arm3 = rotX
      .mul(rotX.mul(rotX).mul(4.0).sub(3.0))
      .mul(0.5)
      .add(0.5);

    const spiralPattern = pow(arm2, 1.8).mul(0.68).add(pow(arm3, 2.4).mul(0.32));
    const haloTint = mix(this.uCausticPrimary, this.uCausticSecondary, normR.mul(0.75).add(arm3.mul(0.25)));
    const flareColor = mix(
      haloTint,
      vec3(0.95, 0.98, 1.0),
      clamp(this.uSlingFlash.mul(0.62), 0.0, 1.0)
    );

    const haloGain = float(0.65)
      .add(this.uCharge.mul(1.15))
      .add(this.uSlingFlash.mul(2.4));
    material.colorNode = flareColor.mul(haloGain);

    material.opacityNode = clamp(
      radialEnvelope
        .mul(float(0.18).add(spiralPattern.mul(0.52)))
        .mul(float(0.24).add(this.uCharge.mul(0.42)).add(this.uSlingFlash.mul(0.48)))
        .mul(this.uEnvelope),
      0.0,
      0.72
    );

    return material;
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

  update(
    dt: number,
    elapsed: number,
    active: boolean,
    worldPos: [number, number, number],
    charge: number,
    slingFlash: number
  ): void {
    const safeDt = THREE.MathUtils.clamp(dt, 0.0001, 0.1);
    const clampedCharge = THREE.MathUtils.clamp(charge, 0.0, 1.0);
    const incomingFlash = THREE.MathUtils.clamp(slingFlash, 0.0, 1.25);

    // Track slingFlash smoothly over ~0.35s whether caller passes a 1-frame trigger or a decaying 1 -> 0 scalar
    if (incomingFlash > this.flashDecay) {
      this.flashDecay = incomingFlash;
    } else if (this.flashDecay > 0.0) {
      this.flashDecay = Math.max(0.0, this.flashDecay - safeDt / 0.35);
    }
    const effectiveFlash = Math.max(incomingFlash, this.flashDecay);

    if (active) {
      this.peakCharge = Math.max(this.peakCharge * 0.92, clampedCharge);
      const targetPresence = 0.24 + 0.76 * clampedCharge;
      if (this.presence < 0.01) {
        this.presence = 0.01;
      }
      this.presence += (targetPresence - this.presence) * (1.0 - Math.exp(-safeDt * 13.5));
      this.group.position.set(worldPos[0], worldPos[1], worldPos[2]);
      this.hasAnchor = true;
    } else if (effectiveFlash > 0.003) {
      if (!this.hasAnchor) {
        this.group.position.set(worldPos[0], worldPos[1], worldPos[2]);
        this.hasAnchor = true;
      }
      // Brief outward shockwave flare over ~0.35s before collapsing
      this.presence = Math.max(
        this.presence * Math.exp(-safeDt * 8.5),
        effectiveFlash * (0.55 + 0.45 * this.peakCharge)
      );
    } else {
      this.presence *= Math.exp(-safeDt * 14.0);
      if (this.presence <= 0.01) {
        this.presence = 0.0;
        this.peakCharge = 0.0;
        this.hasAnchor = false;
        this.group.visible = false;
        return;
      }
    }

    this.group.visible = true;

    // Smooth scale 0.01 -> 1.0 with charge, plus brief outward expansion during slingFlash
    const flareExpansion =
      !active && effectiveFlash > 0.0
        ? 1.0 + (1.0 - Math.min(effectiveFlash, 1.0)) * 0.42
        : 1.0;
    const visualScale = Math.max(0.01, this.presence * flareExpansion);
    this.group.scale.setScalar(visualScale);

    // Subtle obsidian core breathing against counter-rotating accretion rings
    const coreScale =
      0.86 +
      0.18 * clampedCharge +
      0.03 * Math.sin(elapsed * 5.2) -
      effectiveFlash * 0.22;
    this.coreMesh.scale.setScalar(Math.max(0.25, coreScale));

    // Counter-rotating gimbal angular velocities accelerate as charge rises 0 -> 1 and on slingFlash
    const angularBoost = 1.45 + clampedCharge * 6.8 + effectiveFlash * 9.5;
    this.primarySpinAngle += safeDt * angularBoost;
    this.secondarySpinAngle -= safeDt * (angularBoost * 0.84 + 0.45);
    this.haloSpinAngle += safeDt * (0.9 + clampedCharge * 3.6 + effectiveFlash * 5.0);

    this.primaryRingMesh.rotation.z = this.primarySpinAngle;
    this.primaryRingPivot.rotation.y = 0.16 + Math.sin(elapsed * 1.15) * 0.22;

    this.secondaryRingMesh.rotation.z = this.secondarySpinAngle;
    this.secondaryRingPivot.rotation.y = -0.22 + Math.cos(elapsed * 0.95) * 0.26;

    this.haloMesh.rotation.z = 0.14 + this.haloSpinAngle * 0.35;

    // Update TSL uniforms
    this.uElapsed.value = elapsed;
    this.uCharge.value = active ? clampedCharge : this.peakCharge * effectiveFlash;
    this.uSlingFlash.value = effectiveFlash;
    this.uEnvelope.value = active
      ? THREE.MathUtils.clamp(this.presence * 1.35, 0.0, 1.0)
      : THREE.MathUtils.clamp(effectiveFlash * 1.15 + this.presence * 0.5, 0.0, 1.0);
  }

  dispose(): void {
    this.coreGeometry.dispose();
    this.primaryRingGeometry.dispose();
    this.secondaryRingGeometry.dispose();
    this.haloGeometry.dispose();

    this.coreMaterial.dispose();
    this.primaryRingMaterial.dispose();
    this.secondaryRingMaterial.dispose();
    this.haloMaterial.dispose();

    this.primaryRingPivot.clear();
    this.secondaryRingPivot.clear();
    this.group.clear();
  }
}
