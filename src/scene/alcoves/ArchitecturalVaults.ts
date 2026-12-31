import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  length,
  mix,
  normalView,
  normalWorld,
  positionLocal,
  positionViewDirection,
  positionWorld,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import { ALCOVES, LIGHTING_PRESETS } from '../../data/alcoves';
import type { LightingPreset } from '../../types/engine';

/**
 * Merges an array of static architectural BufferGeometries into a single non-indexed
 * BufferGeometry and disposes the temporary source parts, keeping draw calls ultra-low for 120fps.
 */
function mergeStaticGeometries(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const nonIndexedParts: THREE.BufferGeometry[] = [];
  let totalVertices = 0;

  for (const part of parts) {
    const nonIdx = part.index ? part.toNonIndexed() : part;
    if (nonIdx !== part) {
      part.dispose();
    }
    const pos = nonIdx.getAttribute('position');
    if (pos) {
      totalVertices += pos.count;
      nonIndexedParts.push(nonIdx);
    }
  }

  const positions = new Float32Array(totalVertices * 3);
  const normals = new Float32Array(totalVertices * 3);
  const uvs = new Float32Array(totalVertices * 2);

  let vertexCursor = 0;
  for (const geo of nonIndexedParts) {
    const posAttr = geo.getAttribute('position') as THREE.BufferAttribute;
    let normAttr = geo.getAttribute('normal') as THREE.BufferAttribute | undefined;
    if (!normAttr) {
      geo.computeVertexNormals();
      normAttr = geo.getAttribute('normal') as THREE.BufferAttribute;
    }
    const uvAttr = geo.getAttribute('uv') as THREE.BufferAttribute | undefined;

    const count = posAttr.count;
    for (let i = 0; i < count; i++) {
      const dst3 = (vertexCursor + i) * 3;
      positions[dst3] = posAttr.getX(i);
      positions[dst3 + 1] = posAttr.getY(i);
      positions[dst3 + 2] = posAttr.getZ(i);

      normals[dst3] = normAttr.getX(i);
      normals[dst3 + 1] = normAttr.getY(i);
      normals[dst3 + 2] = normAttr.getZ(i);

      const dst2 = (vertexCursor + i) * 2;
      if (uvAttr) {
        uvs[dst2] = uvAttr.getX(i);
        uvs[dst2 + 1] = uvAttr.getY(i);
      } else {
        uvs[dst2] = 0;
        uvs[dst2 + 1] = 0;
      }
    }

    vertexCursor += count;
    geo.dispose();
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Helper to transform a newly created geometry in place and push it onto a collector array.
 */
function addPart(
  collector: THREE.BufferGeometry[],
  geometry: THREE.BufferGeometry,
  matrix: THREE.Matrix4
): void {
  geometry.applyMatrix4(matrix);
  collector.push(geometry);
}

/**
 * Sculpts the tall faceted dichroic monolith centerpiece for Chamber V (Weightless Horizon).
 */
function createDichroicMonolithGeometry(): THREE.BufferGeometry {
  const base = new THREE.CylinderGeometry(0.62, 1.18, 9.2, 7, 5, false);
  const nonIndexed = base.toNonIndexed();
  base.dispose();

  const pos = nonIndexed.getAttribute('position') as THREE.BufferAttribute;
  const v = new THREE.Vector3();

  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const ny = v.y / 4.6; // -1..1
    const angle = Math.atan2(v.z, v.x);

    if (ny > 0.92) {
      v.set(0.0, 5.15, 0.0);
    } else if (ny < -0.92) {
      v.set(0.0, -4.85, 0.0);
    } else {
      const twist = ny * 0.42;
      const cosT = Math.cos(twist);
      const sinT = Math.sin(twist);
      const rx = v.x * 1.28;
      const rz = v.z * 0.74;
      const chisel = 1.0 + 0.14 * Math.cos(angle * 3.0 + ny * 2.0);
      v.x = (rx * cosT - rz * sinT) * chisel;
      v.z = (rx * sinT + rz * cosT) * chisel;
    }
    pos.setXYZ(i, v.x, v.y, v.z);
  }

  pos.needsUpdate = true;
  nonIndexed.computeVertexNormals();
  nonIndexed.computeBoundingSphere();
  return nonIndexed;
}

/**
 * Monumental 5-chamber subterranean museum architecture linked by curved brutalist
 * ribbed corridors, custom TSL procedural materials, and a lean 120fps curatorial lighting rig.
 */
export class ArchitecturalVaults {
  readonly group: THREE.Group;

  private readonly scene: THREE.Scene;
  private readonly fog: THREE.FogExp2;
  private readonly backgroundColor = new THREE.Color();

  // Lean 120fps lighting rig: 1 Hemisphere + 2 Directional + 5 chamber focal PointLights
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyDirLight: THREE.DirectionalLight;
  private readonly rimDirLight: THREE.DirectionalLight;
  private readonly alcoveLights: THREE.PointLight[] = [];
  private readonly alcoveBaseColors: THREE.Color[] = [];
  private currentPreset: LightingPreset = LIGHTING_PRESETS['dichroic-obsidian'];

  // Shared TSL shader uniforms
  private readonly uElapsed = uniform(0);
  private readonly uAudioLevel = uniform(0);
  private readonly uScrollProgress = uniform(0);
  private readonly uScrollVelocity = uniform(0);
  private readonly uCausticPrimary = uniform(new THREE.Vector3(0.408, 0.71, 0.788));
  private readonly uCausticSecondary = uniform(new THREE.Vector3(0.847, 0.604, 0.357));
  private readonly uStoneTint = uniform(new THREE.Vector3(0.055, 0.068, 0.088));

  // Resource tracking for clean disposal
  private readonly geometries: THREE.BufferGeometry[] = [];
  private readonly materials: THREE.Material[] = [];

  // Animated architectural centerpieces
  private oculusDiscMesh!: THREE.Mesh;
  private tensegrityRings: THREE.Mesh[] = [];
  private harmonicRings: THREE.Mesh[] = [];
  private horizonRings: THREE.Mesh[] = [];
  private horizonBaseTilts: Array<{ x: number; z: number }> = [];
  private monolithMesh!: THREE.Mesh;
  private monolithPlinthGlow!: THREE.Mesh;

  // Materials
  private basaltMaterial!: THREE.MeshPhysicalNodeMaterial;
  private alloyMaterial!: THREE.MeshPhysicalNodeMaterial;
  private reservoirSlateMaterial!: THREE.MeshPhysicalNodeMaterial;
  private harmonicEmissiveMaterial!: THREE.MeshStandardNodeMaterial;
  private sodiumCoveMaterial!: THREE.MeshBasicNodeMaterial;
  private oculusApertureMaterial!: THREE.MeshBasicNodeMaterial;
  private volumetricBeamMaterial!: THREE.MeshBasicNodeMaterial;
  private dichroicMonolithMaterial!: THREE.MeshPhysicalNodeMaterial;

  private readonly srgbHelper = new THREE.Color();

  constructor(scene: THREE.Scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = 'AetheriumArchitecturalVaults';

    const initialPreset = LIGHTING_PRESETS['dichroic-obsidian'];
    this.backgroundColor.set(initialPreset.backgroundHex);
    this.scene.background = this.backgroundColor;

    this.fog = new THREE.FogExp2(initialPreset.fogHex, initialPreset.fogDensity);
    this.scene.fog = this.fog;

    // Setup lean architectural lighting rig
    this.hemiLight = new THREE.HemisphereLight(
      initialPreset.keyLightHex,
      initialPreset.backgroundHex,
      initialPreset.fillIntensity * 0.52
    );
    this.hemiLight.position.set(0, 30, 0);
    this.group.add(this.hemiLight);

    this.keyDirLight = new THREE.DirectionalLight(
      initialPreset.keyLightHex,
      initialPreset.keyIntensity * 0.82
    );
    this.keyDirLight.position.set(15, 36, 22);
    this.group.add(this.keyDirLight);

    this.rimDirLight = new THREE.DirectionalLight(
      initialPreset.rimLightHex,
      initialPreset.rimIntensity * 0.62
    );
    this.rimDirLight.position.set(-19, 10, -28);
    this.group.add(this.rimDirLight);

    // 5 dedicated curatorial chamber PointLights aligned precisely to each alcove's architecture
    const lightOffsets: Array<[number, number, number]> = [
      [0, 8.6, 0], // Alcove 0: directly inside overhead Threshold Oculus
      [0, 6.2, 0], // Alcove 1: catenary crown of Hall of Tensegrity
      [0, -1.8, 0], // Alcove 2: skimming above Caustic Reservoir mirror basin
      [0, 5.8, 0], // Alcove 3: parabolic acoustic focus of Acoustic Vault
      [0, 3.6, -3.5], // Alcove 4: bathing the Dichroic Monolith & orbital horizon
    ];

    for (let i = 0; i < ALCOVES.length; i++) {
      const alcove = ALCOVES[i];
      const off = lightOffsets[i];
      const accent = new THREE.Color().setRGB(
        alcove.accentRgb[0],
        alcove.accentRgb[1],
        alcove.accentRgb[2],
        THREE.SRGBColorSpace
      );
      this.alcoveBaseColors.push(accent);

      const pt = new THREE.PointLight(accent, 3.8, 54, 1.55);
      pt.position.set(
        alcove.center[0] + off[0],
        alcove.center[1] + off[1],
        alcove.center[2] + off[2]
      );
      this.alcoveLights.push(pt);
      this.group.add(pt);
    }

    this.createMaterials();
    this.buildEntranceAndCorridors();
    this.buildAlcove0ThresholdOculus();
    this.buildAlcove1HallOfTensegrity();
    this.buildAlcove2CausticReservoir();
    this.buildAlcove3AcousticVault();
    this.buildAlcove4WeightlessHorizon();

    this.applyLightingPreset(initialPreset);
    this.scene.add(this.group);
  }

  private trackGeo<T extends THREE.BufferGeometry>(geo: T): T {
    this.geometries.push(geo);
    return geo;
  }

  private trackMat<T extends THREE.Material>(mat: T): T {
    this.materials.push(mat);
    return mat;
  }

  private createMaterials(): void {
    // 1. Honed Cast Basalt & Board-Formed Subterranean Concrete (TSL procedural strata)
    this.basaltMaterial = this.trackMat(
      new THREE.MeshPhysicalNodeMaterial({
        metalness: 0.16,
        clearcoat: 0.14,
        clearcoatRoughness: 0.42,
        envMapIntensity: 0.95,
      })
    );

    const strata = sin(positionWorld.y.mul(3.4).add(sin(positionWorld.z.mul(0.28)).mul(0.7)))
      .mul(0.5)
      .add(0.5);
    const microGrain = sin(positionWorld.x.mul(11.0).add(positionWorld.z.mul(9.5)))
      .mul(cos(positionWorld.y.mul(13.0)))
      .mul(0.5)
      .add(0.5);
    const veinMask = smoothstep(0.35, 0.85, strata.mul(0.72).add(microGrain.mul(0.28)));

    const stoneDark = this.uStoneTint.mul(0.75);
    const stoneLight = this.uStoneTint.mul(1.55).add(vec3(0.015, 0.018, 0.022));
    this.basaltMaterial.colorNode = mix(stoneDark, stoneLight, veinMask);
    this.basaltMaterial.roughnessNode = mix(float(0.68), float(0.38), veinMask);

    // Subtle upward-reflected caustic bounce on arch soffits & underside ribs
    const soffitBounce = clamp(normalWorld.y.negate(), 0.0, 1.0);
    const causticRipple = sin(
      positionWorld.x.mul(0.45).add(positionWorld.z.mul(0.32)).add(this.uElapsed.mul(0.8))
    )
      .mul(0.5)
      .add(0.5);
    this.basaltMaterial.emissiveNode = mix(
      this.uCausticPrimary,
      this.uCausticSecondary,
      causticRipple
    )
      .mul(soffitBounce)
      .mul(0.032);

    // 2. Tensioned Brushed Gunmetal Alloy (Hall of Tensegrity & Celestial Gimbals)
    this.alloyMaterial = this.trackMat(
      new THREE.MeshPhysicalNodeMaterial({
        metalness: 0.94,
        roughness: 0.16,
        clearcoat: 0.65,
        clearcoatRoughness: 0.08,
        envMapIntensity: 1.5,
      })
    );
    const alloyFresnel = pow(
      clamp(float(1.0).sub(abs(dot(normalView, positionViewDirection))), 0.0, 1.0),
      2.8
    );
    this.alloyMaterial.colorNode = mix(
      vec3(0.22, 0.26, 0.31),
      vec3(0.68, 0.75, 0.84),
      alloyFresnel
    );
    this.alloyMaterial.emissiveNode = this.uCausticPrimary.mul(alloyFresnel.mul(0.22));

    // 3. Caustic Reservoir Specular Mirror-Slate Basin (TSL dual-wave interference caustics)
    this.reservoirSlateMaterial = this.trackMat(
      new THREE.MeshPhysicalNodeMaterial({
        metalness: 0.82,
        clearcoat: 1.0,
        clearcoatRoughness: 0.03,
        envMapIntensity: 2.1,
      })
    );

    const basinCenter = vec2(-7.0, -120.0);
    const basinDelta = vec2(positionWorld.x, positionWorld.z).sub(basinCenter);
    const radialDist = length(basinDelta);

    const waveRadial = sin(radialDist.mul(1.85).sub(this.uElapsed.mul(1.35)));
    const waveCrossA = sin(
      positionWorld.x.mul(1.15).add(positionWorld.z.mul(0.95)).add(this.uElapsed.mul(0.92))
    );
    const waveCrossB = cos(
      positionWorld.x.mul(0.82).sub(positionWorld.z.mul(1.28)).sub(this.uElapsed.mul(1.1))
    );

    const interference = waveRadial.add(waveCrossA).add(waveCrossB).div(3.0).mul(0.5).add(0.5);
    const causticFilament = pow(clamp(interference, 0.0, 1.0), 3.4);
    const basinFade = float(1.0).sub(smoothstep(8.0, 17.5, radialDist));

    const causticHue = mix(
      this.uCausticSecondary,
      this.uCausticPrimary,
      waveCrossA.mul(0.5).add(0.5)
    );

    this.reservoirSlateMaterial.colorNode = mix(
      vec3(0.025, 0.032, 0.045),
      causticHue.mul(0.45),
      causticFilament.mul(basinFade)
    );
    this.reservoirSlateMaterial.roughnessNode = mix(
      float(0.028),
      float(0.14),
      causticFilament.mul(0.65)
    );
    this.reservoirSlateMaterial.emissiveNode = causticHue
      .mul(causticFilament)
      .mul(basinFade)
      .mul(float(0.55).add(this.uAudioLevel.mul(0.45)));

    // 4. Harmonic Acoustic Ring & Corridor Grazing Inlay Material
    this.harmonicEmissiveMaterial = this.trackMat(
      new THREE.MeshStandardNodeMaterial({
        color: new THREE.Color('#1a242e'),
        metalness: 0.75,
        roughness: 0.18,
      })
    );

    const harmonicTravel = sin(
      positionWorld.z.mul(0.26).add(positionWorld.x.mul(0.3)).sub(this.uElapsed.mul(2.1))
    )
      .mul(0.5)
      .add(0.5);
    const audioFlare = float(0.48).add(this.uAudioLevel.mul(1.85)).add(harmonicTravel.mul(0.62));
    this.harmonicEmissiveMaterial.emissiveNode = mix(
      this.uCausticPrimary,
      this.uCausticSecondary,
      harmonicTravel
    ).mul(audioFlare);

    // 5. Warm Sodium Under-Arch Cove Strips
    this.sodiumCoveMaterial = this.trackMat(new THREE.MeshBasicNodeMaterial());
    const sodiumBreath = sin(positionWorld.z.mul(0.35).add(this.uElapsed.mul(1.1)))
      .mul(0.15)
      .add(1.05);
    this.sodiumCoveMaterial.colorNode = mix(
      this.uCausticSecondary,
      this.uCausticPrimary,
      0.22
    ).mul(sodiumBreath.mul(1.65));

    // 6. Overhead Threshold Oculus Glowing Aperture Disc
    this.oculusApertureMaterial = this.trackMat(new THREE.MeshBasicNodeMaterial());
    const oculusRadial = length(uv().sub(vec2(0.5, 0.5))).mul(2.0);
    const oculusCore = float(1.0).sub(smoothstep(0.0, 1.0, oculusRadial));
    this.oculusApertureMaterial.colorNode = mix(
      this.uCausticPrimary.mul(1.35),
      vec3(1.55, 1.52, 1.46),
      pow(oculusCore, 1.4)
    );

    // 7. Translucent TSL Volumetric Caustic Light-Beam Cone (Chamber I)
    this.volumetricBeamMaterial = this.trackMat(
      new THREE.MeshBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      })
    );

    const beamUv = uv();
    // Vertical fade at oculus ceiling (v -> 1) and rotunda floor well (v -> 0)
    const topFade = smoothstep(0.0, 0.16, float(1.0).sub(beamUv.y));
    const bottomFade = smoothstep(0.0, 0.38, beamUv.y);
    // Soft silhouette edge attenuation using view-space normal
    const silhouetteSoft = pow(abs(dot(normalView, positionViewDirection)), 1.65);
    // Drifting radial caustic light shafts
    const shaftWaveA = sin(beamUv.x.mul(Math.PI * 12.0).add(this.uElapsed.mul(0.42)))
      .mul(0.5)
      .add(0.5);
    const shaftWaveB = cos(
      beamUv.x.mul(Math.PI * 18.0).sub(this.uElapsed.mul(0.29)).add(beamUv.y.mul(3.0))
    )
      .mul(0.5)
      .add(0.5);
    const shaftIntensity = float(0.62).add(shaftWaveA.mul(0.24)).add(shaftWaveB.mul(0.22));

    this.volumetricBeamMaterial.colorNode = mix(
      this.uCausticPrimary,
      vec3(0.95, 0.96, 0.98),
      beamUv.y.mul(0.55)
    ).mul(shaftIntensity);
    this.volumetricBeamMaterial.opacityNode = clamp(
      topFade
        .mul(bottomFade)
        .mul(silhouetteSoft)
        .mul(shaftIntensity)
        .mul(float(0.115).add(this.uAudioLevel.mul(0.05))),
      0.0,
      0.24
    );

    // 8. Faceted Dichroic Monolith Centerpiece (Chamber V)
    this.dichroicMonolithMaterial = this.trackMat(
      new THREE.MeshPhysicalNodeMaterial({
        metalness: 0.38,
        roughness: 0.045,
        clearcoat: 1.0,
        clearcoatRoughness: 0.02,
        envMapIntensity: 2.0,
      })
    );

    const monoView = abs(dot(normalView, positionViewDirection));
    const monoFresnel = pow(clamp(float(1.0).sub(monoView), 0.0, 1.0), 2.3);
    const monoPhase = monoView
      .mul(6.5)
      .add(positionLocal.y.mul(0.85))
      .add(dot(normalWorld, vec3(0.707, 0.0, 0.707)).mul(2.2))
      .sub(this.uElapsed.mul(0.55));
    const monoBand = sin(monoPhase).mul(0.5).add(0.5);
    const monoIridescence = mix(
      this.uCausticPrimary,
      this.uCausticSecondary,
      monoBand
    );
    const monoHorizonGlow = mix(monoIridescence, vec3(0.82, 0.88, 0.98), pow(monoFresnel, 2.0));

    this.dichroicMonolithMaterial.colorNode = mix(
      vec3(0.04, 0.055, 0.08),
      monoHorizonGlow,
      monoFresnel.mul(0.85).add(0.15)
    );
    this.dichroicMonolithMaterial.emissiveNode = monoHorizonGlow
      .mul(monoFresnel.mul(0.62).add(0.08))
      .add(monoIridescence.mul(this.uAudioLevel.mul(0.48)));
  }

  /**
   * Builds the Entrance Vestibule (z = +25..+14) and all 4 curved ribbed brutalist
   * connecting portal corridors aligned directly along the CameraRig spline path.
   */
  private buildEntranceAndCorridors(): void {
    const stoneParts: THREE.BufferGeometry[] = [];
    const inlayParts: THREE.BufferGeometry[] = [];

    const m4 = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scale = new THREE.Vector3(1, 1, 1);
    const euler = new THREE.Euler();

    // Helper that builds one brutalist portal rib frame centered at `center` with yaw `yawRad`
    const addPortalRibFrame = (
      cx: number,
      cy: number,
      cz: number,
      yawRad: number,
      clearWidth: number,
      clearHeight: number,
      depthZ: number,
      withLightInlay: boolean
    ): void => {
      const pierThickness = 1.45;
      const lintelHeight = 1.55;
      const halfSpan = clearWidth * 0.5 + pierThickness * 0.5;
      const halfH = clearHeight * 0.5;

      const basis = new THREE.Matrix4().makeRotationY(yawRad);
      const origin = new THREE.Matrix4().makeTranslation(cx, cy, cz);
      const frameMat = new THREE.Matrix4().multiplyMatrices(origin, basis);

      const pushLocalBox = (
        target: THREE.BufferGeometry[],
        w: number,
        h: number,
        d: number,
        lx: number,
        ly: number,
        lz: number,
        rz = 0
      ): void => {
        pos.set(lx, ly, lz);
        euler.set(0, 0, rz);
        quat.setFromEuler(euler);
        m4.compose(pos, quat, scale);
        m4.premultiply(frameMat);
        addPart(target, new THREE.BoxGeometry(w, h, d), m4);
      };

      // Left & right monolithic basalt piers
      pushLocalBox(stoneParts, pierThickness, clearHeight + lintelHeight * 2, depthZ, -halfSpan, 0, 0);
      pushLocalBox(stoneParts, pierThickness, clearHeight + lintelHeight * 2, depthZ, halfSpan, 0, 0);

      // Upper coffered lintel beam & chamfered haunches
      pushLocalBox(
        stoneParts,
        clearWidth + pierThickness * 2 + 0.6,
        lintelHeight,
        depthZ * 1.1,
        0,
        halfH + lintelHeight * 0.5,
        0
      );
      pushLocalBox(stoneParts, 2.2, 0.85, depthZ * 0.9, -halfSpan + 1.0, halfH - 0.35, 0, 0.58);
      pushLocalBox(stoneParts, 2.2, 0.85, depthZ * 0.9, halfSpan - 1.0, halfH - 0.35, 0, -0.58);

      // Lower threshold floor slab & recessed side plinth curbs
      pushLocalBox(
        stoneParts,
        clearWidth + pierThickness * 2 + 1.2,
        0.95,
        depthZ * 2.35,
        0,
        -halfH - 0.48,
        0
      );
      pushLocalBox(stoneParts, 1.8, 0.42, depthZ * 2.3, -halfSpan + 1.1, -halfH + 0.12, 0);
      pushLocalBox(stoneParts, 1.8, 0.42, depthZ * 2.3, halfSpan - 1.1, -halfH + 0.12, 0);

      // Longitudinal ceiling spine purlins bridging to neighboring rib
      pushLocalBox(stoneParts, 1.1, 0.65, depthZ * 2.4, -clearWidth * 0.28, halfH + 0.2, 0);
      pushLocalBox(stoneParts, 1.1, 0.65, depthZ * 2.4, clearWidth * 0.28, halfH + 0.2, 0);

      if (withLightInlay) {
        // Recessed vertical & soffit harmonic light slits inside the rib reveal
        pushLocalBox(inlayParts, 0.11, clearHeight * 0.78, 0.14, -clearWidth * 0.5 + 0.06, 0, 0);
        pushLocalBox(inlayParts, 0.11, clearHeight * 0.78, 0.14, clearWidth * 0.5 - 0.06, 0, 0);
        pushLocalBox(inlayParts, clearWidth * 0.68, 0.1, 0.14, 0, halfH - 0.05, 0);
      }
    };

    // Entrance threshold vestibule framing Alcove 0 from behind/around initial camera z = 16.5
    for (let k = 0; k < 4; k++) {
      const z = 14.8 + k * 3.2;
      addPortalRibFrame(0, 1.2, z, 0, 14.2, 10.6, 1.45, k === 1);
    }

    // Exact 9-point spline matching CameraRig so curved connecting corridors wrap the flight path
    const corridorMidpoints: Array<[number, number, number]> = [
      [3.6, 1.6, -19.0],
      [2.0, 1.55, -77.0],
      [-1.8, 1.85, -137.0],
      [2.8, 2.15, -196.0],
    ];
    const splinePts: THREE.Vector3[] = [];
    for (let i = 0; i < ALCOVES.length; i++) {
      const c = ALCOVES[i].cameraPos;
      splinePts.push(new THREE.Vector3(c[0], c[1], c[2]));
      if (i < corridorMidpoints.length) {
        const m = corridorMidpoints[i];
        splinePts.push(new THREE.Vector3(m[0], m[1], m[2]));
      }
    }
    const spineCurve = new THREE.CatmullRomCurve3(splinePts, false, 'catmullrom', 0.45);

    // Sample each of the 4 inter-chamber tunnel zones along Z ranges outside chamber volumes
    const tunnelRanges: Array<{ uStart: number; uEnd: number; ribs: number }> = [
      { uStart: 0.105, uEnd: 0.238, ribs: 8 }, // Corridor 0 -> 1 (z ~ -15 to -42)
      { uStart: 0.365, uEnd: 0.492, ribs: 8 }, // Corridor 1 -> 2 (z ~ -75 to -101)
      { uStart: 0.618, uEnd: 0.742, ribs: 8 }, // Corridor 2 -> 3 (z ~ -135 to -161)
      { uStart: 0.868, uEnd: 0.985, ribs: 7 }, // Corridor 3 -> 4 (z ~ -194 to -218)
    ];

    const samplePt = new THREE.Vector3();
    const sampleTan = new THREE.Vector3();

    for (const seg of tunnelRanges) {
      for (let r = 0; r < seg.ribs; r++) {
        const frac = seg.ribs > 1 ? r / (seg.ribs - 1) : 0.5;
        const u = THREE.MathUtils.lerp(seg.uStart, seg.uEnd, frac);
        spineCurve.getPoint(u, samplePt);
        spineCurve.getTangent(u, sampleTan);

        // Yaw angle aligning portal perpendicular to horizontal flight tangent
        const yaw = Math.atan2(-sampleTan.x, -sampleTan.z);
        addPortalRibFrame(
          samplePt.x,
          samplePt.y,
          samplePt.z,
          yaw,
          13.8,
          10.0,
          1.55,
          r % 2 === 1
        );
      }
    }

    const mergedCorridorStone = this.trackGeo(mergeStaticGeometries(stoneParts));
    const corridorMesh = new THREE.Mesh(mergedCorridorStone, this.basaltMaterial);
    corridorMesh.name = 'ConnectingPortalCorridors';
    this.group.add(corridorMesh);

    if (inlayParts.length > 0) {
      const mergedInlays = this.trackGeo(mergeStaticGeometries(inlayParts));
      const inlayMesh = new THREE.Mesh(mergedInlays, this.harmonicEmissiveMaterial);
      inlayMesh.name = 'CorridorHarmonicInlays';
      this.group.add(inlayMesh);
    }
  }

  /**
   * Alcove 0 — Threshold Oculus [0, 0.5, 0]
   * Sunken stepped basalt rotunda, grand curved colonnade piers, coffered ceiling drum,
   * glowing overhead oculus disc, and translucent TSL volumetric caustic light-beam cone.
   */
  private buildAlcove0ThresholdOculus(): void {
    const [cx, cy, cz] = ALCOVES[0].center;
    const parts: THREE.BufferGeometry[] = [];
    const m4 = new THREE.Matrix4();

    // Sunken stepped amphitheater basalt rings
    const stepTiers: Array<{ radius: number; tube: number; y: number }> = [
      { radius: 6.4, tube: 0.75, y: cy - 5.1 },
      { radius: 9.2, tube: 0.95, y: cy - 4.55 },
      { radius: 12.2, tube: 1.15, y: cy - 3.95 },
    ];
    for (const tier of stepTiers) {
      const ring = new THREE.TorusGeometry(tier.radius, tier.tube, 14, 56);
      m4.makeRotationX(Math.PI * 0.5);
      m4.setPosition(cx, tier.y, cz);
      addPart(parts, ring, m4);
    }

    // Sunken dark rotunda floor disc
    const floorDisc = new THREE.CylinderGeometry(13.8, 13.8, 0.6, 48);
    m4.identity().setPosition(cx, cy - 5.55, cz);
    addPart(parts, floorDisc, m4);

    // Left & right curved colonnade piers (leaving wide open front +Z and rear -Z portals)
    const pierRadius = 13.2;
    const pierAngles = [
      0.42, 0.78, 1.18, 1.57, 1.96, 2.36, 2.72,
      Math.PI + 0.42, Math.PI + 0.78, Math.PI + 1.18, Math.PI + 1.57, Math.PI + 1.96, Math.PI + 2.36, Math.PI + 2.72,
    ];
    for (const ang of pierAngles) {
      const px = cx + Math.sin(ang) * pierRadius;
      const pz = cz + Math.cos(ang) * pierRadius;
      m4.makeRotationY(ang);
      m4.setPosition(px, cy + 2.4, pz);
      addPart(parts, new THREE.BoxGeometry(1.55, 13.8, 2.1), m4);
    }

    // Monumental coffered ceiling drum & concentric oculus compression rings
    const ceilingRings: Array<{ radius: number; tube: number; y: number }> = [
      { radius: 13.0, tube: 1.35, y: cy + 8.9 },
      { radius: 9.6, tube: 1.05, y: cy + 9.4 },
      { radius: 6.2, tube: 0.85, y: cy + 9.85 },
      { radius: 4.35, tube: 0.55, y: cy + 10.1 },
    ];
    for (const cr of ceilingRings) {
      const torus = new THREE.TorusGeometry(cr.radius, cr.tube, 14, 56);
      m4.makeRotationX(Math.PI * 0.5);
      m4.setPosition(cx, cr.y, cz);
      addPart(parts, torus, m4);
    }

    // Radial ceiling coffer ribs framing the oculus aperture
    for (let i = 0; i < 12; i++) {
      const ang = (i / 12) * Math.PI * 2;
      const midR = 8.7;
      m4.makeRotationY(-ang);
      m4.setPosition(cx + Math.cos(ang) * midR, cy + 9.55, cz + Math.sin(ang) * midR);
      addPart(parts, new THREE.BoxGeometry(8.4, 0.75, 0.65), m4);
    }

    const rotundaMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(parts)),
      this.basaltMaterial
    );
    rotundaMesh.name = 'Alcove0Rotunda';
    this.group.add(rotundaMesh);

    // Overhead glowing oculus sky aperture disc
    const oculusGeo = this.trackGeo(new THREE.CircleGeometry(4.25, 48));
    this.oculusDiscMesh = new THREE.Mesh(oculusGeo, this.oculusApertureMaterial);
    this.oculusDiscMesh.position.set(cx, cy + 10.25, cz);
    this.oculusDiscMesh.rotation.x = Math.PI * 0.5;
    this.group.add(this.oculusDiscMesh);

    // Translucent volumetric caustic light-beam cone pouring down through floating shards
    const beamHeight = 15.3;
    const beamGeo = this.trackGeo(
      new THREE.CylinderGeometry(4.15, 7.1, beamHeight, 48, 1, true)
    );
    const beamMesh = new THREE.Mesh(beamGeo, this.volumetricBeamMaterial);
    beamMesh.position.set(cx, cy + 10.2 - beamHeight * 0.5, cz);
    beamMesh.renderOrder = 1;
    this.group.add(beamMesh);
  }

  /**
   * Alcove 1 — Hall of Tensegrity [7.5, 1.4, -60]
   * 9 towering rotated monolithic basalt portal frames + gleaming metallic tension rings
   * and diagonal catenary architectural suspension rods.
   */
  private buildAlcove1HallOfTensegrity(): void {
    const [cx, cy, cz] = ALCOVES[1].center;
    const stoneParts: THREE.BufferGeometry[] = [];
    const rodParts: THREE.BufferGeometry[] = [];

    const m4 = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scale = new THREE.Vector3(1, 1, 1);
    const euler = new THREE.Euler();

    const frameCount = 9;
    const zSpan = 24.0; // -48 to -72
    const innerSpan = 16.0;
    const pierW = 1.45;

    for (let i = 0; i < frameCount; i++) {
      const norm = i / (frameCount - 1) - 0.5; // -0.5 .. +0.5
      const fz = cz - norm * zSpan;
      const twist = norm * 0.62; // Progressive architectural torsion along colonnade
      const catenaryY = cy + 0.35 - Math.cos(norm * Math.PI) * 0.55;

      const frameBasis = new THREE.Matrix4()
        .makeTranslation(cx, catenaryY, fz)
        .multiply(new THREE.Matrix4().makeRotationZ(twist));

      const addFrameBar = (w: number, h: number, d: number, lx: number, ly: number): void => {
        pos.set(lx, ly, 0);
        quat.identity();
        m4.compose(pos, quat, scale).premultiply(frameBasis);
        addPart(stoneParts, new THREE.BoxGeometry(w, h, d), m4);
      };

      const half = innerSpan * 0.5 + pierW * 0.5;
      addFrameBar(pierW, 16.4, 1.35, -half, 0);
      addFrameBar(pierW, 16.4, 1.35, half, 0);
      addFrameBar(innerSpan + pierW * 2, 1.45, 1.35, 0, 8.2 - 0.725);
      addFrameBar(innerSpan + pierW * 2, 1.35, 1.35, 0, -8.2 + 0.675);
    }

    // Continuous recessed catwalk promenade beneath the twisted frames
    m4.identity().setPosition(cx, cy - 6.2, cz);
    addPart(stoneParts, new THREE.BoxGeometry(14.5, 0.9, 28.0), m4);

    // 12 diagonal tensioned alloy rods forming an outer hyperboloid tensegrity cage
    const rodCount = 12;
    const cageRadius = 8.15;
    const startVec = new THREE.Vector3();
    const endVec = new THREE.Vector3();
    const midVec = new THREE.Vector3();
    const upAxis = new THREE.Vector3(0, 1, 0);
    const dirVec = new THREE.Vector3();

    for (let i = 0; i < rodCount; i++) {
      const a0 = (i / rodCount) * Math.PI * 2;
      const a1 = a0 + (i % 2 === 0 ? 0.95 : -0.95);

      startVec.set(cx + Math.cos(a0) * cageRadius, cy + Math.sin(a0) * cageRadius, cz + 12.2);
      endVec.set(cx + Math.cos(a1) * cageRadius, cy + Math.sin(a1) * cageRadius, cz - 12.2);

      midVec.addVectors(startVec, endVec).multiplyScalar(0.5);
      dirVec.subVectors(endVec, startVec);
      const len = dirVec.length();
      dirVec.normalize();

      quat.setFromUnitVectors(upAxis, dirVec);
      m4.compose(midVec, quat, scale);
      addPart(rodParts, new THREE.CylinderGeometry(0.055, 0.055, len, 10), m4);
    }

    // Anchor collar nodes along the tensegrity cage
    for (let k = 0; k < 3; k++) {
      const rz = cz + (k - 1) * 7.2;
      for (let s = 0; s < 8; s++) {
        const ang = (s / 8) * Math.PI * 2 + k * 0.4;
        euler.set(0, 0, ang);
        quat.setFromEuler(euler);
        pos.set(cx + Math.cos(ang) * 7.9, cy + Math.sin(ang) * 7.9, rz);
        m4.compose(pos, quat, scale);
        addPart(rodParts, new THREE.BoxGeometry(0.38, 0.16, 0.45), m4);
      }
    }

    const portalsMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(stoneParts)),
      this.basaltMaterial
    );
    portalsMesh.name = 'Alcove1TensegrityPortals';
    this.group.add(portalsMesh);

    const rodsMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(rodParts)),
      this.alloyMaterial
    );
    rodsMesh.name = 'Alcove1TensegrityRods';
    this.group.add(rodsMesh);

    // 3 slowly counter-rotating metallic tension rings
    const ringZOffsets = [7.2, 0.0, -7.2];
    const sharedRingGeo = this.trackGeo(new THREE.TorusGeometry(7.75, 0.095, 16, 72));
    for (let i = 0; i < ringZOffsets.length; i++) {
      const ringMesh = new THREE.Mesh(sharedRingGeo, this.alloyMaterial);
      ringMesh.position.set(cx, cy, cz + ringZOffsets[i]);
      ringMesh.rotation.x = (i - 1) * 0.08;
      this.tensegrityRings.push(ringMesh);
      this.group.add(ringMesh);
    }
  }

  /**
   * Alcove 2 — Caustic Reservoir [-7.0, -0.4, -120]
   * Monumental stepped arches hovering above a vast dark mirror-slate floor basin
   * with TSL procedural dual-wave caustic ripples and low-pressure sodium grazing coves.
   */
  private buildAlcove2CausticReservoir(): void {
    const [cx, cy, cz] = ALCOVES[2].center;
    const stoneParts: THREE.BufferGeometry[] = [];
    const sodiumParts: THREE.BufferGeometry[] = [];
    const m4 = new THREE.Matrix4();

    const basinY = cy - 3.85; // -4.25 world Y

    // Perimeter retaining curbs framing the 30m x 32m mirror-slate basin
    m4.identity().setPosition(cx - 14.8, basinY + 0.25, cz);
    addPart(stoneParts, new THREE.BoxGeometry(1.4, 0.85, 31.0), m4);
    m4.identity().setPosition(cx + 14.8, basinY + 0.25, cz);
    addPart(stoneParts, new THREE.BoxGeometry(1.4, 0.85, 31.0), m4);

    // 7 monumental stepped cantilevered arches hovering 0.75m above the mirror plane
    const archCount = 7;
    for (let i = 0; i < archCount; i++) {
      const az = cz + 12.0 - i * 4.0;
      const hoverBaseY = basinY + 0.75;

      // Stepped hovering haunch piers (left & right) — never touching the mirror surface!
      for (const side of [-1, 1]) {
        // Outer massive pier suspended from upper spandrel beam
        m4.identity().setPosition(cx + side * 12.2, hoverBaseY + 6.8, az);
        addPart(stoneParts, new THREE.BoxGeometry(2.1, 13.6, 1.55), m4);

        // Stepped corbel tiers stepping inward toward crown
        m4.identity().setPosition(cx + side * 10.2, hoverBaseY + 10.4, az);
        addPart(stoneParts, new THREE.BoxGeometry(2.4, 4.6, 1.4), m4);

        m4.identity().setPosition(cx + side * 7.8, hoverBaseY + 12.1, az);
        addPart(stoneParts, new THREE.BoxGeometry(3.0, 2.5, 1.25), m4);

        // Warm low-pressure sodium grazing light bar tucked under each hovering pier base
        m4.identity().setPosition(cx + side * 12.0, hoverBaseY + 0.04, az);
        addPart(sodiumParts, new THREE.BoxGeometry(1.5, 0.09, 1.2), m4);
      }

      // Stepped keystone crown lintel
      m4.identity().setPosition(cx, hoverBaseY + 13.1, az);
      addPart(stoneParts, new THREE.BoxGeometry(13.6, 1.45, 1.55), m4);
    }

    // Longitudinal upper gallery tie-beams linking the hovering arches
    for (const side of [-1, 1]) {
      m4.identity().setPosition(cx + side * 12.4, basinY + 13.2, cz);
      addPart(stoneParts, new THREE.BoxGeometry(1.6, 1.8, 27.5), m4);
    }

    const archesMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(stoneParts)),
      this.basaltMaterial
    );
    archesMesh.name = 'Alcove2HoveringSteppedArches';
    this.group.add(archesMesh);

    const sodiumCovesMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(sodiumParts)),
      this.sodiumCoveMaterial
    );
    sodiumCovesMesh.name = 'Alcove2SodiumGrazingCoves';
    this.group.add(sodiumCovesMesh);

    // Vast dark specular mirror-slate basin floor
    const basinGeo = this.trackGeo(new THREE.PlaneGeometry(28.5, 30.5, 1, 1));
    const basinMesh = new THREE.Mesh(basinGeo, this.reservoirSlateMaterial);
    basinMesh.rotation.x = -Math.PI * 0.5;
    basinMesh.position.set(cx, basinY, cz);
    basinMesh.name = 'Alcove2CausticBasin';
    this.group.add(basinMesh);
  }

  /**
   * Alcove 3 — Acoustic Vault [5.5, 2.2, -180]
   * Soaring parabolic cathedral rib arches, longitudinal acoustic coffer baffles,
   * and concentric suspended harmonic rings pulsing with uAudioLevel & phase waves.
   */
  private buildAlcove3AcousticVault(): void {
    const [cx, cy, cz] = ALCOVES[3].center;
    const stoneParts: THREE.BufferGeometry[] = [];

    const m4 = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    const quat = new THREE.Quaternion();
    const scale = new THREE.Vector3(1, 1, 1);
    const upAxis = new THREE.Vector3(0, 1, 0);
    const segDir = new THREE.Vector3();
    const p0 = new THREE.Vector3();
    const p1 = new THREE.Vector3();

    const ribCount = 8;
    const segmentsPerArch = 16;
    const halfWidth = 11.4;
    const crownHeight = 12.2;
    const baseHeight = -6.2;

    // Parabolic profile y(x) = crown - k * x^2
    const evalParabolaY = (localX: number): number => {
      const u = localX / halfWidth;
      return cy + crownHeight - (crownHeight - baseHeight) * (u * u);
    };

    for (let r = 0; r < ribCount; r++) {
      const rz = cz + 12.6 - r * 3.6;

      for (let s = 0; s < segmentsPerArch; s++) {
        const x0 = -halfWidth + (s / segmentsPerArch) * (halfWidth * 2);
        const x1 = -halfWidth + ((s + 1) / segmentsPerArch) * (halfWidth * 2);
        p0.set(cx + x0, evalParabolaY(x0), rz);
        p1.set(cx + x1, evalParabolaY(x1), rz);

        pos.addVectors(p0, p1).multiplyScalar(0.5);
        segDir.subVectors(p1, p0);
        const segLen = segDir.length() + 0.18;
        segDir.normalize();

        quat.setFromUnitVectors(upAxis, segDir);
        m4.compose(pos, quat, scale);
        addPart(stoneParts, new THREE.BoxGeometry(1.15, segLen, 1.35), m4);
      }
    }

    // Longitudinal acoustic coffer purlins running along the parabolic vault shell
    const purlinFractions = [-0.78, -0.52, -0.26, 0.0, 0.26, 0.52, 0.78];
    for (const pf of purlinFractions) {
      const lx = pf * halfWidth;
      const py = evalParabolaY(lx) + 0.22;
      m4.identity().setPosition(cx + lx, py, cz);
      addPart(stoneParts, new THREE.BoxGeometry(0.65, 0.75, 26.8), m4);
    }

    // Stepped acoustic resonator floor deck
    m4.identity().setPosition(cx, cy + baseHeight - 0.35, cz);
    addPart(stoneParts, new THREE.BoxGeometry(23.5, 0.85, 27.2), m4);

    const vaultMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(stoneParts)),
      this.basaltMaterial
    );
    vaultMesh.name = 'Alcove3ParabolicCathedralVault';
    this.group.add(vaultMesh);

    // 5 concentric suspended harmonic rings along the acoustic focal axis
    const harmonicConfigs: Array<{ radius: number; zOffset: number }> = [
      { radius: 7.4, zOffset: 7.6 },
      { radius: 8.6, zOffset: 3.8 },
      { radius: 9.4, zOffset: 0.0 },
      { radius: 8.6, zOffset: -3.8 },
      { radius: 7.4, zOffset: -7.6 },
    ];

    for (const cfg of harmonicConfigs) {
      const ringGeo = this.trackGeo(new THREE.TorusGeometry(cfg.radius, 0.075, 14, 72));
      const ringMesh = new THREE.Mesh(ringGeo, this.harmonicEmissiveMaterial);
      ringMesh.position.set(cx, cy + 0.2, cz + cfg.zOffset);
      this.harmonicRings.push(ringMesh);
      this.group.add(ringMesh);
    }
  }

  /**
   * Alcove 4 — Weightless Horizon [0, 1.0, -240]
   * Cantilevered stone sanctuary terrace opening onto concentric celestial horizon rings
   * surrounding a tall, slowly rotating faceted dichroic monolith centerpiece.
   */
  private buildAlcove4WeightlessHorizon(): void {
    const [cx, cy, cz] = ALCOVES[4].center;
    const stoneParts: THREE.BufferGeometry[] = [];
    const m4 = new THREE.Matrix4();

    // Cantilevered stepped basalt terrace extending from Corridor 3->4 exit (-218) toward -232
    m4.identity().setPosition(cx, cy - 4.4, -223.5);
    addPart(stoneParts, new THREE.BoxGeometry(15.5, 1.1, 13.5), m4);

    m4.identity().setPosition(cx, cy - 4.85, -227.5);
    addPart(stoneParts, new THREE.BoxGeometry(11.2, 0.9, 10.5), m4);

    // Tapered cantilevered prow overlooking the orbital abyss
    const prowGeo = new THREE.CylinderGeometry(3.8, 5.4, 0.85, 6);
    m4.makeRotationY(Math.PI / 6).setPosition(cx, cy - 4.2, -230.5);
    addPart(stoneParts, prowGeo, m4);

    // Sweeping low open-air curved sanctuary parapet wings framing the horizon
    const wingRadius = 18.8;
    const wingAngles = [
      0.58, 0.86, 1.14, 1.42, 1.72,
      -0.58, -0.86, -1.14, -1.42, -1.72,
    ];
    for (const ang of wingAngles) {
      const wx = cx + Math.sin(ang) * wingRadius;
      const wz = cz + Math.cos(ang) * wingRadius;
      const pillarH = 11.5 - Math.abs(Math.cos(ang)) * 3.5;
      m4.makeRotationY(ang).setPosition(wx, cy - 4.5 + pillarH * 0.5, wz);
      addPart(stoneParts, new THREE.BoxGeometry(1.35, pillarH, 2.2), m4);
    }

    // Floating sunken basalt plinth ring anchoring the Dichroic Monolith at z = -244.5
    const monolithZ = cz - 4.5;
    const plinthTorus = new THREE.TorusGeometry(4.6, 0.68, 16, 64);
    m4.makeRotationX(Math.PI * 0.5).setPosition(cx, cy - 5.2, monolithZ);
    addPart(stoneParts, plinthTorus, m4);

    const outerSanctuaryRing = new THREE.TorusGeometry(15.6, 0.42, 12, 80);
    m4.makeRotationX(Math.PI * 0.5).setPosition(cx, cy - 5.6, cz - 2.0);
    addPart(stoneParts, outerSanctuaryRing, m4);

    const sanctuaryMesh = new THREE.Mesh(
      this.trackGeo(mergeStaticGeometries(stoneParts)),
      this.basaltMaterial
    );
    sanctuaryMesh.name = 'Alcove4CantileveredSanctuary';
    this.group.add(sanctuaryMesh);

    // Upward-glowing light well disc nested inside the monolith plinth
    const wellGeo = this.trackGeo(new THREE.RingGeometry(1.6, 4.1, 48));
    this.monolithPlinthGlow = new THREE.Mesh(wellGeo, this.harmonicEmissiveMaterial);
    this.monolithPlinthGlow.rotation.x = -Math.PI * 0.5;
    this.monolithPlinthGlow.position.set(cx, cy - 5.05, monolithZ);
    this.group.add(this.monolithPlinthGlow);

    // Concentric gimbaled celestial horizon rings
    const horizonSpecs: Array<{
      radius: number;
      tube: number;
      tiltX: number;
      tiltZ: number;
      emissive: boolean;
    }> = [
      { radius: 13.6, tube: 0.085, tiltX: 1.24, tiltZ: 0.16, emissive: true },
      { radius: 17.8, tube: 0.105, tiltX: 0.52, tiltZ: -0.26, emissive: false },
      { radius: 22.4, tube: 0.09, tiltX: 1.4, tiltZ: 0.1, emissive: true },
    ];

    for (const spec of horizonSpecs) {
      const hGeo = this.trackGeo(new THREE.TorusGeometry(spec.radius, spec.tube, 14, 96));
      const hMesh = new THREE.Mesh(
        hGeo,
        spec.emissive ? this.harmonicEmissiveMaterial : this.alloyMaterial
      );
      hMesh.position.set(cx, cy + 0.35, monolithZ);
      hMesh.rotation.set(spec.tiltX, 0, spec.tiltZ);
      this.horizonRings.push(hMesh);
      this.horizonBaseTilts.push({ x: spec.tiltX, z: spec.tiltZ });
      this.group.add(hMesh);
    }

    // Tall, slowly rotating faceted dichroic monolith centerpiece
    const monolithGeo = this.trackGeo(createDichroicMonolithGeometry());
    this.monolithMesh = new THREE.Mesh(monolithGeo, this.dichroicMonolithMaterial);
    this.monolithMesh.position.set(cx, cy + 0.5, monolithZ);
    this.monolithMesh.name = 'Alcove4DichroicMonolith';
    this.group.add(this.monolithMesh);
  }

  applyLightingPreset(preset: LightingPreset): void {
    this.currentPreset = preset;

    this.backgroundColor.set(preset.backgroundHex);
    this.scene.background = this.backgroundColor;

    this.fog.color.set(preset.fogHex);
    this.fog.density = preset.fogDensity;

    this.hemiLight.color.set(preset.keyLightHex);
    this.hemiLight.groundColor.set(preset.backgroundHex);
    this.hemiLight.intensity = preset.fillIntensity * 0.55;

    this.keyDirLight.color.set(preset.keyLightHex);
    this.keyDirLight.intensity = preset.keyIntensity * 0.85;

    this.rimDirLight.color.set(preset.rimLightHex);
    this.rimDirLight.intensity = preset.rimIntensity * 0.65;

    // Update TSL uniforms in linear working RGB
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

    const primaryColor = this.srgbHelper.clone();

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

    const secondaryColor = this.srgbHelper.clone();

    // Derive deep basalt stone undertone from preset background + subtle cool/warm mineral balance
    this.srgbHelper.set(preset.backgroundHex);
    this.uStoneTint.value.set(
      this.srgbHelper.r * 2.4 + 0.036,
      this.srgbHelper.g * 2.4 + 0.042,
      this.srgbHelper.b * 2.4 + 0.054
    );

    // Harmonize each chamber's focal PointLight between its curatorial accent and the active preset
    for (let i = 0; i < this.alcoveLights.length; i++) {
      const light = this.alcoveLights[i];
      const baseAccent = this.alcoveBaseColors[i];
      const presetTarget = i === 2 ? secondaryColor : primaryColor;
      light.color.copy(baseAccent).lerp(presetTarget, 0.58);
    }
  }

  update(
    elapsed: number,
    scrollProgress: number,
    scrollVelocity: number,
    audioLevel: number
  ): void {
    const clampedAudio = THREE.MathUtils.clamp(audioLevel, 0, 1.5);
    this.uElapsed.value = elapsed;
    this.uAudioLevel.value = clampedAudio;
    this.uScrollProgress.value = scrollProgress;
    this.uScrollVelocity.value = scrollVelocity;

    // 1. Rotate & levitate Chamber V Dichroic Monolith centerpiece + celestial horizon rings
    if (this.monolithMesh) {
      this.monolithMesh.rotation.y = elapsed * 0.17;
      this.monolithMesh.rotation.z = Math.sin(elapsed * 0.35) * 0.035;
      this.monolithMesh.position.y = ALCOVES[4].center[1] + 0.5 + Math.sin(elapsed * 0.72) * 0.22;
    }

    if (this.monolithPlinthGlow) {
      this.monolithPlinthGlow.rotation.z = -elapsed * 0.12;
    }

    for (let i = 0; i < this.horizonRings.length; i++) {
      const ring = this.horizonRings[i];
      const baseTilt = this.horizonBaseTilts[i];
      const dir = i % 2 === 0 ? 1 : -1;
      ring.rotation.x = baseTilt.x + Math.cos(elapsed * 0.22 + i) * 0.04;
      ring.rotation.y = elapsed * (0.045 + i * 0.018) * dir;
      ring.rotation.z = baseTilt.z + Math.sin(elapsed * 0.25 + i) * 0.05;
    }

    // 2. Counter-rotate Chamber II Tensegrity tension rings
    for (let i = 0; i < this.tensegrityRings.length; i++) {
      const ring = this.tensegrityRings[i];
      const dir = i % 2 === 0 ? 1 : -1;
      ring.rotation.z = elapsed * 0.11 * dir + i * 0.5;
    }

    // 3. Subtle modal breathing on Chamber IV Acoustic Vault harmonic rings
    for (let i = 0; i < this.harmonicRings.length; i++) {
      const ring = this.harmonicRings[i];
      const modalPulse =
        1.0 + Math.sin(elapsed * 1.8 - i * 0.75) * (0.008 + clampedAudio * 0.032);
      ring.scale.setScalar(modalPulse);
      ring.rotation.z = Math.sin(elapsed * 0.4 + i * 0.6) * 0.06;
    }

    // 4. Dynamic curatorial light breathing focused around the viewer's current scroll position
    const continuousAlcove = THREE.MathUtils.clamp(scrollProgress, 0, 1) * (ALCOVES.length - 1);
    const baseKeyScale = this.currentPreset.keyIntensity / 3.2;

    for (let i = 0; i < this.alcoveLights.length; i++) {
      const dist = Math.abs(continuousAlcove - i);
      const proximity = Math.max(0, 1 - dist * 0.55);
      const lightPulse = 1.0 + Math.sin(elapsed * 1.1 + i * 1.4) * 0.07;
      const audioBoost = i === 3 ? clampedAudio * 2.4 : clampedAudio * 0.75;
      this.alcoveLights[i].intensity =
        (2.5 + proximity * 2.35 + audioBoost) * baseKeyScale * lightPulse;
    }
  }

  dispose(): void {
    for (const geo of this.geometries) {
      geo.dispose();
    }
    this.geometries.length = 0;

    for (const mat of this.materials) {
      mat.dispose();
    }
    this.materials.length = 0;

    this.scene.remove(this.group);
    this.group.clear();
  }
}
