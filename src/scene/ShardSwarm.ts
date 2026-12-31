import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  dot,
  float,
  mix,
  normalView,
  normalWorld,
  positionLocal,
  positionViewDirection,
  positionWorld,
  pow,
  sin,
  uniform,
  vec3,
} from 'three/tsl';
import { LIGHTING_PRESETS } from '../data/alcoves';
import { FLOATS_PER_SHARD, MAX_SHARDS, type LightingPreset } from '../types/engine';

const INSTANCES_PER_MESH = Math.ceil(MAX_SHARDS / 2) + 2; // 802

/**
 * Sculpts a sharp, flat-faceted asymmetric architectural crystal splinter
 * for the even-indexed mirror-chrome shards. Non-indexed faces with recomputed
 * vertex normals ensure every facet catches razor-sharp studio specular reflections.
 */
function createChromeSplinterGeometry(): THREE.BufferGeometry {
  const radialSegments = 6;
  const heightSegments = 4;
  const base = new THREE.CylinderGeometry(
    0.11,
    0.26,
    1.72,
    radialSegments,
    heightSegments,
    false
  );

  const nonIndexed = base.toNonIndexed();
  base.dispose();

  const posAttr = nonIndexed.getAttribute('position') as THREE.BufferAttribute;
  const v = new THREE.Vector3();

  for (let i = 0; i < posAttr.count; i++) {
    v.fromBufferAttribute(posAttr, i);

    const normY = v.y / 0.86; // roughly -1..1
    const angle = Math.atan2(v.z, v.x);

    if (normY > 0.88) {
      // Chiseled asymmetric upper apex
      v.x = 0.035;
      v.z = -0.025;
      v.y = 0.96;
    } else if (normY < -0.88) {
      // Skewed basal tip
      v.x = -0.03;
      v.z = 0.028;
      v.y = -0.92;
    } else {
      // Asymmetric architectural ridge faceting
      const facetScale = 1.0 + 0.24 * Math.cos(angle * 2.0 + 0.6) + 0.12 * Math.sin(angle * 3.0);
      const waistTaper = 1.0 - 0.22 * normY * normY;
      v.x *= facetScale * waistTaper * 1.18;
      v.z *= facetScale * waistTaper * 0.82;
      // Diagonal shear along splinter spine
      v.x += normY * 0.055;
      v.y += Math.cos(angle * 2.0) * 0.045;
    }

    posAttr.setXYZ(i, v.x, v.y, v.z);
  }

  posAttr.needsUpdate = true;
  nonIndexed.computeVertexNormals();
  nonIndexed.computeBoundingSphere();
  return nonIndexed;
}

/**
 * Sculpts a beveled optical borosilicate prism polyhedron for the odd-indexed
 * glass shards, maximizing chamfered edge facets for Fresnel & thin-film iridescence.
 */
function createBorosilicatePrismGeometry(): THREE.BufferGeometry {
  const sides = 6;
  // Ring profiles: [y, radiusX, radiusZ, twistRad]
  const rings: Array<[number, number, number, number]> = [
    [0.68, 0.0, 0.0, 0.0], // Crown apex point
    [0.54, 0.22, 0.17, 0.08], // Upper beveled table crown
    [0.24, 0.42, 0.33, 0.14], // Upper girdle bevel
    [-0.24, 0.44, 0.34, -0.08], // Lower girdle bevel
    [-0.54, 0.20, 0.16, -0.14], // Lower pavilion chamfer
    [-0.70, 0.0, 0.0, 0.0], // Pavilion tip
  ];

  const positions: number[] = [];
  const uvs: number[] = [];

  const ringVertex = (ringIdx: number, segIdx: number): [number, number, number] => {
    const [ry, rx, rz, twist] = rings[ringIdx];
    if (rx === 0 && rz === 0) {
      return [0, ry, 0];
    }
    const theta = ((segIdx % sides) / sides) * Math.PI * 2 + twist;
    // Slight asymmetric prism cut so opposing faces have varied dihedral angles
    const asym = 1.0 + 0.14 * Math.sin(theta * 2.0 + 0.4);
    return [Math.cos(theta) * rx * asym, ry, Math.sin(theta) * rz * asym];
  };

  const pushTri = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    ua: [number, number],
    ub: [number, number],
    uc: [number, number]
  ): void => {
    positions.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    uvs.push(ua[0], ua[1], ub[0], ub[1], uc[0], uc[1]);
  };

  for (let r = 0; r < rings.length - 1; r++) {
    const vTop = 1 - r / (rings.length - 1);
    const vBot = 1 - (r + 1) / (rings.length - 1);

    for (let s = 0; s < sides; s++) {
      const u0 = s / sides;
      const u1 = (s + 1) / sides;

      const p00 = ringVertex(r, s);
      const p01 = ringVertex(r, s + 1);
      const p10 = ringVertex(r + 1, s);
      const p11 = ringVertex(r + 1, s + 1);

      if (r === 0) {
        // Top cap triangles
        pushTri(p00, p10, p11, [0.5, 1.0], [u0, vBot], [u1, vBot]);
      } else if (r === rings.length - 2) {
        // Bottom pavilion triangles
        pushTri(p00, p10, p01, [u0, vTop], [0.5, 0.0], [u1, vTop]);
      } else {
        // Beveled prism quad split into 2 crisp flat triangles
        pushTri(p00, p10, p11, [u0, vTop], [u0, vBot], [u1, vBot]);
        pushTri(p00, p11, p01, [u0, vTop], [u1, vBot], [u1, vTop]);
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * Dual-instanced 120fps shard swarm rendering up to 1,600 physically simulated
 * mirror-chrome splinters (even indices) and dichroic borosilicate glass prisms (odd indices).
 */
export class ShardSwarm {
  readonly group: THREE.Group;

  private readonly chromeGeometry: THREE.BufferGeometry;
  private readonly glassGeometry: THREE.BufferGeometry;
  private readonly chromeMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly glassMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly chromeMesh: THREE.InstancedMesh;
  private readonly glassMesh: THREE.InstancedMesh;

  // TSL uniforms updated dynamically via applyLightingPreset & updateTime
  private readonly uCausticPrimary = uniform(new THREE.Vector3(0.408, 0.71, 0.788));
  private readonly uCausticSecondary = uniform(new THREE.Vector3(0.847, 0.604, 0.357));
  private readonly uElapsed = uniform(0);
  private readonly uAudioLevel = uniform(0);

  // Zero-allocation scratch math objects for per-frame buffer unpacking
  private readonly dummyPos = new THREE.Vector3();
  private readonly dummyQuat = new THREE.Quaternion();
  private readonly dummyScale = new THREE.Vector3();
  private readonly dummyMat = new THREE.Matrix4();
  private readonly srgbHelper = new THREE.Color();

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'AetheriumShardSwarm';

    this.chromeGeometry = createChromeSplinterGeometry();
    this.glassGeometry = createBorosilicatePrismGeometry();

    // 1. Even Indices -> Mirror Chrome Shards
    this.chromeMaterial = new THREE.MeshPhysicalNodeMaterial({
      color: new THREE.Color('#e3e9f0'),
      metalness: 1.0,
      roughness: 0.045,
      clearcoat: 0.6,
      clearcoatRoughness: 0.05,
      envMapIntensity: 1.55,
    });

    const chromeViewDot = abs(dot(normalView, positionViewDirection));
    const chromeRimFresnel = pow(clamp(float(1.0).sub(chromeViewDot), 0.0, 1.0), 3.2);
    const chromeAudioPulse = float(1.0).add(this.uAudioLevel.mul(0.85));

    this.chromeMaterial.colorNode = mix(
      vec3(0.84, 0.88, 0.93),
      mix(vec3(0.94, 0.97, 1.0), this.uCausticPrimary, 0.35),
      chromeRimFresnel
    );
    this.chromeMaterial.emissiveNode = this.uCausticPrimary
      .mul(chromeRimFresnel)
      .mul(float(0.36).mul(chromeAudioPulse));

    // 2. Odd Indices -> 120fps Dichroic Borosilicate Glass Shards (Safeguard #3: NO transmission!)
    this.glassMaterial = new THREE.MeshPhysicalNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      roughness: 0.04,
      metalness: 0.1,
      clearcoat: 1.0,
      clearcoatRoughness: 0.02,
      envMapIntensity: 1.85,
    });

    const viewCos = abs(dot(normalView, positionViewDirection));
    const glassFresnel = pow(clamp(float(1.0).sub(viewCos), 0.0, 1.0), 2.6);

    // View- and orientation-dependent thin-film chromatic interference phase
    const filmPhase = viewCos
      .mul(7.2)
      .add(dot(normalWorld, vec3(0.577, 0.577, 0.577)).mul(2.5))
      .add(positionLocal.y.mul(1.8))
      .add(positionWorld.y.mul(0.16))
      .add(this.uElapsed.mul(0.38));
    const filmMix = sin(filmPhase).mul(0.5).add(0.5);
    const thinFilmTint = mix(this.uCausticPrimary, this.uCausticSecondary, filmMix);

    // High-order spectral highlight on extreme grazing bevels
    const spectralCrest = pow(glassFresnel, 1.85);
    const prismaticEdge = mix(thinFilmTint, vec3(0.92, 0.96, 1.0), spectralCrest.mul(0.38));

    const coreGlassTint = mix(vec3(0.05, 0.085, 0.12), this.uCausticPrimary.mul(0.42), 0.48);
    this.glassMaterial.colorNode = mix(coreGlassTint, prismaticEdge, glassFresnel);

    // Crystalline internal audio resonance + thin-film caustic rim emission
    const harmonicWave = sin(positionLocal.y.mul(4.5).sub(this.uElapsed.mul(2.4)))
      .mul(0.5)
      .add(0.5);
    const audioCrystallineGlow = mix(this.uCausticPrimary, this.uCausticSecondary, harmonicWave)
      .mul(this.uAudioLevel)
      .mul(float(0.42).add(harmonicWave.mul(0.34)));

    this.glassMaterial.emissiveNode = prismaticEdge
      .mul(glassFresnel.mul(0.68))
      .add(audioCrystallineGlow);

    // Fresnel-modulated glass opacity: 0.22 core -> 0.92 bright glass edges
    this.glassMaterial.opacityNode = clamp(
      mix(float(0.22), float(0.92), glassFresnel).add(this.uAudioLevel.mul(0.06)),
      0.22,
      0.94
    );

    this.chromeMesh = new THREE.InstancedMesh(
      this.chromeGeometry,
      this.chromeMaterial,
      INSTANCES_PER_MESH
    );
    this.chromeMesh.frustumCulled = false;
    this.chromeMesh.count = 0;
    this.chromeMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    this.glassMesh = new THREE.InstancedMesh(
      this.glassGeometry,
      this.glassMaterial,
      INSTANCES_PER_MESH
    );
    this.glassMesh.frustumCulled = false;
    this.glassMesh.count = 0;
    this.glassMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    // Render glass right after opaque chrome & vault geometry for crisp alpha compositing
    this.glassMesh.renderOrder = 2;

    this.group.add(this.chromeMesh, this.glassMesh);

    this.applyLightingPreset(LIGHTING_PRESETS['dichroic-obsidian']);
  }

  updateFromBuffer(buffer: Float32Array, totalCount: number): void {
    const maxReadable = Math.floor(buffer.length / FLOATS_PER_SHARD);
    const clampedCount = Math.max(0, Math.min(totalCount, MAX_SHARDS, maxReadable));

    for (let i = 0; i < clampedCount; i++) {
      const offset = i * FLOATS_PER_SHARD;

      this.dummyPos.set(buffer[offset], buffer[offset + 1], buffer[offset + 2]);
      this.dummyQuat.set(
        buffer[offset + 3],
        buffer[offset + 4],
        buffer[offset + 5],
        buffer[offset + 6]
      );
      const scale = buffer[offset + 7];
      this.dummyScale.set(scale, scale, scale);

      this.dummyMat.compose(this.dummyPos, this.dummyQuat, this.dummyScale);

      const meshIndex = i >> 1;
      if ((i & 1) === 0) {
        this.chromeMesh.setMatrixAt(meshIndex, this.dummyMat);
      } else {
        this.glassMesh.setMatrixAt(meshIndex, this.dummyMat);
      }
    }

    this.chromeMesh.count = (clampedCount + 1) >> 1;
    this.glassMesh.count = clampedCount >> 1;
    this.chromeMesh.instanceMatrix.needsUpdate = true;
    this.glassMesh.instanceMatrix.needsUpdate = true;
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

  updateTime(elapsed: number, audioLevel: number): void {
    this.uElapsed.value = elapsed;
    this.uAudioLevel.value = THREE.MathUtils.clamp(audioLevel, 0, 1.5);
  }

  dispose(): void {
    this.chromeGeometry.dispose();
    this.glassGeometry.dispose();
    this.chromeMaterial.dispose();
    this.glassMaterial.dispose();
    this.chromeMesh.dispose();
    this.glassMesh.dispose();
    this.group.clear();
  }
}
