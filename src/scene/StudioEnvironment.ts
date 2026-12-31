import * as THREE from 'three/webgpu';
import { LIGHTING_PRESETS } from '../data/alcoves';
import type { LightingPreset } from '../types/engine';

/**
 * Generates an offscreen high-contrast procedural architectural studio environment
 * baked via PMREMGenerator so mirror-chrome and borosilicate glass shards capture
 * razor-sharp specular softbox reflections, dichroic grazing bands, and obsidian structural ribs.
 */
export function generateStudioEnvironment(
  renderer: THREE.WebGPURenderer,
  preset: LightingPreset = LIGHTING_PRESETS['dichroic-obsidian']
): THREE.RenderTarget {
  const studioScene = new THREE.Scene();

  const tempGeometries: THREE.BufferGeometry[] = [];
  const tempMaterials: THREE.Material[] = [];

  const trackGeo = <T extends THREE.BufferGeometry>(geo: T): T => {
    tempGeometries.push(geo);
    return geo;
  };

  const makeHdrBasicMat = (
    baseColor: THREE.Color,
    intensity: number,
    side: THREE.Side = THREE.DoubleSide
  ): THREE.MeshBasicMaterial => {
    const hdrColor = baseColor.clone().multiplyScalar(intensity);
    const mat = new THREE.MeshBasicMaterial({
      color: hdrColor,
      side,
      toneMapped: false,
    });
    tempMaterials.push(mat);
    return mat;
  };

  const bgColor = new THREE.Color(preset.backgroundHex);
  studioScene.background = bgColor.clone().multiplyScalar(0.35);

  const keyColor = new THREE.Color(preset.keyLightHex);
  const rimColor = new THREE.Color(preset.rimLightHex);
  const fillColor = new THREE.Color(preset.fillLightHex);
  const causticPrimary = new THREE.Color().setRGB(
    preset.causticPrimaryRgb[0],
    preset.causticPrimaryRgb[1],
    preset.causticPrimaryRgb[2],
    THREE.SRGBColorSpace
  );
  const causticSecondary = new THREE.Color().setRGB(
    preset.causticSecondaryRgb[0],
    preset.causticSecondaryRgb[1],
    preset.causticSecondaryRgb[2],
    THREE.SRGBColorSpace
  );
  const obsidianColor = new THREE.Color('#020306');

  // 1. Dark architectural enclosure shell for deep contrast between reflection strips
  const shellMesh = new THREE.Mesh(
    trackGeo(new THREE.SphereGeometry(42, 32, 20)),
    makeHdrBasicMat(bgColor, 0.3, THREE.BackSide)
  );
  studioScene.add(shellMesh);

  // 2. Overhead Alabaster Oculus Disc & Concentric Halo Ring
  const oculusDisc = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(8.5, 48)),
    makeHdrBasicMat(keyColor, 4.6)
  );
  oculusDisc.position.set(0, 25, 0);
  oculusDisc.rotation.x = Math.PI * 0.5;
  studioScene.add(oculusDisc);

  const oculusHalo = new THREE.Mesh(
    trackGeo(new THREE.RingGeometry(10.2, 13.4, 48)),
    makeHdrBasicMat(causticPrimary, 2.2)
  );
  oculusHalo.position.set(0, 24.4, 0);
  oculusHalo.rotation.x = Math.PI * 0.5;
  studioScene.add(oculusHalo);

  // Cross-mullion obsidian ribs across the overhead oculus so upward facets split cleanly
  const oculusRibGeo = trackGeo(new THREE.BoxGeometry(28, 0.5, 0.85));
  const obsidianMat = makeHdrBasicMat(obsidianColor, 0.12);
  for (let i = 0; i < 3; i++) {
    const rib = new THREE.Mesh(oculusRibGeo, obsidianMat);
    rib.position.set(0, 23.6, 0);
    rib.rotation.y = (i * Math.PI) / 3;
    studioScene.add(rib);
  }

  // 3. Sharp Cold Beryl / Cyan Grazing Softbox Panels
  const grazingStripTallGeo = trackGeo(new THREE.PlaneGeometry(5.2, 26));
  const grazingStripWideGeo = trackGeo(new THREE.PlaneGeometry(18, 2.8));

  const coldPanelConfigs: Array<{
    pos: [number, number, number];
    look: [number, number, number];
    intensity: number;
    wide?: boolean;
  }> = [
    { pos: [-26, 4, -10], look: [0, 2, 0], intensity: 3.9 },
    { pos: [25, 6, 9], look: [0, 3, 0], intensity: 3.5 },
    { pos: [-16, 11, 22], look: [0, 4, 0], intensity: 2.9, wide: true },
    { pos: [14, -5, -24], look: [0, 0, 0], intensity: 3.1, wide: true },
  ];

  for (const cfg of coldPanelConfigs) {
    const panelColor = rimColor.clone().lerp(causticPrimary, 0.5);
    const mesh = new THREE.Mesh(
      cfg.wide ? grazingStripWideGeo : grazingStripTallGeo,
      makeHdrBasicMat(panelColor, cfg.intensity)
    );
    mesh.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
    mesh.lookAt(cfg.look[0], cfg.look[1], cfg.look[2]);
    studioScene.add(mesh);
  }

  // 4. Warm Amber / Low-Pressure Sodium Strip Accents
  const sodiumSlitGeo = trackGeo(new THREE.PlaneGeometry(2.4, 24));
  const sodiumHorizonGeo = trackGeo(new THREE.PlaneGeometry(22, 1.65));

  const warmPanelConfigs: Array<{
    pos: [number, number, number];
    look: [number, number, number];
    intensity: number;
    horizontal?: boolean;
  }> = [
    { pos: [26, 2, -14], look: [0, 1, 0], intensity: 3.4 },
    { pos: [-24, -2, 15], look: [0, 0, 0], intensity: 2.85 },
    { pos: [0, -7, -28], look: [0, 0, 0], intensity: 2.6, horizontal: true },
    { pos: [3, 13, 26], look: [0, 2, 0], intensity: 2.25, horizontal: true },
  ];

  for (const cfg of warmPanelConfigs) {
    const sodiumColor = fillColor.clone().lerp(causticSecondary, 0.65);
    const mesh = new THREE.Mesh(
      cfg.horizontal ? sodiumHorizonGeo : sodiumSlitGeo,
      makeHdrBasicMat(sodiumColor, cfg.intensity)
    );
    mesh.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
    mesh.lookAt(cfg.look[0], cfg.look[1], cfg.look[2]);
    studioScene.add(mesh);
  }

  // 5. Dark Obsidian Structural Louver Ribs for High-Contrast Metallic Reflection Bands
  const verticalRibGeo = trackGeo(new THREE.BoxGeometry(1.3, 34, 1.3));
  const ribCount = 12;
  const ribRadius = 21.5;
  for (let i = 0; i < ribCount; i++) {
    const angle = (i / ribCount) * Math.PI * 2 + 0.18;
    const rib = new THREE.Mesh(verticalRibGeo, obsidianMat);
    rib.position.set(Math.cos(angle) * ribRadius, 0, Math.sin(angle) * ribRadius);
    rib.rotation.y = -angle;
    studioScene.add(rib);
  }

  const equatorialBand = new THREE.Mesh(
    trackGeo(new THREE.TorusGeometry(22.5, 0.65, 12, 64)),
    obsidianMat
  );
  equatorialBand.rotation.x = Math.PI * 0.5;
  equatorialBand.position.y = -1.5;
  studioScene.add(equatorialBand);

  // 6. Subtle Specular Nadir Basin Bounce
  const nadirColor = bgColor.clone().lerp(causticPrimary, 0.35);
  const nadirDisc = new THREE.Mesh(
    trackGeo(new THREE.CircleGeometry(18, 40)),
    makeHdrBasicMat(nadirColor, 0.65)
  );
  nadirDisc.position.set(0, -26, 0);
  nadirDisc.rotation.x = -Math.PI * 0.5;
  studioScene.add(nadirDisc);

  // Bake procedural studio into PMREM cubemap target
  const pmrem = new THREE.PMREMGenerator(renderer);
  const target = pmrem.fromScene(studioScene, 0.035);

  for (const geo of tempGeometries) {
    geo.dispose();
  }
  for (const mat of tempMaterials) {
    mat.dispose();
  }
  pmrem.dispose();

  return target as unknown as THREE.RenderTarget;
}
