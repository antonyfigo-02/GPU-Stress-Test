import * as THREE from 'three/webgpu';
import {
  Fn,
  uniform,
  uniformTexture,
  pass,
  screenUV,
  vec2,
  vec3,
  vec4,
  float,
  mix,
  smoothstep,
  clamp,
  sin,
  length,
  max,
  pow,
  abs,
  exp,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import type { LightingPreset, ViscosityPreset } from '../../types/engine';

export interface PostPipelineOptions {
  renderer: THREE.WebGPURenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  fluidTexture: THREE.Texture;
  headlineTexture: THREE.Texture;
  lightingPreset: LightingPreset;
  viscosityPreset: ViscosityPreset;
}

/**
 * TSL Post-Processing, Liquid Refraction, Spectral Wake & Editorial Glass
 * Distortion Pipeline powered by `THREE.RenderPipeline`.
 */
export class PostPipeline {
  private readonly renderPipeline: THREE.RenderPipeline;
  private readonly scenePass: ReturnType<typeof pass>;
  private readonly bloomNode: ReturnType<typeof bloom>;

  private readonly uFluidTex: ReturnType<typeof uniformTexture>;
  private readonly uHeadlineTex: ReturnType<typeof uniformTexture>;

  private readonly uTime = uniform(0.0);
  private readonly uAspect = uniform(16.0 / 9.0);
  private readonly uRefractionStrength = uniform(0.032);
  private readonly uScrollVelocity = uniform(0.0);
  private readonly uTransitionEnvelope = uniform(0.0);
  private readonly uAudioLevel = uniform(0.0);
  private readonly uCausticPrimary = uniform(
    new THREE.Vector3(0.408, 0.71, 0.788)
  );
  private readonly uCausticSecondary = uniform(
    new THREE.Vector3(0.847, 0.604, 0.357)
  );

  // Tactile Gravity Well optical vortex lens & Sling shockwave ring uniforms (top-left screenUV)
  private readonly uWellUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uWellStrength = uniform(0.0);
  private readonly uShockOriginUV = uniform(new THREE.Vector2(0.5, 0.5));
  private readonly uShockProgress = uniform(0.0);

  constructor(options: PostPipelineOptions) {
    const {
      renderer,
      scene,
      camera,
      fluidTexture,
      headlineTexture,
      lightingPreset,
      viscosityPreset,
    } = options;

    this.renderPipeline = new THREE.RenderPipeline(renderer);
    this.scenePass = pass(scene, camera);

    const sceneTexNode = this.scenePass.getTextureNode('output');
    this.bloomNode = bloom(
      sceneTexNode,
      lightingPreset.bloomStrength,
      0.45,
      0.72
    );

    this.uFluidTex = uniformTexture(fluidTexture);
    this.uHeadlineTex = uniformTexture(headlineTexture);

    this.setLightingPreset(lightingPreset);
    this.setViscosityPreset(viscosityPreset);

    this.renderPipeline.outputNode = this.buildCompositeNode(sceneTexNode);
    this.renderPipeline.needsUpdate = true;
  }

  setLightingPreset(preset: LightingPreset): void {
    this.uCausticPrimary.value.set(
      preset.causticPrimaryRgb[0],
      preset.causticPrimaryRgb[1],
      preset.causticPrimaryRgb[2]
    );
    this.uCausticSecondary.value.set(
      preset.causticSecondaryRgb[0],
      preset.causticSecondaryRgb[1],
      preset.causticSecondaryRgb[2]
    );
    this.bloomNode.strength.value = preset.bloomStrength;
  }

  setViscosityPreset(preset: ViscosityPreset): void {
    this.uRefractionStrength.value = preset.refractionStrength;
  }

  setFluidTexture(texture: THREE.Texture): void {
    this.uFluidTex.value = texture;
  }

  setHeadlineTexture(texture: THREE.Texture): void {
    this.uHeadlineTex.value = texture;
  }

  updateUniforms(params: {
    elapsed: number;
    scrollVelocity: number;
    transitionEnvelope: number;
    audioLevel: number;
    fluidTexture: THREE.Texture;
    headlineTexture: THREE.Texture;
    wellUV?: [number, number];
    wellStrength?: number;
    shockOriginUV?: [number, number];
    shockProgress?: number;
  }): void {
    this.uTime.value = params.elapsed;
    this.uScrollVelocity.value = params.scrollVelocity;
    this.uTransitionEnvelope.value = params.transitionEnvelope;
    this.uAudioLevel.value = params.audioLevel;
    this.uFluidTex.value = params.fluidTexture;
    this.uHeadlineTex.value = params.headlineTexture;

    if (params.wellUV) {
      this.uWellUV.value.set(params.wellUV[0], params.wellUV[1]);
    }
    if (params.wellStrength !== undefined) {
      this.uWellStrength.value = params.wellStrength;
    }
    if (params.shockOriginUV) {
      this.uShockOriginUV.value.set(
        params.shockOriginUV[0],
        params.shockOriginUV[1]
      );
    }
    if (params.shockProgress !== undefined) {
      this.uShockProgress.value = params.shockProgress;
    }
  }

  setSize(width: number, height: number): void {
    const safeW = Math.max(1, width);
    const safeH = Math.max(1, height);
    this.uAspect.value = safeW / safeH;
  }

  render(): void {
    this.renderPipeline.render();
  }

  dispose(): void {
    try {
      this.bloomNode.dispose();
    } catch {
      // ignore if already disposed
    }
    try {
      this.scenePass.dispose();
    } catch {
      // ignore if already disposed
    }
    this.renderPipeline.dispose();
  }

  private buildCompositeNode(
    sceneTexNode: ReturnType<ReturnType<typeof pass>['getTextureNode']>
  ) {
    const fluidTex = this.uFluidTex;
    const headlineTex = this.uHeadlineTex;
    const bloomPass = this.bloomNode;

    const time = this.uTime;
    const aspect = this.uAspect;
    const refractionStrength = this.uRefractionStrength;
    const scrollVel = this.uScrollVelocity;
    const transitionEnv = this.uTransitionEnvelope;
    const audioLevel = this.uAudioLevel;
    const causticPrimary = this.uCausticPrimary;
    const causticSecondary = this.uCausticSecondary;
    const wellUV = this.uWellUV;
    const wellStrength = this.uWellStrength;
    const shockOriginUV = this.uShockOriginUV;
    const shockProgress = this.uShockProgress;

    return Fn(() => {
      // screenUV has (0, 0) at top-left and (1, 1) at bottom-right across WebGPU & WebGL2.
      // RenderTarget textures (sceneTexNode, fluidTex) match screenUV directly.
      // CanvasTexture (headlineTex, flipY = true) has (0, 1) at top-left -> topLeftUV.
      const sUV = screenUV;
      const topLeftUV = vec2(sUV.x, float(1.0).sub(sUV.y));
      const baseSceneUV = sceneTexNode.uvNode || screenUV;
      const aspectInv = vec2(float(1.0).div(max(aspect, 0.25)), float(1.0));

      // Sample fluid state + finite-difference wake gradient for borosilicate normal glints
      const fluidTexel = float(1.0 / 256.0);
      const fluidState = fluidTex.sample(sUV);
      const fluidRight = fluidTex.sample(
        clamp(sUV.add(vec2(fluidTexel, 0.0)), 0.002, 0.998)
      );
      const fluidDown = fluidTex.sample(
        clamp(sUV.add(vec2(0.0, fluidTexel)), 0.002, 0.998)
      );

      const fluidVel = fluidState.xy;
      const wakeEnergy = max(fluidState.z, 0.0);
      const wakePhase = clamp(fluidState.w, 0.0, 1.0);
      const wakeGrad = vec2(
        fluidRight.z.sub(fluidState.z),
        fluidDown.z.sub(fluidState.z)
      );

      // 1. Inter-alcove liquid warp + Fluid Velocity Scene Refraction
      const centered = sUV.sub(vec2(0.5, 0.5));
      const aspectCentered = vec2(centered.x.mul(aspect), centered.y);
      const radialDist = length(aspectCentered);

      const warpIntensity = clamp(
        abs(scrollVel).mul(0.52).add(transitionEnv.mul(0.24)),
        0.0,
        0.85
      );
      const liquidWave = sin(
        radialDist
          .mul(12.5)
          .sub(time.mul(3.1))
          .add(sUV.y.mul(4.5))
      ).mul(0.0082);

      const scrollWarpOffset = vec2(
        centered.x.mul(liquidWave).mul(1.35),
        centered.y
          .mul(liquidWave)
          .add(scrollVel.mul(0.0085).mul(radialDist))
      ).mul(warpIntensity);

      const surfaceNormalDisp = wakeGrad.mul(refractionStrength.mul(0.5));

      // 1b. Tactile Gravity Well Optical Vortex Lens (when uWellStrength > 0.001)
      const wellActiveMask = smoothstep(0.001, 0.015, wellStrength);
      const wellDelta = sUV.sub(wellUV);
      const wellAspect = vec2(wellDelta.x.mul(aspect), wellDelta.y);
      const wellDist = length(wellAspect);
      const wellRadial = wellAspect.div(wellDist.add(0.0015));
      const wellTangent = vec2(wellRadial.y.negate(), wellRadial.x);

      const wellLensRadius = float(0.11).add(wellStrength.mul(0.085));
      const wellCoreSoft = smoothstep(0.0, 0.042, wellDist);
      const wellFalloff = exp(
        wellDist
          .mul(wellDist)
          .negate()
          .div(wellLensRadius.mul(wellLensRadius))
      )
        .mul(wellCoreSoft)
        .mul(wellActiveMask);

      const wellPinchAmp = wellStrength.mul(0.026);
      const wellTwistAmp = wellStrength.mul(0.022);
      const wellLensDisp = wellRadial
        .negate()
        .mul(wellPinchAmp)
        .add(wellTangent.mul(wellTwistAmp))
        .mul(wellFalloff)
        .mul(aspectInv);

      const wellRimRadius = float(0.052).add(wellStrength.mul(0.052));
      const wellRimMask = exp(
        pow(wellDist.sub(wellRimRadius), 2.0).negate().div(0.00095)
      )
        .mul(wellStrength)
        .mul(wellActiveMask);
      const wellChromaticDisp = wellRadial
        .mul(aspectInv)
        .mul(wellRimMask.mul(0.0068));

      // 1c. Expanding Gravity Sling Refractive Shock-Ring Ripple (when uShockProgress > 0.001)
      const shockClamped = clamp(shockProgress, 0.0, 1.0);
      const shockActiveMask = smoothstep(0.001, 0.012, shockClamped).mul(
        smoothstep(1.0, 0.96, shockClamped)
      );
      const shockFade = float(1.0).sub(shockClamped);
      const shockEase = pow(shockClamped, 0.78);
      const shockRadius = shockEase.mul(1.18);
      const shockWidth = float(0.024).add(shockEase.mul(0.02));

      const shockDelta = sUV.sub(shockOriginUV);
      const shockAspect = vec2(shockDelta.x.mul(aspect), shockDelta.y);
      const shockDist = length(shockAspect);
      const shockRadial = shockAspect.div(shockDist.add(0.0015));

      const shockRingDelta = shockDist.sub(shockRadius);
      const shockEnvelope = exp(
        shockRingDelta
          .mul(shockRingDelta)
          .negate()
          .div(shockWidth.mul(shockWidth))
      )
        .mul(shockFade)
        .mul(shockActiveMask);

      const shockRippleWave = sin(
        clamp(shockRingDelta.div(shockWidth), -1.5, 1.5).mul(2.6)
      ).mul(shockEnvelope);
      const shockUVDisp = shockRadial
        .mul(aspectInv)
        .mul(shockRippleWave.mul(0.022));
      const shockChromaticDisp = shockRadial
        .mul(aspectInv)
        .mul(shockEnvelope.mul(0.0052));

      const opticalExtraDisp = wellLensDisp.add(shockUVDisp);
      const opticalExtraChromatic = wellChromaticDisp.add(shockChromaticDisp);

      const sceneDisplace = fluidVel
        .negate()
        .mul(refractionStrength)
        .add(surfaceNormalDisp)
        .add(scrollWarpOffset)
        .add(opticalExtraDisp);

      const radialDispersion = centered
        .mul(warpIntensity.mul(0.0058))
        .add(opticalExtraChromatic);
      const sceneUV_R = clamp(
        baseSceneUV.add(sceneDisplace.mul(1.18)).add(radialDispersion),
        0.001,
        0.999
      );
      const sceneUV_G = clamp(baseSceneUV.add(sceneDisplace), 0.001, 0.999);
      const sceneUV_B = clamp(
        baseSceneUV.add(sceneDisplace.mul(0.82)).sub(radialDispersion),
        0.001,
        0.999
      );

      const refractedScene = vec3(
        sceneTexNode.sample(sceneUV_R).r,
        sceneTexNode.sample(sceneUV_G).g,
        sceneTexNode.sample(sceneUV_B).b
      );

      const bloomedScene = refractedScene.add(bloomPass.rgb);

      // 2. Colorful Spectral Velocity Wakes (Caustic Iridium + Amber Sodium + Pearl crests)
      const velSpeed = length(fluidVel);
      const spectralOsc = sin(
        wakePhase
          .mul(6.283185)
          .add(radialDist.mul(2.4))
          .sub(time.mul(0.9))
      )
        .mul(0.5)
        .add(0.5);

      const dichroicBase = mix(
        causticPrimary,
        causticSecondary,
        smoothstep(0.14, 0.86, spectralOsc)
      );
      const pearlCrest = vec3(0.94, 0.96, 1.0);
      const crestMix = smoothstep(0.35, 1.4, wakeEnergy.add(velSpeed.mul(1.7)));
      const wakeSpectrum = mix(dichroicBase, pearlCrest, crestMix.mul(0.46));

      const ridgeGlint = smoothstep(0.015, 0.32, length(wakeGrad)).mul(0.22);
      const audioBoost = float(1.0).add(audioLevel.mul(0.22));
      const wakeContribution = wakeSpectrum
        .mul(smoothstep(0.01, 1.2, wakeEnergy).mul(0.34).add(ridgeGlint))
        .mul(audioBoost);

      // Subtle chromatic rim shimmer on the Gravity Well Einstein ring & Sling shock front
      const rimOsc = sin(time.mul(3.4).add(wellDist.mul(22.0)))
        .mul(0.5)
        .add(0.5);
      const vortexRimColor = mix(
        mix(causticPrimary, causticSecondary, rimOsc),
        pearlCrest,
        0.38
      ).mul(wellRimMask.mul(0.28));
      const shockRingColor = mix(causticSecondary, pearlCrest, 0.52).mul(
        shockEnvelope.mul(0.22)
      );

      // Subtle nocturnal architectural vignette applied before crisp typography composite
      const vignette = float(1.0).sub(
        smoothstep(0.48, 1.32, radialDist).mul(0.22)
      );
      const litSceneWithWake = bloomedScene
        .mul(vignette)
        .add(wakeContribution)
        .add(vortexRimColor)
        .add(shockRingColor);

      // 3. Editorial Headline Chromatic Borosilicate Glass Distortion
      // Flip Y component of displacement to match CanvasTexture's topLeftUV (+Y upward)
      const headlineVelOffset = vec2(
        fluidVel.x.negate(),
        fluidVel.y
      ).mul(refractionStrength.mul(1.65));
      const headlineNormalOffset = vec2(
        wakeGrad.x,
        wakeGrad.y.negate()
      ).mul(refractionStrength.mul(0.72));
      const headlineWarpOffset = vec2(
        scrollWarpOffset.x,
        scrollWarpOffset.y.negate()
      ).mul(0.82);
      const headlineOpticalOffset = vec2(
        opticalExtraDisp.x,
        opticalExtraDisp.y.negate()
      ).mul(1.12);
      const headlineOpticalChromatic = vec2(
        opticalExtraChromatic.x,
        opticalExtraChromatic.y.negate()
      );

      const headlineDisplace = headlineVelOffset
        .add(headlineNormalOffset)
        .add(headlineWarpOffset)
        .add(headlineOpticalOffset);

      // At rest, headlineDisplace === (0, 0), so R/G/B UVs are identical -> razor-sharp Alabaster
      const iorSpread = headlineDisplace
        .mul(0.34)
        .add(headlineOpticalChromatic);
      const hUV_R = clamp(
        topLeftUV.add(headlineDisplace).add(iorSpread),
        0.001,
        0.999
      );
      const hUV_G = clamp(topLeftUV.add(headlineDisplace), 0.001, 0.999);
      const hUV_B = clamp(
        topLeftUV.add(headlineDisplace).sub(iorSpread),
        0.001,
        0.999
      );

      const hSampleR = headlineTex.sample(hUV_R);
      const hSampleG = headlineTex.sample(hUV_G);
      const hSampleB = headlineTex.sample(hUV_B);

      const headlineAlpha = clamp(
        max(hSampleG.a, max(hSampleR.a, hSampleB.a).mul(0.88)),
        0.0,
        1.0
      );

      // HDR linear compensation so #eceae4 renders as crisp Dichroic Alabaster post-ACES
      const baseHeadlineRgb = vec3(hSampleR.r, hSampleG.g, hSampleB.b).mul(
        1.34
      );

      // Soft frosted-caustic edge glow where active wake, vortex lens, or shockwave meets serif glyphs
      const glyphEdgeFactor = float(1.15).sub(hSampleG.a.mul(0.55));
      const frostedCausticMask = smoothstep(
        0.03,
        0.85,
        wakeEnergy
          .add(warpIntensity.mul(0.45))
          .add(wellRimMask.mul(0.85))
          .add(shockEnvelope.mul(0.75))
      )
        .mul(headlineAlpha)
        .mul(glyphEdgeFactor);

      const finalHeadlineRgb = baseHeadlineRgb.add(
        wakeSpectrum.mul(frostedCausticMask.mul(0.78))
      );

      const finalColor = mix(
        litSceneWithWake,
        finalHeadlineRgb,
        headlineAlpha
      );

      return vec4(finalColor, 1.0);
    })();
  }
}
