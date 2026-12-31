import * as THREE from 'three/webgpu';
import { ALCOVES } from '../data/alcoves';

const BASE_FOV = 48;
const MAX_FLYTHROUGH_FOV = 56;

/**
 * Curatorial spline camera rig sweeping smoothly through all 5 architectural alcoves
 * and their connecting ribbed tunnels, with damped kinetic banking, dynamic FOV widening,
 * pointer depth parallax, and 3D ray unprojection for direct cursor-shard interaction.
 */
export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;

  private readonly posCurve: THREE.CatmullRomCurve3;
  private readonly lookCurve: THREE.CatmullRomCurve3;

  private readonly currentPos = new THREE.Vector3();
  private readonly currentLook = new THREE.Vector3();
  private readonly targetPos = new THREE.Vector3();
  private readonly targetLook = new THREE.Vector3();
  private readonly splineTangent = new THREE.Vector3();
  private readonly viewForward = new THREE.Vector3();
  private readonly viewRight = new THREE.Vector3();
  private readonly viewUp = new THREE.Vector3();
  private readonly worldUp = new THREE.Vector3(0, 1, 0);

  private readonly unprojectVec = new THREE.Vector3();
  private readonly rayDirVec = new THREE.Vector3();

  private smoothedProgress = 0;
  private lastProgress = 0;
  private smoothedPtrX = 0;
  private smoothedPtrY = 0;
  private currentRoll = 0;
  private currentFov = BASE_FOV;
  private hasUpdated = false;

  constructor(aspect: number) {
    const safeAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : 16 / 9;
    this.camera = new THREE.PerspectiveCamera(BASE_FOV, safeAspect, 0.25, 195);

    // Intermediate corridor waypoints placed between consecutive alcoves so that
    // uniform segment evaluation hits ALCOVES[0..4] at t = 0, 0.25, 0.5, 0.75, 1.0
    // while sweeping cleanly down the centerline of every connecting portal gallery.
    const corridorPosMidpoints: Array<[number, number, number]> = [
      [3.6, 1.6, -19.0],
      [2.0, 1.55, -77.0],
      [-1.8, 1.85, -137.0],
      [2.8, 2.15, -196.0],
    ];

    const corridorLookMidpoints: Array<[number, number, number]> = [
      [6.8, 1.5, -38.0],
      [-4.5, 0.5, -96.0],
      [3.5, 2.0, -156.0],
      [0.6, 1.4, -215.0],
    ];

    const posPoints: THREE.Vector3[] = [];
    const lookPoints: THREE.Vector3[] = [];

    for (let i = 0; i < ALCOVES.length; i++) {
      const alcove = ALCOVES[i];
      posPoints.push(
        new THREE.Vector3(alcove.cameraPos[0], alcove.cameraPos[1], alcove.cameraPos[2])
      );
      lookPoints.push(
        new THREE.Vector3(alcove.lookAt[0], alcove.lookAt[1], alcove.lookAt[2])
      );

      if (i < corridorPosMidpoints.length) {
        const midPos = corridorPosMidpoints[i];
        const midLook = corridorLookMidpoints[i];
        posPoints.push(new THREE.Vector3(midPos[0], midPos[1], midPos[2]));
        lookPoints.push(new THREE.Vector3(midLook[0], midLook[1], midLook[2]));
      }
    }

    this.posCurve = new THREE.CatmullRomCurve3(posPoints, false, 'catmullrom', 0.45);
    this.lookCurve = new THREE.CatmullRomCurve3(lookPoints, false, 'catmullrom', 0.45);

    this.posCurve.getPoint(0, this.currentPos);
    this.lookCurve.getPoint(0, this.currentLook);

    this.camera.position.copy(this.currentPos);
    this.camera.up.copy(this.worldUp);
    this.camera.lookAt(this.currentLook);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
  }

  resize(width: number, height: number): void {
    const safeWidth = Math.max(1, width);
    const safeHeight = Math.max(1, height);
    this.camera.aspect = safeWidth / safeHeight;
    this.camera.updateProjectionMatrix();
  }

  update(
    scrollProgress: number,
    scrollVelocity: number,
    pointerNdcX: number,
    pointerNdcY: number,
    dt: number
  ): void {
    const safeDt = Math.min(Math.max(dt, 0.0005), 0.1);
    const clampedProgress = THREE.MathUtils.clamp(scrollProgress, 0, 1);

    const splineLerp = 1 - Math.exp(-14.0 * safeDt);
    const parallaxLerp = 1 - Math.exp(-7.5 * safeDt);
    const kineticLerp = 1 - Math.exp(-8.5 * safeDt);

    if (!this.hasUpdated) {
      this.smoothedProgress = clampedProgress;
      this.lastProgress = clampedProgress;
      this.hasUpdated = true;
    } else {
      this.smoothedProgress = THREE.MathUtils.lerp(
        this.smoothedProgress,
        clampedProgress,
        splineLerp
      );
    }

    const t = THREE.MathUtils.clamp(this.smoothedProgress, 0, 1);
    const measuredVel = (t - this.lastProgress) / safeDt;
    this.lastProgress = t;

    // Gracefully handle either progress/sec velocity or raw pixel/Lenis scroll velocity
    const scaledIncomingVel =
      Math.abs(scrollVelocity) > 3.0 ? scrollVelocity * 0.035 : scrollVelocity;
    const effectiveVel =
      Math.abs(scaledIncomingVel) > 0.0001
        ? scaledIncomingVel * 0.65 + measuredVel * 0.35
        : measuredVel;

    // Evaluate base spline pose (uniform segment parameter guarantees exact alcove hits)
    this.posCurve.getPoint(t, this.targetPos);
    this.lookCurve.getPoint(t, this.targetLook);
    this.posCurve.getTangent(t, this.splineTangent);

    // Smooth curatorial pointer NDC parallax
    const clampedPtrX = THREE.MathUtils.clamp(pointerNdcX, -1, 1);
    const clampedPtrY = THREE.MathUtils.clamp(pointerNdcY, -1, 1);
    this.smoothedPtrX = THREE.MathUtils.lerp(this.smoothedPtrX, clampedPtrX, parallaxLerp);
    this.smoothedPtrY = THREE.MathUtils.lerp(this.smoothedPtrY, clampedPtrY, parallaxLerp);

    // Build local camera basis for screen-aligned curatorial parallax offset
    this.viewForward.copy(this.targetLook).sub(this.targetPos).normalize();
    this.viewRight.crossVectors(this.viewForward, this.worldUp).normalize();
    this.viewUp.crossVectors(this.viewRight, this.viewForward).normalize();

    this.targetPos.addScaledVector(this.viewRight, this.smoothedPtrX * 0.58);
    this.targetPos.addScaledVector(this.viewUp, this.smoothedPtrY * 0.38);

    this.targetLook.addScaledVector(this.viewRight, this.smoothedPtrX * 0.24);
    this.targetLook.addScaledVector(this.viewUp, this.smoothedPtrY * 0.18);

    this.currentPos.lerp(this.targetPos, splineLerp);
    this.currentLook.lerp(this.targetLook, splineLerp);

    this.camera.position.copy(this.currentPos);
    this.camera.up.copy(this.worldUp);
    this.camera.lookAt(this.currentLook);

    // Smooth banking/roll proportional to flythrough velocity, lateral corridor curvature, and subtle pointer sway
    const curveTurnBank = -this.splineTangent.x * Math.abs(effectiveVel) * 0.14;
    const velocityBank = -effectiveVel * 0.045;
    const pointerBank = -this.smoothedPtrX * 0.016;
    const targetRoll = THREE.MathUtils.clamp(
      velocityBank + curveTurnBank + pointerBank,
      -0.11,
      0.11
    );
    this.currentRoll = THREE.MathUtils.lerp(this.currentRoll, targetRoll, kineticLerp);
    this.camera.rotateZ(this.currentRoll);

    // Dynamic kinetic FOV widening (48 -> 56 deg) during high-speed tunnel flythroughs
    const speedFactor = Math.tanh(Math.abs(effectiveVel) * 1.6);
    const targetFov = BASE_FOV + (MAX_FLYTHROUGH_FOV - BASE_FOV) * speedFactor;
    if (Math.abs(targetFov - this.currentFov) > 0.005) {
      this.currentFov = THREE.MathUtils.lerp(this.currentFov, targetFov, kineticLerp);
      this.camera.fov = this.currentFov;
      this.camera.updateProjectionMatrix();
    }

    this.camera.updateMatrixWorld();
  }

  projectPointerToWorld(
    ndcX: number,
    ndcY: number,
    distance = 15
  ): [number, number, number] {
    this.unprojectVec.set(ndcX, ndcY, 0.5).unproject(this.camera);
    this.rayDirVec.copy(this.unprojectVec).sub(this.camera.position).normalize();

    return [
      this.camera.position.x + this.rayDirVec.x * distance,
      this.camera.position.y + this.rayDirVec.y * distance,
      this.camera.position.z + this.rayDirVec.z * distance,
    ];
  }

  getCurrentLookTarget(): [number, number, number] {
    return [this.currentLook.x, this.currentLook.y, this.currentLook.z];
  }
}
