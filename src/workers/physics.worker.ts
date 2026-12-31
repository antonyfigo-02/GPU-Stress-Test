import RAPIER from '@dimforge/rapier3d-compat';
import { ALCOVES } from '../data/alcoves';
import {
  DEFAULT_SHARDS,
  FLOATS_PER_SHARD,
  MAX_SHARDS,
  MIN_SHARDS,
  type PhysicsWorkerInMessage,
  type PhysicsWorkerOutMessage,
  type ShardImpactEvent,
} from '../types/engine';

const workerScope = self as unknown as DedicatedWorkerGlobalScope;

const BUFFER_FLOATS = MAX_SHARDS * FLOATS_PER_SHARD;
const RING_BUFFER_COUNT = 3;
const MAX_FREE_BUFFERS = 6;

const STEP_SEC = 1 / 60;
const STEP_MS = 1000 / 60;

const LINEAR_DAMPING = 1.4;
const ANGULAR_DAMPING = 0.85;
const RESTITUTION = 0.7;
const FRICTION = 0.15;

const CLEAR_TUBE_RADIUS = 2.45;
const CLEAR_TUBE_RADIUS_SQ = CLEAR_TUBE_RADIUS * CLEAR_TUBE_RADIUS;
const CAM_PERSONAL_RADIUS = 2.85;
const CAM_PERSONAL_RADIUS_SQ = CAM_PERSONAL_RADIUS * CAM_PERSONAL_RADIUS;

const SHOCKWAVE_RADIUS = 26.0;
const SHOCKWAVE_RADIUS_SQ = SHOCKWAVE_RADIUS * SHOCKWAVE_RADIUS;
const WELL_CAPTURE_RADIUS = 24.0;
const WELL_CAPTURE_RADIUS_SQ = WELL_CAPTURE_RADIUS * WELL_CAPTURE_RADIUS;
const SLING_RADIUS = 25.0;
const SLING_RADIUS_SQ = SLING_RADIUS * SLING_RADIUS;
const SLING_CASCADE_DELAYS_MS = [0, 38, 76, 118, 164, 215] as const;
const IMPACT_COOLDOWN_MS = 140;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

// Pre-allocated zero-GC ring buffers transferred between worker and main thread
const freeBuffers: Float32Array[] = [];
for (let b = 0; b < RING_BUFFER_COUNT; b++) {
  freeBuffers.push(new Float32Array(BUFFER_FLOATS));
}

// Per-shard static & dynamic SoA tables (zero per-frame heap allocations)
const shardScale = new Float32Array(MAX_SHARDS);
const shardMass = new Float32Array(MAX_SHARDS);
const shardHomeAlcove = new Uint8Array(MAX_SHARDS);
const shardMigrates = new Uint8Array(MAX_SHARDS);
const shardRadiusFactor = new Float32Array(MAX_SHARDS);
const shardPhase = new Float32Array(MAX_SHARDS);
const shardSwirlDir = new Float32Array(MAX_SHARDS);
const shardAxisX = new Float32Array(MAX_SHARDS);
const shardAxisY = new Float32Array(MAX_SHARDS);
const shardAxisZ = new Float32Array(MAX_SHARDS);

const attrX = new Float32Array(MAX_SHARDS);
const attrY = new Float32Array(MAX_SHARDS);
const attrZ = new Float32Array(MAX_SHARDS);
const attrOrbitR = new Float32Array(MAX_SHARDS);

const posX = new Float32Array(MAX_SHARDS);
const posY = new Float32Array(MAX_SHARDS);
const posZ = new Float32Array(MAX_SHARDS);

const shardImpactCooldownUntil = new Float64Array(MAX_SHARDS);

// Pre-computed extended camera->lookAt clear-tube segments for each alcove
const alcoveSegAx = new Float32Array(ALCOVES.length);
const alcoveSegAy = new Float32Array(ALCOVES.length);
const alcoveSegAz = new Float32Array(ALCOVES.length);
const alcoveSegDx = new Float32Array(ALCOVES.length);
const alcoveSegDy = new Float32Array(ALCOVES.length);
const alcoveSegDz = new Float32Array(ALCOVES.length);
const alcoveSegLenSq = new Float32Array(ALCOVES.length);
const alcoveOrbitRadii = new Float32Array(ALCOVES.length);

// Reusable vector carriers passed into Rapier WASM calls
const sharedVec = { x: 0, y: 0, z: 0 };
const sharedTorque = { x: 0, y: 0, z: 0 };
const sharedQuat = { x: 0, y: 0, z: 0, w: 1 };

interface QueuedPointerImpulse {
  worldPos: [number, number, number];
  worldVel: [number, number, number];
  radius: number;
}

interface QueuedShockwave {
  origin: [number, number, number];
  strength: number;
}

interface QueuedGravitySling {
  worldPos: [number, number, number];
  slingVel: [number, number, number];
  charge: number;
}

interface ScheduledImpact {
  dueMs: number;
  event: ShardImpactEvent;
}

interface ImpactCandidate {
  shardIndex: number;
  x: number;
  y: number;
  z: number;
  energy: number;
}

interface SlingCascadeCandidate {
  shardIndex: number;
  x: number;
  y: number;
  z: number;
  falloff: number;
  score: number;
}

const pendingPointerImpulses: QueuedPointerImpulse[] = [];
const pendingShockwaves: QueuedShockwave[] = [];
const pendingGravitySlings: QueuedGravitySling[] = [];
const scheduledImpacts: ScheduledImpact[] = [];

// Pre-allocated top-4 candidate slots for zero-GC pointer impact ranking
const topCandidates: ImpactCandidate[] = [
  { shardIndex: -1, x: 0, y: 0, z: 0, energy: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, energy: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, energy: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, energy: 0 },
];

// Pre-allocated top-6 candidate slots for staggered gravity-sling glass cascade
const slingCandidates: SlingCascadeCandidate[] = [
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
  { shardIndex: -1, x: 0, y: 0, z: 0, falloff: 0, score: 0 },
];

let world: RAPIER.World | null = null;
const bodies: Array<RAPIER.RigidBody | null> = new Array(MAX_SHARDS).fill(null);

let alcoveCenters: Array<[number, number, number]> = ALCOVES.map((a) => [
  a.center[0],
  a.center[1],
  a.center[2],
]);

let initStarted = false;
let isReady = false;
let activeCount = 0;
let desiredCount = DEFAULT_SHARDS;

let scrollProgress = 0;
let scrollVelocity = 0;
let activeAlcove = 0;

let wellActive = false;
let wellPosX = 0;
let wellPosY = 0;
let wellPosZ = 0;
let wellCharge = 0;

let emaWorkerStepMs = 0.6;

let simTime = 0;
let stepCounter = 0;
let nextTickMs = 0;

function clampCount(count: number): number {
  if (!Number.isFinite(count)) return DEFAULT_SHARDS;
  return Math.max(MIN_SHARDS, Math.min(MAX_SHARDS, Math.round(count)));
}

function clampAlcoveIndex(idx: number): number {
  const maxIdx = Math.max(0, alcoveCenters.length - 1);
  if (!Number.isFinite(idx)) return 0;
  return Math.max(0, Math.min(maxIdx, Math.round(idx)));
}

/** Deterministic [0, 1) hash from integer seed */
function hash01(seed: number): number {
  let h = (seed + 0x9e3779b9) | 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/** Writes a deterministic uniform unit quaternion into sharedQuat */
function computeDeterministicQuat(index: number): void {
  const u1 = Math.max(1e-4, Math.min(1 - 1e-4, hash01(index * 17 + 3)));
  const u2 = hash01(index * 31 + 7) * Math.PI * 2;
  const u3 = hash01(index * 47 + 11) * Math.PI * 2;
  const s1 = Math.sqrt(1 - u1);
  const s2 = Math.sqrt(u1);
  sharedQuat.x = s1 * Math.sin(u2);
  sharedQuat.y = s1 * Math.cos(u2);
  sharedQuat.z = s2 * Math.sin(u3);
  sharedQuat.w = s2 * Math.cos(u3);
}

function precomputeStaticTables(): void {
  const numAlcoves = alcoveCenters.length;

  for (let a = 0; a < ALCOVES.length; a++) {
    const def = ALCOVES[a];
    alcoveOrbitRadii[a] = def.orbitRadius;

    const cam = def.cameraPos;
    const look = def.lookAt;
    const vx = look[0] - cam[0];
    const vy = look[1] - cam[1];
    const vz = look[2] - cam[2];
    const len = Math.hypot(vx, vy, vz) || 1;
    const ux = vx / len;
    const uy = vy / len;
    const uz = vz / len;

    // Extend clear-tube slightly behind cameraPos and past lookAt focal target
    const ax = cam[0] - ux * 3.5;
    const ay = cam[1] - uy * 3.5;
    const az = cam[2] - uz * 3.5;
    const bx = look[0] + ux * 5.0;
    const by = look[1] + uy * 5.0;
    const bz = look[2] + uz * 5.0;

    const dx = bx - ax;
    const dy = by - ay;
    const dz = bz - az;

    alcoveSegAx[a] = ax;
    alcoveSegAy[a] = ay;
    alcoveSegAz[a] = az;
    alcoveSegDx[a] = dx;
    alcoveSegDy[a] = dy;
    alcoveSegDz[a] = dz;
    alcoveSegLenSq[a] = dx * dx + dy * dy + dz * dz || 1;
  }

  for (let i = 0; i < MAX_SHARDS; i++) {
    const uScale = hash01(i * 13 + 1);
    // Deterministic scale in [0.32, 1.15] with crisp distribution of splinters & monolith facets
    const scale = 0.32 + 0.83 * Math.pow(uScale, 1.12);
    shardScale[i] = scale;
    shardMass[i] = 0.55 + 0.85 * scale * scale;

    const home = i % numAlcoves;
    shardHomeAlcove[i] = home;
    // Exactly 25% of shards migrate smoothly to activeAlcove for extra density
    shardMigrates[i] = (i & 3) === 3 ? 1 : 0;

    // Volumetric shell thickness around orbitRadius (0.64 .. 1.24)
    shardRadiusFactor[i] = 0.64 + 0.6 * hash01(i * 23 + 5);
    shardPhase[i] = hash01(i * 37 + 9) * Math.PI * 2;

    // Predominant chamber orbital flow with occasional counter-orbiting accent shards
    const baseDir = home % 2 === 0 ? 1 : -1;
    shardSwirlDir[i] = hash01(i * 53 + 19) < 0.84 ? baseDir : -baseDir;

    // Gently inclined orbital axis per shard so the cloud has full 3D architectural depth
    const tiltAngle = hash01(i * 61 + 29) * Math.PI * 2;
    const tiltMag = 0.14 + 0.24 * hash01(i * 71 + 41);
    const rawAx = Math.cos(tiltAngle) * tiltMag;
    const rawAy = 1.0;
    const rawAz = Math.sin(tiltAngle) * tiltMag;
    const invLen = 1 / Math.hypot(rawAx, rawAy, rawAz);
    shardAxisX[i] = rawAx * invLen;
    shardAxisY[i] = rawAy * invLen;
    shardAxisZ[i] = rawAz * invLen;
  }
}

function getOrbitRadiusForAlcove(alcoveIdx: number): number {
  if (alcoveIdx >= 0 && alcoveIdx < alcoveOrbitRadii.length) {
    return alcoveOrbitRadii[alcoveIdx];
  }
  return 8.5;
}

/**
 * Computes a well-separated 3D Fibonacci-shell spawn position around targetAlcove
 * while guaranteeing the shard starts outside that alcove's camera clear-tube.
 */
function computeSpawnPose(
  shardIndex: number,
  targetAlcove: number,
  outPos: { x: number; y: number; z: number },
  outVel: { x: number; y: number; z: number }
): void {
  const center = alcoveCenters[targetAlcove] ?? alcoveCenters[0];
  const baseR = getOrbitRadiusForAlcove(targetAlcove);
  const r = baseR * shardRadiusFactor[shardIndex];

  const ordinal = Math.floor(shardIndex / Math.max(1, alcoveCenters.length));
  const theta = ordinal * GOLDEN_ANGLE + shardPhase[shardIndex] * 0.25;
  const u = ((ordinal * 0.61803398875 + hash01(shardIndex * 79 + 13) * 0.12) % 1) * 2 - 1;
  const horiz = Math.sqrt(Math.max(0, 1 - u * u));

  let px = center[0] + Math.cos(theta) * horiz * r;
  let py = center[1] + u * r * 0.66;
  let pz = center[2] + Math.sin(theta) * horiz * r;

  // Push outside the target alcove's camera->lookAt clear-tube if spawned inside
  if (targetAlcove < alcoveSegLenSq.length) {
    const ax = alcoveSegAx[targetAlcove];
    const ay = alcoveSegAy[targetAlcove];
    const az = alcoveSegAz[targetAlcove];
    const sdx = alcoveSegDx[targetAlcove];
    const sdy = alcoveSegDy[targetAlcove];
    const sdz = alcoveSegDz[targetAlcove];
    const t = Math.max(
      0,
      Math.min(
        1,
        ((px - ax) * sdx + (py - ay) * sdy + (pz - az) * sdz) /
          alcoveSegLenSq[targetAlcove]
      )
    );
    const cx = ax + t * sdx;
    const cy = ay + t * sdy;
    const cz = az + t * sdz;
    let rx = px - cx;
    let ry = py - cy;
    let rz = pz - cz;
    const distSq = rx * rx + ry * ry + rz * rz;
    const minSpawnTube = CLEAR_TUBE_RADIUS + 0.45;
    if (distSq < minSpawnTube * minSpawnTube) {
      const dist = Math.sqrt(distSq);
      if (dist > 1e-4) {
        const push = minSpawnTube / dist;
        px = cx + rx * push;
        py = cy + ry * push;
        pz = cz + rz * push;
      } else {
        rx = Math.cos(theta) || 1;
        ry = Math.sin(theta) * 0.4;
        const norm = Math.hypot(rx, ry) || 1;
        px = cx + (rx / norm) * minSpawnTube;
        py = cy + (ry / norm) * minSpawnTube;
        pz = cz;
      }
    }
  }

  outPos.x = px;
  outPos.y = py;
  outPos.z = pz;

  // Initial gentle tangential velocity so shards immediately drift in equilibrium
  const dx = px - center[0];
  const dy = py - center[1];
  const dz = pz - center[2];
  const ax0 = shardAxisX[shardIndex];
  const ay0 = shardAxisY[shardIndex];
  const az0 = shardAxisZ[shardIndex];
  const tx = ay0 * dz - az0 * dy;
  const ty = az0 * dx - ax0 * dz;
  const tz = ax0 * dy - ay0 * dx;
  const tLen = Math.hypot(tx, ty, tz) || 1;
  const speed = 1.25 * shardSwirlDir[shardIndex];

  outVel.x = (tx / tLen) * speed;
  outVel.y = (ty / tLen) * speed;
  outVel.z = (tz / tLen) * speed;
}

const spawnPosTmp = { x: 0, y: 0, z: 0 };
const spawnVelTmp = { x: 0, y: 0, z: 0 };

function ensureShardCount(targetCount: number): void {
  if (!world) return;
  const nextCount = clampCount(targetCount);
  if (nextCount === activeCount) return;

  if (nextCount > activeCount) {
    for (let i = activeCount; i < nextCount; i++) {
      const targetAlcove =
        shardMigrates[i] === 1 ? activeAlcove : shardHomeAlcove[i];
      const center = alcoveCenters[targetAlcove] ?? alcoveCenters[0];

      attrX[i] = center[0];
      attrY[i] = center[1];
      attrZ[i] = center[2];
      attrOrbitR[i] = getOrbitRadiusForAlcove(targetAlcove) * shardRadiusFactor[i];

      computeSpawnPose(i, targetAlcove, spawnPosTmp, spawnVelTmp);
      computeDeterministicQuat(i);

      const wx = (hash01(i * 83 + 17) - 0.5) * 1.5;
      const wy = (hash01(i * 89 + 23) - 0.5) * 1.5;
      const wz = (hash01(i * 97 + 31) - 0.5) * 1.5;

      const existing = bodies[i];
      if (existing === null) {
        const s = shardScale[i];
        const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
          .setTranslation(spawnPosTmp.x, spawnPosTmp.y, spawnPosTmp.z)
          .setRotation(sharedQuat)
          .setLinvel(spawnVelTmp.x, spawnVelTmp.y, spawnVelTmp.z)
          .setAngvel({ x: wx, y: wy, z: wz })
          .setLinearDamping(LINEAR_DAMPING)
          .setAngularDamping(ANGULAR_DAMPING)
          .setCanSleep(false);

        const body = world.createRigidBody(bodyDesc);

        // Elongated crystal cuboid collider scaled deterministically by shard scale
        const colliderDesc = RAPIER.ColliderDesc.cuboid(
          0.22 * s,
          0.56 * s,
          0.18 * s
        )
          .setRestitution(RESTITUTION)
          .setFriction(FRICTION)
          .setMass(shardMass[i]);

        world.createCollider(colliderDesc, body);
        bodies[i] = body;
      } else {
        existing.setEnabled(true);
        existing.setTranslation(spawnPosTmp, true);
        existing.setRotation(sharedQuat, true);
        existing.setLinvel(spawnVelTmp, true);
        sharedTorque.x = wx;
        sharedTorque.y = wy;
        sharedTorque.z = wz;
        existing.setAngvel(sharedTorque, true);
      }

      posX[i] = spawnPosTmp.x;
      posY[i] = spawnPosTmp.y;
      posZ[i] = spawnPosTmp.z;
    }
  } else {
    for (let i = nextCount; i < activeCount; i++) {
      const body = bodies[i];
      if (body !== null) {
        body.setEnabled(false);
      }
    }
  }

  activeCount = nextCount;
}

function insertTopCandidate(
  shardIndex: number,
  x: number,
  y: number,
  z: number,
  energy: number
): void {
  // Update in place if this shard is already in topCandidates with lower energy
  for (let k = 0; k < 4; k++) {
    if (topCandidates[k].shardIndex === shardIndex) {
      if (energy > topCandidates[k].energy) {
        topCandidates[k].energy = energy;
        topCandidates[k].x = x;
        topCandidates[k].y = y;
        topCandidates[k].z = z;
      }
      return;
    }
  }

  let minSlot = 0;
  let minEnergy = topCandidates[0].energy;
  for (let k = 1; k < 4; k++) {
    if (topCandidates[k].energy < minEnergy) {
      minEnergy = topCandidates[k].energy;
      minSlot = k;
    }
  }

  if (energy > minEnergy) {
    const slot = topCandidates[minSlot];
    slot.shardIndex = shardIndex;
    slot.x = x;
    slot.y = y;
    slot.z = z;
    slot.energy = energy;
  }
}

function processPointerImpulses(nowMs: number, outImpacts: ShardImpactEvent[]): void {
  if (pendingPointerImpulses.length === 0) return;

  for (let k = 0; k < 4; k++) {
    topCandidates[k].shardIndex = -1;
    topCandidates[k].energy = 0;
  }

  for (let q = 0; q < pendingPointerImpulses.length; q++) {
    const imp = pendingPointerImpulses[q];
    const wx = imp.worldPos[0];
    const wy = imp.worldPos[1];
    const wz = imp.worldPos[2];

    const vx = imp.worldVel[0];
    const vy = imp.worldVel[1];
    const vz = imp.worldVel[2];
    const vMag = Math.hypot(vx, vy, vz);
    const velScale = vMag > 40 ? 40 / vMag : 1;
    const cvx = vx * velScale;
    const cvy = vy * velScale;
    const cvz = vz * velScale;

    const radius = imp.radius > 0 ? imp.radius : 6.0;
    const radiusSq = radius * radius;

    for (let i = 0; i < activeCount; i++) {
      const px = posX[i];
      const py = posY[i];
      const pz = posZ[i];

      const dx = px - wx;
      const dy = py - wy;
      const dz = pz - wz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= radiusSq) continue;

      const body = bodies[i];
      if (body === null) continue;

      const d = Math.sqrt(dSq);
      const falloff = 1 - d / radius;
      const profile = falloff * (0.55 + 0.45 * falloff);

      let nx = 0;
      let ny = 1;
      let nz = 0;
      if (d > 1e-4) {
        nx = dx / d;
        ny = dy / d;
        nz = dz / d;
      }

      const massWeight = 0.6 + 0.4 * shardMass[i];
      const radialPush = (2.8 + Math.min(vMag * 0.18, 5.4)) * profile * massWeight;
      const flingGain = 0.36 * profile * massWeight;

      sharedVec.x = nx * radialPush + cvx * flingGain;
      sharedVec.y = ny * radialPush + cvy * flingGain;
      sharedVec.z = nz * radialPush + cvz * flingGain;
      body.applyImpulse(sharedVec, true);

      // Angular torque combining r x v fling lever + facet tumble
      const ph = shardPhase[i];
      const spinScale = (0.35 + 0.55 * shardScale[i]) * profile;
      const crossX = dy * cvz - dz * cvy;
      const crossY = dz * cvx - dx * cvz;
      const crossZ = dx * cvy - dy * cvx;

      sharedTorque.x = (crossX * 0.08 + Math.sin(ph) * 1.45) * spinScale;
      sharedTorque.y = (crossY * 0.08 + Math.cos(ph * 1.3) * 1.45) * spinScale;
      sharedTorque.z = (crossZ * 0.08 + Math.sin(ph * 0.7) * 1.45) * spinScale;
      body.applyTorqueImpulse(sharedTorque, true);

      if (nowMs >= shardImpactCooldownUntil[i]) {
        const energy = Math.min(
          1,
          Math.max(0.08, profile * (0.32 + Math.min(vMag / 24, 0.68)))
        );
        if (energy >= 0.1) {
          insertTopCandidate(i, px, py, pz, energy);
        }
      }
    }
  }

  pendingPointerImpulses.length = 0;

  // Emit up to 4 highest-energy impacts sorted descending by energy
  for (let pass = 0; pass < 4; pass++) {
    let bestSlot = -1;
    let bestEnergy = 0;
    for (let k = 0; k < 4; k++) {
      if (topCandidates[k].shardIndex >= 0 && topCandidates[k].energy > bestEnergy) {
        bestEnergy = topCandidates[k].energy;
        bestSlot = k;
      }
    }
    if (bestSlot < 0) break;

    const chosen = topCandidates[bestSlot];
    const idx = chosen.shardIndex;
    shardImpactCooldownUntil[idx] = nowMs + IMPACT_COOLDOWN_MS;
    outImpacts.push({
      x: chosen.x,
      y: chosen.y,
      z: chosen.z,
      energy: chosen.energy,
      isGlass: (idx & 1) === 1,
    });
    chosen.shardIndex = -1;
    chosen.energy = 0;
  }
}

function processShockwaves(nowMs: number): void {
  if (pendingShockwaves.length === 0) return;

  for (let sIdx = 0; sIdx < pendingShockwaves.length; sIdx++) {
    const sw = pendingShockwaves[sIdx];
    const ox = sw.origin[0];
    const oy = sw.origin[1];
    const oz = sw.origin[2];
    const strength = Math.max(0.2, Math.min(4.0, sw.strength || 1.0));

    // Track strongest hit shard in 4 stereo X sectors around origin[0]
    const sectorShard = [-1, -1, -1, -1];
    const sectorEnergy = [0, 0, 0, 0];

    for (let i = 0; i < activeCount; i++) {
      const px = posX[i];
      const py = posY[i];
      const pz = posZ[i];

      const dx = px - ox;
      const dy = py - oy;
      const dz = pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= SHOCKWAVE_RADIUS_SQ) continue;

      const body = bodies[i];
      if (body === null) continue;

      const d = Math.sqrt(dSq);
      const falloff = 1 - d / SHOCKWAVE_RADIUS;
      const burstProfile = (0.35 * falloff + 0.65 * falloff * falloff) * strength;

      let nx = 0;
      let ny = 0.35;
      let nz = 1;
      if (d > 1e-4) {
        nx = dx / d;
        ny = dy / d;
        nz = dz / d;
      }

      // Tangential swirl vector perpendicular to radial burst
      let tx = -nz;
      let ty = 0.24 * shardSwirlDir[i];
      let tz = nx;
      const tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;

      const massWeight = 0.65 + 0.35 * shardMass[i];
      const radialMag = 13.5 * burstProfile * massWeight;
      const tangMag = 6.2 * burstProfile * massWeight * shardSwirlDir[i];

      sharedVec.x = nx * radialMag + tx * tangMag;
      sharedVec.y = ny * radialMag + ty * tangMag;
      sharedVec.z = nz * radialMag + tz * tangMag;
      body.applyImpulse(sharedVec, true);

      const ph = shardPhase[i];
      const torqueMag = 3.6 * burstProfile * (0.4 + 0.6 * shardScale[i]);
      sharedTorque.x = Math.cos(ph) * torqueMag;
      sharedTorque.y = Math.sin(ph * 1.4) * torqueMag;
      sharedTorque.z = Math.cos(ph * 0.8) * torqueMag;
      body.applyTorqueImpulse(sharedTorque, true);

      const sector = dx < -4.0 ? 0 : dx < 0 ? 1 : dx < 4.0 ? 2 : 3;
      const hitEnergy = Math.min(1, 0.45 + 0.55 * falloff * Math.min(strength, 1.4));
      if (hitEnergy > sectorEnergy[sector]) {
        sectorEnergy[sector] = hitEnergy;
        sectorShard[sector] = i;
      }
    }

    // Schedule 4 staggered stereo chimes sweeping across left/right stereo field
    const sectorOrder = [0, 2, 1, 3];
    const fallbackOffsetsX = [-8.5, -2.8, 2.8, 8.5];
    const baseEnergies = [0.96, 0.88, 0.8, 0.72];

    for (let k = 0; k < 4; k++) {
      const sec = sectorOrder[k];
      const hitIdx = sectorShard[sec];
      let ix = ox + fallbackOffsetsX[sec];
      let iy = oy + (k % 2 === 0 ? 0.8 : -0.6);
      let iz = oz - 1.5;
      let isGlass = (k & 1) === 1;
      let energy = Math.min(1, baseEnergies[k] * Math.min(1.15, strength));

      if (hitIdx >= 0) {
        ix = posX[hitIdx];
        iy = posY[hitIdx];
        iz = posZ[hitIdx];
        isGlass = (hitIdx & 1) === 1;
        energy = Math.max(energy * 0.85, sectorEnergy[sec]);
        shardImpactCooldownUntil[hitIdx] = nowMs + IMPACT_COOLDOWN_MS + k * 28;
      }

      scheduledImpacts.push({
        dueMs: nowMs + k * 28,
        event: {
          x: ix,
          y: iy,
          z: iz,
          energy: Math.min(1, Math.max(0.15, energy)),
          isGlass,
        },
      });
    }
  }

  pendingShockwaves.length = 0;
}

function insertSlingCandidate(
  shardIndex: number,
  x: number,
  y: number,
  z: number,
  falloff: number,
  score: number
): void {
  for (let k = 0; k < 6; k++) {
    if (slingCandidates[k].shardIndex === shardIndex) {
      if (score > slingCandidates[k].score) {
        slingCandidates[k].x = x;
        slingCandidates[k].y = y;
        slingCandidates[k].z = z;
        slingCandidates[k].falloff = falloff;
        slingCandidates[k].score = score;
      }
      return;
    }
  }

  let minSlot = 0;
  let minScore = slingCandidates[0].score;
  for (let k = 1; k < 6; k++) {
    if (slingCandidates[k].score < minScore) {
      minScore = slingCandidates[k].score;
      minSlot = k;
    }
  }

  if (score > minScore) {
    const slot = slingCandidates[minSlot];
    slot.shardIndex = shardIndex;
    slot.x = x;
    slot.y = y;
    slot.z = z;
    slot.falloff = falloff;
    slot.score = score;
  }
}

function processGravitySlings(nowMs: number): void {
  if (pendingGravitySlings.length === 0) return;

  for (let sIdx = 0; sIdx < pendingGravitySlings.length; sIdx++) {
    const sling = pendingGravitySlings[sIdx];
    const ox = sling.worldPos[0];
    const oy = sling.worldPos[1];
    const oz = sling.worldPos[2];
    const charge = Math.max(0, Math.min(1, sling.charge));

    const rawVx = sling.slingVel[0];
    const rawVy = sling.slingVel[1];
    const rawVz = sling.slingVel[2];
    const rawSpeed = Math.hypot(rawVx, rawVy, rawVz);
    const velClamp = rawSpeed > 55 ? 55 / rawSpeed : 1;
    const svx = rawVx * velClamp;
    const svy = rawVy * velClamp;
    const svz = rawVz * velClamp;

    for (let k = 0; k < 6; k++) {
      slingCandidates[k].shardIndex = -1;
      slingCandidates[k].falloff = 0;
      slingCandidates[k].score = 0;
    }

    for (let i = 0; i < activeCount; i++) {
      const px = posX[i];
      const py = posY[i];
      const pz = posZ[i];

      const dx = px - ox;
      const dy = py - oy;
      const dz = pz - oz;
      const dSq = dx * dx + dy * dy + dz * dz;
      if (dSq >= SLING_RADIUS_SQ) continue;

      const body = bodies[i];
      if (body === null) continue;

      const d = Math.sqrt(dSq);
      const linFalloff = 1.0 - d / SLING_RADIUS;
      const falloff = linFalloff * (0.45 + 0.55 * linFalloff);

      // Outward radial unit vector from worldPos with slight golden-angle cone spread near center
      let nx = 0;
      let ny = 0;
      let nz = 0;
      if (d < 3.4) {
        const gaTheta = i * GOLDEN_ANGLE + shardPhase[i] * 0.35;
        const coneZ = ((i * 0.61803398875) % 1) * 2 - 1;
        const coneR = Math.sqrt(Math.max(0, 1 - coneZ * coneZ));
        const gx = Math.cos(gaTheta) * coneR;
        const gy = Math.sin(gaTheta) * coneR;
        const gz = coneZ;

        if (d > 1e-4) {
          const invD = 1.0 / d;
          const spread = (1.0 - d / 3.4) * 0.42;
          nx = dx * invD + gx * spread;
          ny = dy * invD + gy * spread;
          nz = dz * invD + gz * spread;
          const norm = Math.hypot(nx, ny, nz) || 1.0;
          nx /= norm;
          ny /= norm;
          nz /= norm;
        } else {
          nx = gx;
          ny = gy;
          nz = gz;
        }
      } else {
        const invD = 1.0 / d;
        nx = dx * invD;
        ny = dy * invD;
        nz = dz * invD;
      }

      const mass = shardMass[i];
      const radialBurst = (7.5 + 15.0 * charge) * falloff * mass;
      const flingScale = (0.45 + 0.85 * charge) * falloff * mass;

      sharedVec.x = nx * radialBurst + svx * flingScale;
      sharedVec.y = ny * radialBurst + svy * flingScale;
      sharedVec.z = nz * radialBurst + svz * flingScale;
      body.applyImpulse(sharedVec, true);

      // Crisp angular spin torque impulse combining fling lever arm + facet tumble
      const ph = shardPhase[i];
      const spinMag =
        (1.6 + 2.8 * charge) *
        falloff *
        (0.35 + 0.65 * shardScale[i]) *
        mass;
      const crossX = dy * svz - dz * svy;
      const crossY = dz * svx - dx * svz;
      const crossZ = dx * svy - dy * svx;
      const crossNorm = Math.hypot(crossX, crossY, crossZ);
      const invCross = crossNorm > 1e-4 ? 0.35 / crossNorm : 0;

      sharedTorque.x = (Math.cos(ph) + crossX * invCross) * spinMag;
      sharedTorque.y = (Math.sin(ph * 1.37) + crossY * invCross) * spinMag;
      sharedTorque.z = (Math.cos(ph * 0.79) + crossZ * invCross) * spinMag;
      body.applyTorqueImpulse(sharedTorque, true);

      const glassBonus = (i & 1) === 1 ? 1.08 : 0.96;
      const jitter = 0.9 + 0.1 * hash01(i * 43 + (stepCounter & 1023));
      insertSlingCandidate(i, px, py, pz, falloff, falloff * glassBonus * jitter);
    }

    // Schedule up to 6 staggered ShardImpactEvents swept across stereo field in fling direction
    const sweepRight = svx >= 0;
    const flingBoost = Math.min(0.18, Math.hypot(svx, svy, svz) / 140);

    for (let pass = 0; pass < SLING_CASCADE_DELAYS_MS.length; pass++) {
      let chosenSlot = -1;
      let extremeX = sweepRight ? Infinity : -Infinity;

      for (let k = 0; k < 6; k++) {
        if (slingCandidates[k].shardIndex < 0) continue;
        if (sweepRight ? slingCandidates[k].x < extremeX : slingCandidates[k].x > extremeX) {
          extremeX = slingCandidates[k].x;
          chosenSlot = k;
        }
      }
      if (chosenSlot < 0) break;

      const chosen = slingCandidates[chosenSlot];
      const delayMs = SLING_CASCADE_DELAYS_MS[pass];
      const flingStepSec = delayMs * 0.001;
      const cascadeDecay = 1.0 - pass * 0.075;
      const energy = Math.min(
        1,
        Math.max(
          0.2,
          (0.5 + 0.45 * charge + flingBoost) * chosen.falloff * cascadeDecay
        )
      );

      shardImpactCooldownUntil[chosen.shardIndex] =
        nowMs + IMPACT_COOLDOWN_MS + delayMs;

      scheduledImpacts.push({
        dueMs: nowMs + delayMs,
        event: {
          x: chosen.x + svx * flingStepSec * 0.35,
          y: chosen.y + svy * flingStepSec * 0.35,
          z: chosen.z + svz * flingStepSec * 0.35,
          energy,
          isGlass: (chosen.shardIndex & 1) === 1,
        },
      });

      chosen.shardIndex = -1;
      chosen.score = 0;
    }
  }

  pendingGravitySlings.length = 0;
}

function drainScheduledImpacts(nowMs: number, outImpacts: ShardImpactEvent[]): void {
  if (scheduledImpacts.length === 0) return;
  let writeIdx = 0;
  for (let i = 0; i < scheduledImpacts.length; i++) {
    const item = scheduledImpacts[i];
    if (nowMs >= item.dueMs) {
      outImpacts.push(item.event);
    } else {
      scheduledImpacts[writeIdx++] = item;
    }
  }
  scheduledImpacts.length = writeIdx;
}

function computeLiveCameraTube(): {
  camX: number;
  camY: number;
  camZ: number;
  ax: number;
  ay: number;
  az: number;
  dx: number;
  dy: number;
  dz: number;
  lenSq: number;
} {
  const maxSeg = Math.max(1, ALCOVES.length - 1);
  const clampedProg = Math.max(0, Math.min(1, scrollProgress));
  const scaled = clampedProg * maxSeg;
  const idx0 = Math.min(ALCOVES.length - 2, Math.floor(scaled));
  const idx1 = Math.min(ALCOVES.length - 1, idx0 + 1);
  const frac = scaled - idx0;

  const a0 = ALCOVES[idx0];
  const a1 = ALCOVES[idx1];

  const camX = a0.cameraPos[0] + (a1.cameraPos[0] - a0.cameraPos[0]) * frac;
  const camY = a0.cameraPos[1] + (a1.cameraPos[1] - a0.cameraPos[1]) * frac;
  const camZ = a0.cameraPos[2] + (a1.cameraPos[2] - a0.cameraPos[2]) * frac;

  const lookX = a0.lookAt[0] + (a1.lookAt[0] - a0.lookAt[0]) * frac;
  const lookY = a0.lookAt[1] + (a1.lookAt[1] - a0.lookAt[1]) * frac;
  const lookZ = a0.lookAt[2] + (a1.lookAt[2] - a0.lookAt[2]) * frac;

  const vx = lookX - camX;
  const vy = lookY - camY;
  const vz = lookZ - camZ;
  const len = Math.hypot(vx, vy, vz) || 1;
  const ux = vx / len;
  const uy = vy / len;
  const uz = vz / len;

  const ax = camX - ux * 3.0;
  const ay = camY - uy * 3.0;
  const az = camZ - uz * 3.0;
  const bx = lookX + ux * 4.5;
  const by = lookY + uy * 4.5;
  const bz = lookZ + uz * 4.5;

  const dx = bx - ax;
  const dy = by - ay;
  const dz = bz - az;

  return {
    camX,
    camY,
    camZ,
    ax,
    ay,
    az,
    dx,
    dy,
    dz,
    lenSq: dx * dx + dy * dy + dz * dz || 1,
  };
}

function runStep(): void {
  if (!world) return;

  const t0 = performance.now();

  if (desiredCount !== activeCount) {
    ensureShardCount(desiredCount);
  }

  const nowMs = t0;
  simTime += STEP_SEC;
  stepCounter = (stepCounter + 1) & 0x3fffffff;

  const frameImpacts: ShardImpactEvent[] = [];

  // 1. Handle queued interactive pointer impulses, shockwaves & gravity-sling detonations
  processPointerImpulses(nowMs, frameImpacts);
  processShockwaves(nowMs);
  processGravitySlings(nowMs);
  drainScheduledImpacts(nowMs, frameImpacts);

  // 2. Apply zero-g orbital containment, swirl, 3D curl, scroll slipstream & clear-tube forces
  const attrLerp = 0.032; // Smooth ~0.52s exponential migration toward activeAlcove
  const slipstreamAccelZ =
    Math.abs(scrollVelocity) > 1e-4
      ? Math.tanh(scrollVelocity * 0.85) * 5.2
      : 0;

  const liveTube = computeLiveCameraTube();
  const liveMidZ = liveTube.az + liveTube.dz * 0.5;
  const spinMod = stepCounter & 3;

  for (let i = 0; i < activeCount; i++) {
    const body = bodies[i];
    if (body === null) continue;

    const targetAlcove =
      shardMigrates[i] === 1 ? activeAlcove : shardHomeAlcove[i];
    const targetCenter = alcoveCenters[targetAlcove] ?? alcoveCenters[0];
    const targetOrbitR =
      getOrbitRadiusForAlcove(targetAlcove) * shardRadiusFactor[i];

    // Smoothly interpolate per-shard attractor so migrating shards stream seamlessly
    const cx = attrX[i] + (targetCenter[0] - attrX[i]) * attrLerp;
    const cy = attrY[i] + (targetCenter[1] - attrY[i]) * attrLerp;
    const cz = attrZ[i] + (targetCenter[2] - attrZ[i]) * attrLerp;
    const orbitR = attrOrbitR[i] + (targetOrbitR - attrOrbitR[i]) * attrLerp;
    attrX[i] = cx;
    attrY[i] = cy;
    attrZ[i] = cz;
    attrOrbitR[i] = orbitR;

    const px = posX[i];
    const py = posY[i];
    const pz = posZ[i];

    const dx = px - cx;
    const dy = py - cy;
    const dz = pz - cz;

    // Slightly oblate gallery shell metric so shards frame widescreen composition
    const dist = Math.sqrt(dx * dx + dy * dy * 1.45 + dz * dz) || 1e-4;
    const ux = dx / dist;
    const uy = dy / dist;
    const uz = dz / dist;

    // Smooth radial spring containment toward orbitRadius (clamped for cross-chamber migration)
    const radialError = Math.max(-15.0, Math.min(9.0, orbitR - dist));
    const springAccel = radialError * 2.55;

    let accelX = ux * springAccel;
    let accelY = uy * springAccel * 1.15 - dy * 0.36;
    let accelZ = uz * springAccel + slipstreamAccelZ;

    // Tangential orbital swirl force around tilted alcove axis
    const ax0 = shardAxisX[i];
    const ay0 = shardAxisY[i];
    const az0 = shardAxisZ[i];
    const tx = ay0 * dz - az0 * dy;
    const ty = az0 * dx - ax0 * dz;
    const tz = ax0 * dy - ay0 * dx;
    const tLen = Math.hypot(tx, ty, tz);
    if (tLen > 1e-4) {
      // Attenuate swirl slightly while streaming long distance between chambers
      const swirlGain =
        (dist > orbitR * 2.2 ? 1.15 : 2.15) * shardSwirlDir[i] / tLen;
      accelX += tx * swirlGain;
      accelY += ty * swirlGain;
      accelZ += tz * swirlGain;
    }

    // Time-varying 3D trigonometric curl force so shards float weightlessly forever
    const ph = shardPhase[i];
    const freq = 0.21;
    const curlAmp = 1.12;
    const curlX =
      Math.sin(py * freq + simTime * 0.54 + ph) -
      Math.cos(pz * freq + simTime * 0.41 + ph * 0.7);
    const curlY =
      Math.sin(pz * freq + simTime * 0.47 + ph * 1.3) -
      Math.cos(px * freq + simTime * 0.51 + ph);
    const curlZ =
      Math.sin(px * freq + simTime * 0.43 + ph * 0.5) -
      Math.cos(py * freq + simTime * 0.59 + ph * 1.1);

    accelX += curlX * curlAmp;
    accelY += curlY * (curlAmp * 0.85);
    accelZ += curlZ * curlAmp;

    // Tactile Gravity Well Cyclone capture & tight spinning accretion shell
    let capturedByWell = false;
    let wellCaptureBlend = 0;

    if (wellActive) {
      const toWellX = wellPosX - px;
      const toWellY = wellPosY - py;
      const toWellZ = wellPosZ - pz;
      const wellDistSq =
        toWellX * toWellX + toWellY * toWellY + toWellZ * toWellZ;

      if (wellDistSq < WELL_CAPTURE_RADIUS_SQ) {
        capturedByWell = true;
        const d = Math.sqrt(wellDistSq);
        const falloff = 1.0 - d / WELL_CAPTURE_RADIUS;
        const radialFalloff = falloff * (1.35 - 0.35 * falloff);
        wellCaptureBlend = Math.min(
          1.0,
          radialFalloff * (0.78 + 0.45 * wellCharge)
        );

        let inX = 0;
        let inY = 0;
        let inZ = 0;
        if (d > 1e-4) {
          const invD = 1.0 / d;
          inX = toWellX * invD;
          inY = toWellY * invD;
          inZ = toWellZ * invD;
        } else {
          inX = Math.cos(ph);
          inY = 0.25;
          inZ = Math.sin(ph);
          const invF = 1.0 / Math.hypot(inX, inY, inZ);
          inX *= invF;
          inY *= invF;
          inZ *= invF;
        }

        // Outward radial unit vector from well center to shard
        const radX = -inX;
        const radY = -inY;
        const radZ = -inZ;

        // Target tight spinning accretion shell radius: 4.0 -> 2.1 units
        const shellR = 2.1 + (1.0 - wellCharge) * 1.9;
        const chargeStrength = 0.45 + 0.95 * wellCharge;

        // Slightly inclined upAxis per shard for 3D cyclone depth: cross(upAxis, radialUnit)
        const upX = ax0 * 0.55;
        const upY = 1.0;
        const upZ = az0 * 0.55;
        let swX = upY * radZ - upZ * radY;
        let swY = upZ * radX - upX * radZ;
        let swZ = upX * radY - upY * radX;
        const swLen = Math.hypot(swX, swY, swZ);
        if (swLen > 1e-4) {
          const invSw = 1.0 / swLen;
          swX *= invSw;
          swY *= invSw;
          swZ *= invSw;
        } else {
          swX = radZ;
          swY = 0;
          swZ = -radX;
          const altLen = Math.hypot(swX, swZ) || 1.0;
          swX /= altLen;
          swZ /= altLen;
        }

        const vel = body.linvel();
        const vInward = vel.x * inX + vel.y * inY + vel.z * inZ;
        const vTang = vel.x * swX + vel.y * swY + vel.z * swZ;

        const shellDelta = d - shellR;
        const springStiffness = shellDelta >= 0 ? 21.0 : 32.0;
        const clampedDelta = Math.max(-shellR, Math.min(12.0, shellDelta));
        const springPull =
          clampedDelta * springStiffness * chargeStrength * radialFalloff;
        const radialDamp =
          -vInward * (4.4 + 3.6 * wellCharge) * radialFalloff;

        const clampedVTang = Math.min(Math.abs(vTang), 16.0);
        const coreRatio = d < shellR ? d / shellR : 1.0;
        const centripetalHold =
          ((clampedVTang * clampedVTang) / Math.max(d, shellR)) *
          (coreRatio * coreRatio) *
          radialFalloff;

        const netInwardAccel = springPull + radialDamp + centripetalHold;

        const targetSwirlSpeed = (5.8 + 6.8 * wellCharge) * radialFalloff;
        const swirlAccel =
          targetSwirlSpeed * LINEAR_DAMPING +
          (targetSwirlSpeed - vTang) * (2.6 + 1.8 * wellCharge) * radialFalloff;
        const axialFramingY = toWellY * (1.1 + 1.5 * wellCharge) * radialFalloff;

        const bgWeight = 1.0 - wellCaptureBlend * 0.88;
        accelX = accelX * bgWeight + inX * netInwardAccel + swX * swirlAccel;
        accelY =
          accelY * bgWeight +
          inY * netInwardAccel +
          swY * swirlAccel +
          axialFramingY;
        accelZ = accelZ * bgWeight + inZ * netInwardAccel + swZ * swirlAccel;
      }
    }

    // Suppress alcove & sightline clear-tube repulsion for shards captured by active gravity well
    if (!capturedByWell) {
      // Gentle radial repulsion from target alcove's central camera->lookAt clear-tube (~2.45 radius)
      if (targetAlcove < alcoveSegLenSq.length) {
        const sax = alcoveSegAx[targetAlcove];
        const say = alcoveSegAy[targetAlcove];
        const saz = alcoveSegAz[targetAlcove];
        const sdx = alcoveSegDx[targetAlcove];
        const sdy = alcoveSegDy[targetAlcove];
        const sdz = alcoveSegDz[targetAlcove];
        if (Math.abs(pz - (saz + sdz * 0.5)) < 24) {
          const t = Math.max(
            0,
            Math.min(
              1,
              ((px - sax) * sdx + (py - say) * sdy + (pz - saz) * sdz) /
                alcoveSegLenSq[targetAlcove]
            )
          );
          const rx = px - (sax + t * sdx);
          const ry = py - (say + t * sdy);
          const rz = pz - (saz + t * sdz);
          const rSq = rx * rx + ry * ry + rz * rz;
          if (rSq < CLEAR_TUBE_RADIUS_SQ) {
            const r = Math.sqrt(rSq);
            const pen = (CLEAR_TUBE_RADIUS - r) / CLEAR_TUBE_RADIUS;
            const repel = 18.0 * pen + 34.0 * pen * pen;
            if (r > 1e-4) {
              const invR = 1 / r;
              accelX += rx * invR * repel;
              accelY += ry * invR * repel;
              accelZ += rz * invR * repel;
            } else {
              accelX += repel;
            }
          }
        }
      }

      // Also protect the live scroll-interpolated camera clear-tube
      if (Math.abs(pz - liveMidZ) < 24) {
        const t = Math.max(
          0,
          Math.min(
            1,
            ((px - liveTube.ax) * liveTube.dx +
              (py - liveTube.ay) * liveTube.dy +
              (pz - liveTube.az) * liveTube.dz) /
              liveTube.lenSq
          )
        );
        const rx = px - (liveTube.ax + t * liveTube.dx);
        const ry = py - (liveTube.ay + t * liveTube.dy);
        const rz = pz - (liveTube.az + t * liveTube.dz);
        const rSq = rx * rx + ry * ry + rz * rz;
        if (rSq < CLEAR_TUBE_RADIUS_SQ) {
          const r = Math.sqrt(rSq);
          const pen = (CLEAR_TUBE_RADIUS - r) / CLEAR_TUBE_RADIUS;
          const repel = 20.0 * pen + 38.0 * pen * pen;
          if (r > 1e-4) {
            const invR = 1 / r;
            accelX += rx * invR * repel;
            accelY += ry * invR * repel;
            accelZ += rz * invR * repel;
          } else {
            accelX += repel;
          }
        }
      }
    }

    // Always keep the camera personal-sphere guard around the live camera lens
    const cdx = px - liveTube.camX;
    const cdy = py - liveTube.camY;
    const cdz = pz - liveTube.camZ;
    const cSq = cdx * cdx + cdy * cdy + cdz * cdz;
    if (cSq < CAM_PERSONAL_RADIUS_SQ) {
      const cr = Math.sqrt(cSq);
      const pen = (CAM_PERSONAL_RADIUS - cr) / CAM_PERSONAL_RADIUS;
      const repel = 28.0 * pen + 48.0 * pen * pen;
      if (cr > 1e-4) {
        const invCr = 1 / cr;
        accelX += cdx * invCr * repel;
        accelY += cdy * invCr * repel;
        accelZ += cdz * invCr * repel;
      } else {
        accelX += repel;
      }
    }

    const impulseScale = shardMass[i] * STEP_SEC;
    sharedVec.x = accelX * impulseScale;
    sharedVec.y = accelY * impulseScale;
    sharedVec.z = accelZ * impulseScale;
    body.applyImpulse(sharedVec, true);

    if (capturedByWell) {
      // Continuous spin torque impulse proportional to wellCharge so facets glint rapidly inside vortex
      const spinAmp =
        (0.003 + 0.03 * wellCharge) *
        (0.4 + 0.6 * wellCaptureBlend) *
        shardMass[i] *
        shardScale[i] *
        shardScale[i];
      sharedTorque.x = Math.cos(ph + simTime * 0.45) * spinAmp;
      sharedTorque.y = 0.55 * shardSwirlDir[i] * spinAmp;
      sharedTorque.z = Math.sin(ph + simTime * 0.45) * spinAmp;
      body.applyTorqueImpulse(sharedTorque, true);
    } else if ((i & 3) === spinMod) {
      // Staggered subtle glint torque (every 4th step per shard) so facets catch light forever despite angularDamping
      const glintAmp = 0.014 * shardMass[i] * shardScale[i];
      sharedTorque.x = Math.sin(simTime * 0.37 + ph) * glintAmp;
      sharedTorque.y = Math.cos(simTime * 0.29 + ph * 1.3) * glintAmp;
      sharedTorque.z = Math.sin(simTime * 0.33 + ph * 0.7) * glintAmp;
      body.applyTorqueImpulse(sharedTorque, true);
    }
  }

  // 3. Step Rapier simulation
  world.step();

  // 4. Pack active shard transforms into ring buffer & refresh cached positions
  const outBuffer = freeBuffers.pop() ?? new Float32Array(BUFFER_FLOATS);

  for (let i = 0; i < activeCount; i++) {
    const body = bodies[i];
    const base = i * FLOATS_PER_SHARD;
    if (body === null) {
      outBuffer[base] = 0;
      outBuffer[base + 1] = 0;
      outBuffer[base + 2] = 0;
      outBuffer[base + 3] = 0;
      outBuffer[base + 4] = 0;
      outBuffer[base + 5] = 0;
      outBuffer[base + 6] = 1;
      outBuffer[base + 7] = shardScale[i];
      continue;
    }

    const t = body.translation();
    const r = body.rotation();

    let tx = t.x;
    let ty = t.y;
    let tz = t.z;

    // Guard against any non-finite runaway state
    if (!Number.isFinite(tx) || !Number.isFinite(ty) || !Number.isFinite(tz)) {
      const home = shardHomeAlcove[i];
      const fallback = alcoveCenters[home] ?? [0, 0, 0];
      tx = fallback[0];
      ty = fallback[1];
      tz = fallback[2];
      sharedVec.x = tx;
      sharedVec.y = ty;
      sharedVec.z = tz;
      body.setTranslation(sharedVec, true);
      sharedVec.x = 0;
      sharedVec.y = 0;
      sharedVec.z = 0;
      body.setLinvel(sharedVec, true);
    }

    posX[i] = tx;
    posY[i] = ty;
    posZ[i] = tz;

    outBuffer[base] = tx;
    outBuffer[base + 1] = ty;
    outBuffer[base + 2] = tz;
    outBuffer[base + 3] = r.x;
    outBuffer[base + 4] = r.y;
    outBuffer[base + 5] = r.z;
    outBuffer[base + 6] = r.w;
    outBuffer[base + 7] = shardScale[i];
  }

  const stepElapsed = performance.now() - t0;
  emaWorkerStepMs = emaWorkerStepMs * 0.85 + stepElapsed * 0.15;

  const frameMsg: PhysicsWorkerOutMessage = {
    type: 'FRAME',
    buffer: outBuffer,
    count: activeCount,
    impacts: frameImpacts,
    workerStepMs: Number(emaWorkerStepMs.toFixed(2)),
  };
  workerScope.postMessage(frameMsg, [outBuffer.buffer as ArrayBuffer]);

  scheduleNextStep();
}

function scheduleNextStep(): void {
  const now = performance.now();
  if (nextTickMs === 0 || now - nextTickMs > 100) {
    nextTickMs = now + STEP_MS;
  } else {
    nextTickMs += STEP_MS;
  }
  const delay = Math.max(1, nextTickMs - now);
  setTimeout(runStep, delay);
}

async function handleInit(
  initialCount: number,
  incomingAlcoveCenters: Array<[number, number, number]>
): Promise<void> {
  if (initStarted) return;
  initStarted = true;

  if (Array.isArray(incomingAlcoveCenters) && incomingAlcoveCenters.length > 0) {
    alcoveCenters = incomingAlcoveCenters.map((c) => [c[0], c[1], c[2]]);
  }
  desiredCount = clampCount(initialCount);
  activeAlcove = clampAlcoveIndex(activeAlcove);

  await RAPIER.init();

  world = new RAPIER.World({ x: 0, y: 0, z: 0 });
  world.timestep = STEP_SEC;
  world.numSolverIterations = 2;

  precomputeStaticTables();
  ensureShardCount(desiredCount);

  isReady = true;
  const readyMsg: PhysicsWorkerOutMessage = {
    type: 'READY',
    count: activeCount,
  };
  workerScope.postMessage(readyMsg);

  runStep();
}

workerScope.onmessage = (event: MessageEvent<PhysicsWorkerInMessage>) => {
  const msg = event.data;
  if (!msg) return;

  switch (msg.type) {
    case 'INIT': {
      void handleInit(msg.initialCount, msg.alcoveCenters);
      break;
    }
    case 'RETURN_BUFFER': {
      const buf = msg.buffer;
      if (
        buf instanceof Float32Array &&
        buf.length === BUFFER_FLOATS &&
        freeBuffers.length < MAX_FREE_BUFFERS
      ) {
        freeBuffers.push(buf);
      }
      break;
    }
    case 'SET_COUNT': {
      desiredCount = clampCount(msg.count);
      if (isReady) {
        ensureShardCount(desiredCount);
      }
      break;
    }
    case 'POINTER_IMPULSE': {
      if (pendingPointerImpulses.length < 16) {
        pendingPointerImpulses.push({
          worldPos: msg.worldPos,
          worldVel: msg.worldVel,
          radius: msg.radius,
        });
      } else {
        // Replace oldest slot if high-frequency pointer events arrive between steps
        pendingPointerImpulses[pendingPointerImpulses.length - 1] = {
          worldPos: msg.worldPos,
          worldVel: msg.worldVel,
          radius: msg.radius,
        };
      }
      break;
    }
    case 'SCROLL_STATE': {
      if (Number.isFinite(msg.scrollProgress)) {
        scrollProgress = msg.scrollProgress;
      }
      if (Number.isFinite(msg.scrollVelocity)) {
        scrollVelocity = msg.scrollVelocity;
      }
      activeAlcove = clampAlcoveIndex(msg.activeAlcove);
      break;
    }
    case 'SHOCKWAVE': {
      if (pendingShockwaves.length < 6) {
        pendingShockwaves.push({
          origin: msg.origin,
          strength: msg.strength,
        });
      }
      break;
    }
    case 'GRAVITY_WELL': {
      const posValid =
        Number.isFinite(msg.worldPos[0]) &&
        Number.isFinite(msg.worldPos[1]) &&
        Number.isFinite(msg.worldPos[2]);
      if (posValid) {
        wellPosX = msg.worldPos[0];
        wellPosY = msg.worldPos[1];
        wellPosZ = msg.worldPos[2];
      }
      if (Number.isFinite(msg.charge)) {
        wellCharge = Math.max(0, Math.min(1, msg.charge));
      }
      const nextActive = Boolean(msg.active) && posValid;
      if (!wellActive && nextActive) {
        pendingPointerImpulses.length = 0;
      }
      wellActive = nextActive;
      break;
    }
    case 'GRAVITY_SLING': {
      wellActive = false;
      wellCharge = 0;
      if (
        Number.isFinite(msg.worldPos[0]) &&
        Number.isFinite(msg.worldPos[1]) &&
        Number.isFinite(msg.worldPos[2])
      ) {
        const vx = Number.isFinite(msg.slingVel[0]) ? msg.slingVel[0] : 0;
        const vy = Number.isFinite(msg.slingVel[1]) ? msg.slingVel[1] : 0;
        const vz = Number.isFinite(msg.slingVel[2]) ? msg.slingVel[2] : 0;
        const charge = Number.isFinite(msg.charge)
          ? Math.max(0, Math.min(1, msg.charge))
          : 0;

        if (pendingGravitySlings.length < 4) {
          pendingGravitySlings.push({
            worldPos: [msg.worldPos[0], msg.worldPos[1], msg.worldPos[2]],
            slingVel: [vx, vy, vz],
            charge,
          });
        } else {
          pendingGravitySlings[pendingGravitySlings.length - 1] = {
            worldPos: [msg.worldPos[0], msg.worldPos[1], msg.worldPos[2]],
            slingVel: [vx, vy, vz],
            charge,
          };
        }
      }
      break;
    }
  }
};
