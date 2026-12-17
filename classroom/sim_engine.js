// classroom/sim_engine.js
// Browser-native ES module. SI units internally, degrees and mA where indicated.
// Motor constants and transmission ratios follow workbench_dynamixel/dynamixel_model.py.
// Grasp angles, finger dynamics and camera intrinsics are classroom simulation assumptions.

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));

function finite(value, name) {
  if (!Number.isFinite(value)) {
    throw new TypeError(`${name} must be finite`);
  }
  return value;
}

function deepFreeze(value) {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) deepFreeze(child);
    Object.freeze(value);
  }
  return value;
}

// -----------------------------------------------------------------------------
// ORCA Hand v2.1 — right hand
// -----------------------------------------------------------------------------

const JOINT_TO_MOTOR_ID = {
  wrist: 1,
  index_pip: 2,
  index_mcp: 3,
  index_abd: 4,
  middle_abd: 5,
  ring_abd: 6,
  ring_mcp: 7,
  ring_pip: 8,
  middle_pip: 9,
  middle_mcp: 10,
  pinky_pip: 11,
  pinky_mcp: 12,
  pinky_abd: 13,
  thumb_abd: 14,
  thumb_mcp: 15,
  thumb_dip: 16,
  thumb_cmc: 17,
};

const ROM_DEG = {
  wrist: [-64.46, 38.51],
  thumb_cmc: [-40.86, 29.43],
  thumb_abd: [-14.72, 53.97],
  thumb_mcp: [-21.26, 103.93],
  thumb_dip: [-12.57, 106.29],
  index_abd: [-22.07, 28.64],
  index_mcp: [-22.75, 103.69],
  index_pip: [-9.01, 106.43],
  middle_abd: [-28.60, 24.72],
  middle_mcp: [-24.91, 100.00],
  middle_pip: [-12.50, 106.93],
  ring_abd: [-27.31, 21.48],
  ring_mcp: [-23.74, 101.55],
  ring_pip: [-12.80, 104.21],
  pinky_abd: [-30.86, 27.76],
  pinky_mcp: [-21.40, 100.76],
  pinky_pip: [-12.62, 108.40],
};

const MOTOR_TRAVEL_DEG = {
  wrist: 156.18,
  thumb_cmc: 59.0,
  thumb_abd: 56.0,
  thumb_mcp: 115.0,
  thumb_dip: 99.0,
  index_abd: 43.0,
  index_mcp: 122.0,
  index_pip: 100.0,
  middle_abd: 45.0,
  middle_mcp: 129.0,
  middle_pip: 101.0,
  ring_abd: 44.0,
  ring_mcp: 128.0,
  ring_pip: 101.0,
  pinky_abd: 50.0,
  pinky_mcp: 110.0,
  pinky_pip: 97.0,
};

const FINGER_GROUPS = {
  thumb: ["thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip"],
  index: ["index_abd", "index_mcp", "index_pip"],
  middle: ["middle_abd", "middle_mcp", "middle_pip"],
  ring: ["ring_abd", "ring_mcp", "ring_pip"],
  pinky: ["pinky_abd", "pinky_mcp", "pinky_pip"],
};

const ALL_JOINTS_ORDERED = [
  "wrist",
  ...Object.values(FINGER_GROUPS).flat(),
];

const GEAR_RATIOS = Object.fromEntries(
  ALL_JOINTS_ORDERED.map((name) => {
    const [min, max] = ROM_DEG[name];
    return [name, MOTOR_TRAVEL_DEG[name] / (max - min)];
  }),
);

const XC330 = {
  model: "XC330-T288-T",
  modelNumber: 1220,
  operatingMode: 5,
  ktNmPerA: 1.15,
  stallTorqueNm: 0.92,
  stallCurrentMa: 800,
  noLoadCurrentMa: 40,
  defaultMaxCurrentMa: 300,
  hwMaxCurrentMa: 910,
  minCurrentMa: 50,
  currentResolutionMa: 1,
};

const XC430 = {
  model: "XC430-T240BB-T",
  modelNumber: 1080,
  operatingMode: 4,
  ktNmPerA: 1.357,
  stallTorqueNm: 1.90,
  stallCurrentMa: 1400,
  noLoadCurrentMa: 60,
  pwmMax: 885,
};

const ETA = 0.85;

const JOINTS = ALL_JOINTS_ORDERED.map((name) => ({
  name,
  motorId: JOINT_TO_MOTOR_ID[name],
  group: name.split("_")[0],
  model: name === "wrist" ? "XC430" : "XC330",
  operatingMode: name === "wrist" ? 4 : 5,
  romDeg: ROM_DEG[name],
  romRad: ROM_DEG[name].map((angle) => angle * DEG_TO_RAD),
  motorTravelDeg: MOTOR_TRAVEL_DEG[name],
  gearRatio: GEAR_RATIOS[name],
  N_i: GEAR_RATIOS[name],
}));

function makePreset(angles, groupCurrentMa, indexCurrentMa = groupCurrentMa) {
  if (angles.length !== ALL_JOINTS_ORDERED.length) {
    throw new RangeError("A grasp preset requires exactly 17 joint angles");
  }

  const targetDeg = Object.fromEntries(
    ALL_JOINTS_ORDERED.map((name, i) => {
      const angle = finite(angles[i], name);
      const [min, max] = ROM_DEG[name];

      if (angle < min || angle > max) {
        throw new RangeError(`${name} exceeds its ROM`);
      }

      return [name, angle];
    }),
  );

  const currentLimitsMa = Object.fromEntries(
    Object.keys(FINGER_GROUPS).map((group) => [
      group,
      group === "index" ? indexCurrentMa : groupCurrentMa,
    ]),
  );

  return { targetDeg, currentLimitsMa };
}

// Angle order follows ALL_JOINTS_ORDERED.
// Each row contains wrist, thumb, index, middle, ring and pinky.
// Current limits follow task_group_currents() in dynamixel_model.py.
// The Mode 4 wrist has no Goal Current register.

export const TASK_PRESETS = deepFreeze({
  open: makePreset([
    0,
    -15, 10, 5, 3,
    8, 3, 3,
    2, 3, 3,
    -4, 3, 3,
    -10, 5, 5,
  ], 550),

  bottle: makePreset([
    0,
    22, 45, 57, 49,
    5, 63, 76,
    1, 68, 82,
    -3, 71, 84,
    -8, 75, 88,
  ], 820),

  drill: makePreset([
    -8,
    24, 47, 65, 54,
    7, 34, 42,
    2, 75, 86,
    -3, 79, 91,
    -7, 82, 95,
  ], 550, 350),

  rj45: makePreset([
    0,
    26, 48, 42, 32,
    10, 51, 43,
    3, 32, 38,
    -4, 25, 30,
    -8, 22, 27,
  ], 350),

  cutter: makePreset([
    -5,
    20, 43, 61, 49,
    6, 58, 69,
    2, 70, 81,
    -4, 74, 86,
    -9, 78, 90,
  ], 550),
});

export const ORCA_SPECS = deepFreeze({
  joints: JOINTS,
  jointNames: ALL_JOINTS_ORDERED,
  motorIds: JOINT_TO_MOTOR_ID,
  ROM_DEG,
  motorTravelDeg: MOTOR_TRAVEL_DEG,
  gearRatios: GEAR_RATIOS,
  N_i: GEAR_RATIOS,
  fingerGroups: FINGER_GROUPS,
  XC330,
  XC430,
  eta: ETA,
  TASK_PRESETS,
  JOINT_TO_MOTOR_ID,
  JOINT_ROMS_DEG: ROM_DEG,
  JOINT_MOTOR_TRAVEL_DEG: MOTOR_TRAVEL_DEG,
  JOINT_GEAR_RATIO: GEAR_RATIOS,
  ALL_JOINTS_ORDERED,
  FINGER_GROUPS,
  TENDON_EFFICIENCY: ETA,
  XC330_KT_NM_PER_A: XC330.ktNmPerA,
  XC330_NO_LOAD_CURRENT_MA: XC330.noLoadCurrentMa,
  XC330_DEFAULT_MAX_CURRENT_MA: XC330.defaultMaxCurrentMa,
  XC330_HW_MAX_CURRENT_MA: XC330.hwMaxCurrentMa,
  XC430_KT_NM_PER_A: XC430.ktNmPerA,
});

// -----------------------------------------------------------------------------
// Dynamixel Mode 5 — single index-PIP teaching model
// -----------------------------------------------------------------------------

const FINGER_DT = 0.002;
const FINGER_RATIO = GEAR_RATIOS.index_pip;
const TORQUE_PER_AMP = ETA * FINGER_RATIO * XC330.ktNmPerA;
const FINGER_MIN = ROM_DEG.index_pip[0] * DEG_TO_RAD;
const FINGER_MAX = ROM_DEG.index_pip[1] * DEG_TO_RAD;

// Effective reflected inertia, viscous damping and fingertip moment arm.
// Contact is a unilateral Kelvin–Voigt spring and damper.
const INERTIA = 0.0035;          // kg m²
const VISCOUS_DAMPING = 0.035;  // Nm s/rad
const MOMENT_ARM = 0.045;       // m
const BOTTLE_STIFFNESS = 12;    // Nm/rad
const BOTTLE_DAMPING = 0.25;    // Nm s/rad
const JAM_STIFFNESS = 90;       // Nm/rad
const JAM_DAMPING = 0.9;        // Nm s/rad

const CONTACT_CURRENT_MA = 200;
const CONTACT_ERROR_RAD = 0.20;
const JAM_CURRENT_MA = 820;
const JAM_DURATION_S = 0.25;

const DEFAULT_FINGER_PARAMS = Object.freeze({
  kp: 1.8,
  kd: 0.13,
  currentLimitMa: XC330.defaultMaxCurrentMa,
  objectMode: "bottle",
  objectPosRad: 0.85,
});

function torqueLimitNm(currentMa) {
  return TORQUE_PER_AMP * Math.max(
    0,
    currentMa - XC330.noLoadCurrentMa,
  ) / 1000;
}

function currentFromTorqueMa(torqueNm, currentLimitMa) {
  if (Math.abs(torqueNm) < 1e-5) return 0;

  const magnitude = XC330.noLoadCurrentMa
    + 1000 * Math.abs(torqueNm) / TORQUE_PER_AMP;

  return Math.sign(torqueNm) * Math.min(magnitude, currentLimitMa);
}

export class Mode5FingerSim {
  constructor(params = {}) {
    this.params = { ...DEFAULT_FINGER_PARAMS };
    this.reset();
    this.setParams(params);
  }

  reset() {
    this.q = 0;
    this.qDot = 0;
    this.qCmd = 0;
    this.currentMa = 0;
    this.torqueNm = 0;
    this.contactForceN = 0;
    this.jamTimerS = 0;
    this.timeS = 0;
    this.status = "IDLE";
    this.contactDetector = "IDLE";
    this._jamLatched = false;
    this._closing = false;
    this._contactSeen = false;
    this._lastCommand = 0;

    return this.telemetry;
  }

  get state() {
    return this.telemetry;
  }

  get telemetry() {
    return {
      timeS: this.timeS,
      q: this.q,
      qDot: this.qDot,
      qCmd: this.qCmd,
      qDeg: this.q * RAD_TO_DEG,
      qCmdDeg: this.qCmd * RAD_TO_DEG,
      errorRad: this.qCmd - this.q,
      currentMa: this.currentMa,
      torqueNm: this.torqueNm,
      contactForceN: this.contactForceN,
      jamTimerS: this.jamTimerS,
      status: this.status,
      contactDetector: this.contactDetector,
      currentLimitMa: this.params.currentLimitMa,
      torqueLimitNm: torqueLimitNm(this.params.currentLimitMa),
      objectMode: this.params.objectMode,
      objectPosRad: this.params.objectPosRad,
      jamLatched: this._jamLatched,
    };
  }

  setParams(p = {}) {
    if (!p || typeof p !== "object" || Array.isArray(p)) {
      throw new TypeError("Parameters must be an object");
    }

    const next = { ...this.params };

    for (const key of ["kp", "kd", "currentLimitMa", "objectPosRad"]) {
      if (Object.hasOwn(p, key)) next[key] = finite(p[key], key);
    }

    if (Object.hasOwn(p, "objectMode")) {
      next.objectMode = p.objectMode;
    }

    if (!["bottle", "air", "jam"].includes(next.objectMode)) {
      throw new RangeError("objectMode must be bottle, air or jam");
    }

    if (next.kp < 0 || next.kd < 0) {
      throw new RangeError("Controller gains must be nonnegative");
    }

    next.currentLimitMa = clamp(
      next.currentLimitMa,
      XC330.minCurrentMa,
      XC330.hwMaxCurrentMa,
    );

    next.objectPosRad = clamp(
      next.objectPosRad,
      FINGER_MIN,
      FINGER_MAX,
    );

    const command = Object.hasOwn(p, "qCmd")
      ? clamp(finite(p.qCmd, "qCmd"), FINGER_MIN, FINGER_MAX)
      : this.qCmd;

    if (
      next.objectMode !== this.params.objectMode
      || next.objectPosRad !== this.params.objectPosRad
    ) {
      this._contactSeen = false;
    }

    this.params = next;
    this.qCmd = command;

    return this.telemetry;
  }

  _contactTorque(q, qDot) {
    const { objectMode, objectPosRad } = this.params;

    if (objectMode === "air") return 0;

    // A jam obstructs motion near the open position.
    const stop = objectMode === "jam"
      ? Math.min(objectPosRad, 0.08)
      : objectPosRad;

    const penetration = q - stop;
    if (penetration <= 0) return 0;

    const stiffness = objectMode === "jam"
      ? JAM_STIFFNESS
      : BOTTLE_STIFFNESS;

    const damping = objectMode === "jam"
      ? JAM_DAMPING
      : BOTTLE_DAMPING;

    return Math.max(0, stiffness * penetration + damping * qDot);
  }

  _motorTorque(q, qDot) {
    if (this._jamLatched) return 0;

    const { kp, kd, currentLimitMa } = this.params;
    const limit = torqueLimitNm(currentLimitMa);
    const demand = kp * (this.qCmd - q) - kd * qDot;

    return clamp(demand, -limit, limit);
  }

  _acceleration(q, qDot) {
    const motor = this._motorTorque(q, qDot);
    const contact = this._contactTorque(q, qDot);

    return (motor - VISCOUS_DAMPING * qDot - contact) / INERTIA;
  }

  _updateDetector(h) {
    if (this._jamLatched) {
      this.status = "JAM_ABORT";
      this.contactDetector = this.status;
      return;
    }

    const error = this.qCmd - this.q;
    const contact = this.currentMa >= CONTACT_CURRENT_MA
      && error >= CONTACT_ERROR_RAD;

    if (this.currentMa >= JAM_CURRENT_MA) {
      this.jamTimerS += h;
    } else {
      this.jamTimerS = 0;
    }

    if (this.jamTimerS >= JAM_DURATION_S - 1e-12) {
      this.jamTimerS = JAM_DURATION_S;
      this._jamLatched = true;
      this._closing = false;
      this.status = "JAM_ABORT";
      this.currentMa = 0;
      this.torqueNm = 0;
    } else if (contact) {
      this.status = "CONTACT_CONFIRMED";
      this._contactSeen = true;
    } else if (this._closing) {
      const settled = Math.abs(error) <= 0.015
        && Math.abs(this.qDot) <= 0.05;

      if (settled) {
        this.status = "MISSED_GRASP";
        this._contactSeen = false;
      } else {
        this.status = "CLOSING";
      }
    } else {
      this.status = "IDLE";
    }

    this.contactDetector = this.status;
  }

  _substep(h) {
    // Fourth-order Runge–Kutta integration of
    // q' = v
    // J v' = tau_motor - b v - tau_contact.
    const q = this.q;
    const v = this.qDot;

    const k1q = v;
    const k1v = this._acceleration(q, v);

    const k2q = v + 0.5 * h * k1v;
    const k2v = this._acceleration(
      q + 0.5 * h * k1q,
      k2q,
    );

    const k3q = v + 0.5 * h * k2v;
    const k3v = this._acceleration(
      q + 0.5 * h * k2q,
      k3q,
    );

    const k4q = v + h * k3v;
    const k4v = this._acceleration(
      q + h * k3q,
      k4q,
    );

    this.q = q + h * (k1q + 2 * k2q + 2 * k3q + k4q) / 6;
    this.qDot = v + h * (k1v + 2 * k2v + 2 * k3v + k4v) / 6;

    if (this.q <= FINGER_MIN) {
      this.q = FINGER_MIN;
      this.qDot = Math.max(0, this.qDot);
    } else if (this.q >= FINGER_MAX) {
      this.q = FINGER_MAX;
      this.qDot = Math.min(0, this.qDot);
    }

    this.torqueNm = this._motorTorque(this.q, this.qDot);
    this.currentMa = currentFromTorqueMa(
      this.torqueNm,
      this.params.currentLimitMa,
    );

    this.contactForceN = this._contactTorque(this.q, this.qDot)
      / MOMENT_ARM;

    this.timeS += h;
    this._updateDetector(h);
  }

  step(dt = FINGER_DT) {
    finite(dt, "dt");

    if (dt < 0) {
      throw new RangeError("dt must be nonnegative");
    }

    this.qCmd = clamp(
      finite(this.qCmd, "qCmd"),
      FINGER_MIN,
      FINGER_MAX,
    );

    if (this.qCmd !== this._lastCommand) {
      this._closing = this.qCmd > this.q + 1e-6;
      this._contactSeen = false;
      this._lastCommand = this.qCmd;
    }

    const wholeSteps = Math.floor(dt / FINGER_DT);

    for (let i = 0; i < wholeSteps; i++) {
      this._substep(FINGER_DT);
    }

    const remainder = dt - wholeSteps * FINGER_DT;
    if (remainder > 1e-12) this._substep(remainder);

    return this.telemetry;
  }
}

// -----------------------------------------------------------------------------
// UR5 — simplified three-revolute-joint planar kinematics
// -----------------------------------------------------------------------------

const DEFAULT_LINKS = Object.freeze([0.425, 0.39225, 0.10915]);
const DEFAULT_SEED = Object.freeze([0.35, -0.85, 0.5]);

function validateTriple(values, name, positive = false) {
  if (!values || values.length !== 3) {
    throw new RangeError(`${name} requires exactly three values`);
  }

  return Array.from(values, (value, i) => {
    finite(value, `${name}[${i}]`);

    if (positive && value <= 0) {
      throw new RangeError(`${name}[${i}] must be positive`);
    }

    return value;
  });
}

function planarChain(q, links) {
  let x = 0;
  let y = 0;
  let theta = 0;

  const points = [{ x: 0, y: 0 }];

  for (let i = 0; i < 3; i++) {
    theta += q[i];
    x += links[i] * Math.cos(theta);
    y += links[i] * Math.sin(theta);

    points.push({ x, y });
  }

  return { x, y, theta, points };
}

export function forwardKinematics(q, links = DEFAULT_LINKS) {
  const angles = validateTriple(q, "q");
  const lengths = validateTriple(links, "links", true);
  const chain = planarChain(angles, lengths);

  return {
    ...chain,
    joints: chain.points,
    endEffector: { x: chain.x, y: chain.y },
  };
}

export function solvePlanarUR5IK(
  targetX,
  targetY,
  qSeed = DEFAULT_SEED,
  links = DEFAULT_LINKS,
) {
  finite(targetX, "targetX");
  finite(targetY, "targetY");

  const lengths = validateTriple(links, "links", true);
  const seed = validateTriple(qSeed, "qSeed");

  const maxReach = lengths.reduce((sum, length) => sum + length, 0);
  const minReach = Math.max(0, 2 * Math.max(...lengths) - maxReach);
  const radius = Math.hypot(targetX, targetY);
  const reachable = radius <= maxReach + 1e-10
    && radius >= minReach - 1e-10;

  const projectedRadius = clamp(radius, minReach, maxReach);
  const direction = radius > 1e-12
    ? Math.atan2(targetY, targetX)
    : seed[0];

  const goalX = projectedRadius * Math.cos(direction);
  const goalY = projectedRadius * Math.sin(direction);

  const tolerance = 1e-6;
  const maxIterations = 180;
  const maxJointStep = 0.22;
  let iterations = 0;
  let bestQ = seed.slice();
  let bestError = Infinity;
  let lastDamping = 0;

  // Alternate seeds allow escape from straight-arm singularities while
  // preserving the caller's seed whenever its local solution converges.
  const seeds = [
    seed,
    [direction - 0.55, 1.1, -0.55],
    [direction + 0.55, -1.1, 0.55],
    [direction - 1.2, 2.4, 0.6],
    [direction + 1.2, -2.4, -0.6],
  ];

  for (const initial of seeds) {
    let q = initial.slice();

    for (let iteration = 0; iteration < maxIterations; iteration++) {
      iterations++;

      const fk = planarChain(q, lengths);
      const ex = goalX - fk.x;
      const ey = goalY - fk.y;
      const error = Math.hypot(ex, ey);

      if (error < bestError) {
        bestError = error;
        bestQ = q.slice();
      }

      if (error <= tolerance) break;

      // J_i = z_hat × (p_end - p_i).
      const jx = [];
      const jy = [];

      let a = 0;
      let b = 0;
      let c = 0;

      for (let i = 0; i < 3; i++) {
        jx[i] = -(fk.y - fk.points[i].y);
        jy[i] = fk.x - fk.points[i].x;

        a += jx[i] * jx[i];
        b += jx[i] * jy[i];
        c += jy[i] * jy[i];
      }

      // Smallest singular value of the 2×3 Jacobian.
      const sigmaMin = Math.sqrt(Math.max(
        0,
        0.5 * (a + c - Math.hypot(a - c, 2 * b)),
      ));

      const singularity = Math.max(0, 1 - sigmaMin / 0.06);
      let damping = 0.0001
        + 0.025 * singularity ** 2 * Math.min(1, error / 0.02);

      let accepted = false;

      for (let attempt = 0; attempt < 7; attempt++) {
        // Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e.
        const aa = a + damping * damping;
        const cc = c + damping * damping;
        const determinant = aa * cc - b * b;

        if (determinant <= Number.EPSILON ** 2) {
          damping *= 5;
          continue;
        }

        const ux = (cc * ex - b * ey) / determinant;
        const uy = (aa * ey - b * ex) / determinant;

        const dq = jx.map((value, i) => value * ux + jy[i] * uy);
        const largest = Math.max(...dq.map(Math.abs));
        const scale = largest > maxJointStep
          ? maxJointStep / largest
          : 1;

        const candidate = q.map((angle, i) => angle + scale * dq[i]);
        const next = planarChain(candidate, lengths);
        const nextError = Math.hypot(goalX - next.x, goalY - next.y);

        if (nextError < error) {
          q = candidate;
          lastDamping = damping;
          accepted = true;

          if (nextError < bestError) {
            bestError = nextError;
            bestQ = candidate.slice();
          }

          break;
        }

        damping *= 5;
      }

      if (!accepted) break;
    }

    if (bestError <= tolerance) break;
  }

  // Select equivalent angular representations nearest the supplied seed.
  const q = bestQ.map((angle, i) => (
    seed[i] + Math.atan2(
      Math.sin(angle - seed[i]),
      Math.cos(angle - seed[i]),
    )
  ));

  const fk = forwardKinematics(q, lengths);
  const error = Math.hypot(targetX - fk.x, targetY - fk.y);

  return {
    q,
    x: fk.x,
    y: fk.y,
    theta: fk.theta,
    points: fk.points,
    joints: fk.points,
    endEffector: fk.endEffector,
    error,
    errorM: error,
    errorMm: error * 1000,
    iterations,
    reachable,
    converged: reachable && error <= tolerance,
    damping: lastDamping,
    target: { x: targetX, y: targetY },
    projectedTarget: { x: goalX, y: goalY },
  };
}

// Normalized time t and unit displacement.
// For displacement D and duration T, scale velocity by D/T
// and acceleration by D/T².
// Instantaneous jumps and endpoint impulses have no finite derivative.
// Teleport therefore reports zero ordinary velocity and acceleration.

export function trajectoryProfile(t, mode = "scurve") {
  finite(t, "t");

  if (!["teleport", "linear", "scurve"].includes(mode)) {
    throw new RangeError("mode must be teleport, linear or scurve");
  }

  if (t < 0) return { pos: 0, vel: 0, acc: 0 };

  if (mode === "teleport" || t >= 1) {
    return { pos: 1, vel: 0, acc: 0 };
  }

  if (mode === "linear") {
    return { pos: t, vel: 1, acc: 0 };
  }

  // Quintic minimum-jerk interpolation with zero endpoint velocity
  // and acceleration.
  const t2 = t * t;
  const t3 = t2 * t;

  return {
    pos: t3 * (10 + t * (-15 + 6 * t)),
    vel: 30 * t2 * (1 - t) ** 2,
    acc: 60 * t * (1 - t) * (1 - 2 * t),
  };
}

// -----------------------------------------------------------------------------
// Stereo triangulation — rectified two-view planar pinhole model
// -----------------------------------------------------------------------------

const CAMERA = Object.freeze({
  focalPx: 800,
  widthPx: 1280,
  heightPx: 720,
  cx: 640,
  cy: 360,
});

function gaussianNoise(sigma) {
  if (sigma === 0) return 0;

  const u = 1 - Math.random();
  const v = Math.random();

  return sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function stereoTriangulate2D(
  targetX,
  targetY,
  camLeftX,
  camRightX,
  camZ,
  noisePx = 0,
) {
  finite(targetX, "targetX");
  finite(targetY, "targetY");
  finite(camLeftX, "camLeftX");
  finite(camRightX, "camRightX");
  finite(camZ, "camZ");
  finite(noisePx, "noisePx");

  if (noisePx < 0) {
    throw new RangeError("noisePx must be nonnegative");
  }

  if (Math.abs(camRightX - camLeftX) < 1e-12) {
    throw new RangeError("Stereo cameras require a nonzero baseline");
  }

  // World coordinates are (X,Y). Both cameras lie at Y = camZ
  // and look along decreasing Y. Optical depth is camZ - Y.
  const depth = camZ - targetY;

  if (depth <= 1e-9) {
    throw new RangeError("The target must lie in front of both cameras");
  }

  const { focalPx: f, cx, cy } = CAMERA;

  function observe(cameraX) {
    return {
      u: cx + f * (targetX - cameraX) / depth + gaussianNoise(noisePx),
      v: cy + gaussianNoise(noisePx),
    };
  }

  const uvLeft = observe(camLeftX);
  const uvRight = observe(camRightX);

  const leftSlope = (uvLeft.u - cx) / f;
  const rightSlope = (uvRight.u - cx) / f;

  // Normalized planar projection matrix:
  //
  //     [ 1   0  -cameraX ]
  // P = [ 0  -1    camZ   ]
  //
  // For homogeneous world point H = [X,Y,W]ᵀ,
  // each image observation produces (P₀ - slope P₁) H = 0.
  // The cross product spans the right null space of the two DLT rows.

  const rowLeft = [
    1,
    leftSlope,
    -camLeftX - leftSlope * camZ,
  ];

  const rowRight = [
    1,
    rightSlope,
    -camRightX - rightSlope * camZ,
  ];

  const homogeneous = cross3(rowLeft, rowRight);
  const w = homogeneous[2];

  function makeRay(cameraX, slope) {
    const norm = Math.hypot(slope, 1);
    const origin = { x: cameraX, y: camZ };
    const direction = { x: slope / norm, y: -1 / norm };

    return {
      origin,
      direction,
      from: origin,
      to: {
        x: cameraX + slope * depth,
        y: camZ - depth,
      },
    };
  }

  const rays = [
    makeRay(camLeftX, leftSlope),
    makeRay(camRightX, rightSlope),
  ];

  const disparityPx = uvLeft.u - uvRight.u;

  if (Math.abs(w) < 1e-12) {
    return {
      estX: NaN,
      estY: NaN,
      errMm: Infinity,
      reprojPx: Infinity,
      rays,
      uvLeft,
      uvRight,
      disparityPx,
      valid: false,
    };
  }

  const estX = homogeneous[0] / w;
  const estY = homogeneous[1] / w;
  const estimatedDepth = camZ - estY;

  const errMm = 1000 * Math.hypot(estX - targetX, estY - targetY);

  // Two horizontal observations determine the planar point exactly.
  // Independent vertical noise provides the out-of-plane reprojection
  // residual against the known epipolar plane v = cy.
  function reprojectionSquared(cameraX, observation) {
    const predictedU = cx + f * (estX - cameraX) / estimatedDepth;
    const du = predictedU - observation.u;
    const dv = cy - observation.v;

    return du * du + dv * dv;
  }

  const valid = Number.isFinite(estX)
    && Number.isFinite(estY)
    && estimatedDepth > 1e-9;

  const reprojPx = valid
    ? Math.sqrt((
      reprojectionSquared(camLeftX, uvLeft)
      + reprojectionSquared(camRightX, uvRight)
    ) / 2)
    : Infinity;

  if (valid) {
    for (const ray of rays) {
      ray.to = { x: estX, y: estY };
    }
  }

  return {
    estX,
    estY,
    errMm,
    reprojPx,
    rays,
    uvLeft,
    uvRight,
    disparityPx,
    valid,
  };
}