import {
  ORCA_SPECS,
  TASK_PRESETS,
  Mode5FingerSim,
  forwardKinematics,
  solvePlanarUR5IK,
  trajectoryProfile,
  stereoTriangulate2D,
} from './sim_engine.js';
import {
  PRESENTATION_STOPS,
  RECALL_CARDS,
  SCORECARD_ROWS,
  EXAM_QUESTIONS,
} from './presentation_data.js';

const SVG_CHECK = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`;
const SVG_BULLET = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>`;

const LAB_TITLES = {
  'tendon-spool-mechanics': 'Lab 1 · XC330 Tendon & Spool Transmission Bench',
  'mode5-current-position-control': 'Lab 2 · Live Mode 5 PD + Current Saturation Oscilloscope',
  'tactile-less-contact-stall-detection': 'Lab 3 · Tactile-Less Contact vs Empty Air vs Jam Guard',
  'hand-synergies-current-budgets': 'Lab 4 · 17-DOF ORCA Hand Synergies & Current Budgets',
  'ur5-arm-complementing-hand': 'Lab 5 · Drag-Target UR5 Damped-IK & S-Curve Trajectory',
  'stereo-aruco-fixture-reindexing': 'Lab 6 · Overhead Stereo ArUco DLT & 2-Stage Pick-and-Reset',
};

const state = {
  modules: [],
  activeIdx: 0,
  solved: new Set(JSON.parse(localStorage.getItem('orca_classroom_solved') || '[]')),
  quizPicked: {},
  t: 0,
  lastTs: 0,

  // Lab 1: Tendon & Spool
  lab1: { currentMa: 550, gearRatio: 1.15, eta: 0.85, motorAngle: 0 },

  // Lab 2: Mode 5 PD + Current Saturation
  lab2Sim: new Mode5FingerSim({ kp: 6.5, kd: 0.45, currentLimitMa: 300, objectMode: 'bottle', objectPosRad: 0.78 }),
  lab2: { mode: 'mode5', kp: 6.5, kd: 0.45, currentLimitMa: 300, qCmdRad: 1.25, history: [] },

  // Lab 3: Contact & Stall Detection
  lab3Sim: new Mode5FingerSim({ kp: 7.5, kd: 0.35, currentLimitMa: 550, objectMode: 'bottle', objectPosRad: 0.78 }),
  lab3: { objectMode: 'bottle', stallThreshRad: 0.20, currentThreshMa: 200, history: [], running: true },

  // Lab 4: 17-DOF Hand Synergies
  lab4: { preset: 'bottle', synergy: 1.0, skinMode: 'mujoco' },

  // Lab 5: UR5 IK & S-Curve
  lab5: {
    links: [0.425, 0.392, 0.145],
    q: [0.65, -1.15, 0.45],
    qStart: [0.65, -1.15, 0.45],
    qGoal: [0.65, -1.15, 0.45],
    targetX: 0.56,
    targetY: 0.28,
    damping: 0.06,
    profile: 'scurve',
    moveT: 1.0,
    dragging: false,
  },

  // Lab 6: Stereo ArUco & 2-Stage Pick-and-Reset
  lab6: {
    bottleX: 0.065,
    bottleY: 0.045,
    noisePx: 0.4,
    benchTags: 4,
    dragging: false,
    resetPhase: 'idle', // 'idle' | 'approach' | 'carry' | 'seated'
    resetT: 0,
    startX: 0.065,
    startY: 0.045,
  },
};

const els = {
  nav: document.getElementById('module-nav'),
  progressCount: document.getElementById('progress-count'),
  progressFill: document.getElementById('progress-fill'),
  title: document.getElementById('lesson-title'),
  step: document.getElementById('lesson-step'),
  duration: document.getElementById('lesson-duration'),
  lead: document.getElementById('lesson-lead'),
  labTitle: document.getElementById('lab-title'),
  labReadouts: document.getElementById('lab-readouts'),
  labControls: document.getElementById('lab-controls'),
  canvas: document.getElementById('lab-canvas'),
  intuition: document.getElementById('lesson-intuition'),
  analogyTitle: document.getElementById('lesson-analogy-title'),
  analogyStory: document.getElementById('lesson-analogy-story'),
  deepDive: document.getElementById('lesson-deep-dive'),
  loop: document.getElementById('lesson-loop'),
  equation: document.getElementById('lesson-equation'),
  equationCaption: document.getElementById('lesson-equation-caption'),
  takeaways: document.getElementById('lesson-takeaways'),
  cern: document.getElementById('lesson-cern'),
  experiment: document.getElementById('lesson-experiment'),
  glossary: document.getElementById('lesson-glossary'),
  pitfalls: document.getElementById('lesson-pitfalls'),
  quizQuestion: document.getElementById('quiz-question'),
  quizOptions: document.getElementById('quiz-options'),
  quizFeedback: document.getElementById('quiz-feedback'),
  btnPrev: document.getElementById('btn-prev'),
  btnNext: document.getElementById('btn-next'),
  themeToggle: document.getElementById('theme-toggle'),
  iconMoon: document.getElementById('icon-moon'),
  iconSun: document.getElementById('icon-sun'),
};

function applyTheme(theme) {
  const isDark = theme === 'dark';
  document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
  els.iconMoon.hidden = isDark;
  els.iconSun.hidden = !isDark;
  els.themeToggle.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
  els.themeToggle.title = isDark ? 'Switch to light mode' : 'Switch to dark mode';
  localStorage.setItem('orca_classroom_theme', isDark ? 'dark' : 'light');
}

(function initTheme() {
  const saved = localStorage.getItem('orca_classroom_theme');
  const preferred = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  applyTheme(saved || preferred);
  els.themeToggle.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    applyTheme(cur === 'dark' ? 'light' : 'dark');
  });
})();

const ctx = els.canvas.getContext('2d');

function saveProgress() {
  localStorage.setItem('orca_classroom_solved', JSON.stringify([...state.solved]));
}

function updateProgressUI() {
  const total = state.modules.length || 6;
  const done = state.solved.size;
  els.progressCount.textContent = `${done} / ${total}`;
  els.progressFill.style.width = `${(done / total) * 100}%`;
}

function renderNav() {
  els.nav.innerHTML = '';
  state.modules.forEach((m, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'nav-item';
    if (idx === state.activeIdx) btn.setAttribute('aria-current', 'page');
    const done = state.solved.has(m.id);
    btn.innerHTML = `
      <span class="nav-index">${String(idx + 1).padStart(2, '0')}</span>
      <span class="nav-label">${m.shortTitle}</span>
      <span class="nav-status">${done ? SVG_CHECK : ''}</span>
    `;
    btn.addEventListener('click', () => selectModule(idx));
    els.nav.appendChild(btn);
  });
}

function addSlider(parent, { label, min, max, step, value, format, onInput }) {
  const wrap = document.createElement('div');
  wrap.className = 'control-group';
  const hdr = document.createElement('div');
  hdr.className = 'control-header';
  const lbl = document.createElement('span');
  lbl.textContent = label;
  const out = document.createElement('output');
  out.textContent = format(value);
  hdr.append(lbl, out);
  const input = document.createElement('input');
  input.type = 'range';
  input.min = min;
  input.max = max;
  input.step = step;
  input.value = value;
  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    out.textContent = format(v);
    onInput(v);
  });
  wrap.append(hdr, input);
  parent.appendChild(wrap);
  return { input, out };
}

function addSegmented(parent, { label, options, value, onChange }) {
  const wrap = document.createElement('div');
  wrap.className = 'control-group';
  const hdr = document.createElement('div');
  hdr.className = 'control-header';
  const lbl = document.createElement('span');
  lbl.textContent = label;
  hdr.appendChild(lbl);
  const row = document.createElement('div');
  row.className = 'segmented';
  const btns = [];
  options.forEach((opt) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'seg-btn' + (opt.value === value ? ' active' : '');
    b.textContent = opt.label;
    b.addEventListener('click', () => {
      btns.forEach((x) => x.classList.remove('active'));
      b.classList.add('active');
      onChange(opt.value);
    });
    btns.push(b);
    row.appendChild(b);
  });
  wrap.append(hdr, row);
  parent.appendChild(wrap);
}

function buildLabControls(modId) {
  els.labControls.innerHTML = '';

  if (modId === 'tendon-spool-mechanics') {
    addSlider(els.labControls, {
      label: 'Motor Current (I)',
      min: 50, max: 910, step: 10, value: state.lab1.currentMa,
      format: (v) => `${v.toFixed(0)} mA`,
      onInput: (v) => { state.lab1.currentMa = v; },
    });
    addSlider(els.labControls, {
      label: 'Spool Ratio (N_i)',
      min: 0.84, max: 1.52, step: 0.02, value: state.lab1.gearRatio,
      format: (v) => `${v.toFixed(2)}x`,
      onInput: (v) => { state.lab1.gearRatio = v; },
    });
    addSlider(els.labControls, {
      label: 'Tendon Efficiency (eta)',
      min: 0.60, max: 1.00, step: 0.01, value: state.lab1.eta,
      format: (v) => `${Math.round(v * 100)}%`,
      onInput: (v) => { state.lab1.eta = v; },
    });
    addSegmented(els.labControls, {
      label: 'Jump to real ORCA joint',
      value: 'index_mcp',
      options: [
        { value: 'thumb_cmc', label: 'Thumb CMC (0.84x)' },
        { value: 'index_mcp', label: 'Index MCP (0.96x)' },
        { value: 'wrist', label: 'Wrist (1.52x)' },
      ],
      onChange: (jName) => {
        const j = ORCA_SPECS.joints.find((x) => x.name === jName);
        if (j) {
          state.lab1.gearRatio = +j.N_i.toFixed(2);
          buildLabControls(modId);
        }
      },
    });
  } else if (modId === 'mode5-current-position-control') {
    addSegmented(els.labControls, {
      label: 'Controller Mode',
      value: state.lab2.mode,
      options: [
        { value: 'mode5', label: 'Mode 5 (Capped)' },
        { value: 'position', label: 'Pure Position' },
      ],
      onChange: (m) => {
        state.lab2.mode = m;
        const cap = m === 'position' ? 910 : state.lab2.currentLimitMa;
        state.lab2Sim.setParams({ currentLimitMa: cap });
      },
    });
    addSlider(els.labControls, {
      label: 'Current Ceiling (I_lim)',
      min: 80, max: 910, step: 10, value: state.lab2.currentLimitMa,
      format: (v) => `${v.toFixed(0)} mA`,
      onInput: (v) => {
        state.lab2.currentLimitMa = v;
        if (state.lab2.mode === 'mode5') state.lab2Sim.setParams({ currentLimitMa: v });
      },
    });
    addSlider(els.labControls, {
      label: 'Stiffness Gain (Kp)',
      min: 1.0, max: 20.0, step: 0.5, value: state.lab2.kp,
      format: (v) => v.toFixed(1),
      onInput: (v) => { state.lab2.kp = v; state.lab2Sim.setParams({ kp: v }); },
    });
    addSlider(els.labControls, {
      label: 'Damping Gain (Kd)',
      min: 0.05, max: 1.5, step: 0.05, value: state.lab2.kd,
      format: (v) => v.toFixed(2),
      onInput: (v) => { state.lab2.kd = v; state.lab2Sim.setParams({ kd: v }); },
    });
    const row = document.createElement('div');
    row.className = 'action-row';
    const bClose = document.createElement('button');
    bClose.type = 'button';
    bClose.className = 'btn btn-primary';
    bClose.textContent = 'Close on cup';
    bClose.addEventListener('click', () => {
      state.lab2.qCmdRad = 1.28;
      state.lab2Sim.setParams({ qCmd: 1.28, currentLimitMa: state.lab2.mode === 'position' ? 910 : state.lab2.currentLimitMa });
    });
    const bOpen = document.createElement('button');
    bOpen.type = 'button';
    bOpen.className = 'btn btn-scope-ghost';
    bOpen.textContent = 'Release';
    bOpen.addEventListener('click', () => {
      state.lab2.qCmdRad = 0.08;
      state.lab2Sim.setParams({ qCmd: 0.08 });
    });
    row.append(bClose, bOpen);
    els.labControls.appendChild(row);
  } else if (modId === 'tactile-less-contact-stall-detection') {
    addSegmented(els.labControls, {
      label: 'Test Scenario',
      value: state.lab3.objectMode,
      options: [
        { value: 'bottle', label: 'Bottle' },
        { value: 'air', label: 'Empty Air' },
        { value: 'jam', label: 'Hard Jam' },
      ],
      onChange: (mode) => {
        state.lab3.objectMode = mode;
        const limit = mode === 'jam' ? 910 : 550;
        state.lab3Sim.reset();
        state.lab3Sim.setParams({ objectMode: mode, currentLimitMa: limit, kp: 8.5, kd: 0.32, qCmd: 1.35 });
        state.lab3.history = [];
      },
    });
    addSlider(els.labControls, {
      label: 'Stall Threshold (q_err)',
      min: 0.05, max: 0.45, step: 0.01, value: state.lab3.stallThreshRad,
      format: (v) => `${v.toFixed(2)} rad`,
      onInput: (v) => { state.lab3.stallThreshRad = v; },
    });
    addSlider(els.labControls, {
      label: 'Current Threshold',
      min: 100, max: 500, step: 10, value: state.lab3.currentThreshMa,
      format: (v) => `${v.toFixed(0)} mA`,
      onInput: (v) => { state.lab3.currentThreshMa = v; },
    });
    const row = document.createElement('div');
    row.className = 'action-row';
    const bRun = document.createElement('button');
    bRun.type = 'button';
    bRun.className = 'btn btn-primary';
    bRun.textContent = 'Run close test';
    bRun.addEventListener('click', () => {
      const limit = state.lab3.objectMode === 'jam' ? 910 : 550;
      state.lab3Sim.reset();
      state.lab3Sim.setParams({ objectMode: state.lab3.objectMode, currentLimitMa: limit, kp: 8.5, kd: 0.32, qCmd: 1.35 });
      state.lab3.history = [];
    });
    row.appendChild(bRun);
    els.labControls.appendChild(row);
  } else if (modId === 'hand-synergies-current-budgets') {
    addSegmented(els.labControls, {
      label: 'Workbench Task Preset',
      value: state.lab4.preset,
      options: [
        { value: 'open', label: 'Open' },
        { value: 'bottle', label: 'Bottle' },
        { value: 'drill', label: 'Drill' },
        { value: 'rj45', label: 'RJ45' },
        { value: 'cutter', label: 'Cutter' },
      ],
      onChange: (p) => { state.lab4.preset = p; },
    });
    addSlider(els.labControls, {
      label: 'Synergy Blend (s)',
      min: 0.0, max: 1.0, step: 0.02, value: state.lab4.synergy,
      format: (v) => `${Math.round(v * 100)}%`,
      onInput: (v) => { state.lab4.synergy = v; },
    });
    addSegmented(els.labControls, {
      label: 'Fingertip Surface',
      value: state.lab4.skinMode,
      options: [
        { value: 'mujoco', label: 'MuJoCo Rigid' },
        { value: 'silicone', label: 'Real Silicone' },
      ],
      onChange: (m) => { state.lab4.skinMode = m; },
    });
  } else if (modId === 'ur5-arm-complementing-hand') {
    addSegmented(els.labControls, {
      label: 'Trajectory Blending',
      value: state.lab5.profile,
      options: [
        { value: 'scurve', label: 'S-Curve' },
        { value: 'linear', label: 'Linear' },
        { value: 'teleport', label: 'Teleport' },
      ],
      onChange: (m) => { state.lab5.profile = m; state.lab5.moveT = 0; },
    });
    addSlider(els.labControls, {
      label: 'IK Damping (lambda)',
      min: 0.005, max: 0.25, step: 0.005, value: state.lab5.damping,
      format: (v) => v.toFixed(3),
      onInput: (v) => { state.lab5.damping = v; },
    });
    const row = document.createElement('div');
    row.className = 'action-row';
    const bDemo = document.createElement('button');
    bDemo.type = 'button';
    bDemo.className = 'btn btn-primary';
    bDemo.textContent = 'Move to Station';
    bDemo.addEventListener('click', () => {
      const alt = state.lab5.targetX > 0.50;
      triggerUR5Target(alt ? 0.34 : 0.66, alt ? 0.42 : 0.22);
    });
    row.appendChild(bDemo);
    els.labControls.appendChild(row);
  } else if (modId === 'stereo-aruco-fixture-reindexing') {
    addSlider(els.labControls, {
      label: 'Camera Pixel Noise',
      min: 0.0, max: 3.0, step: 0.1, value: state.lab6.noisePx,
      format: (v) => `${v.toFixed(1)} px`,
      onInput: (v) => { state.lab6.noisePx = v; },
    });
    addSegmented(els.labControls, {
      label: 'Bench Calibration Tags',
      value: String(state.lab6.benchTags),
      options: [
        { value: '4', label: 'All 4 Tags (1.3 mm)' },
        { value: '3', label: '3 Tags (Degraded)' },
      ],
      onChange: (v) => { state.lab6.benchTags = parseInt(v, 10); },
    });
    const row = document.createElement('div');
    row.className = 'action-row';
    const bReset = document.createElement('button');
    bReset.type = 'button';
    bReset.className = 'btn btn-primary';
    bReset.textContent = 'Run Pick & Reset';
    bReset.addEventListener('click', () => {
      state.lab6.startX = state.lab6.bottleX;
      state.lab6.startY = state.lab6.bottleY;
      state.lab6.resetPhase = 'approach';
      state.lab6.resetT = 0;
    });
    const bBump = document.createElement('button');
    bBump.type = 'button';
    bBump.className = 'btn btn-scope-ghost';
    bBump.textContent = 'Bump Bottle';
    bBump.addEventListener('click', () => {
      state.lab6.resetPhase = 'idle';
      state.lab6.bottleX = (Math.random() > 0.5 ? 1 : -1) * (0.045 + Math.random() * 0.045);
      state.lab6.bottleY = (Math.random() - 0.5) * 0.06;
    });
    row.append(bReset, bBump);
    els.labControls.appendChild(row);
  }
}

function triggerUR5Target(tx, ty) {
  state.lab5.targetX = tx;
  state.lab5.targetY = ty;
  state.lab5.qStart = [...state.lab5.q];
  const sol = solvePlanarUR5IK(tx, ty, state.lab5.q, state.lab5.links, { damping: state.lab5.damping });
  state.lab5.qGoal = sol.q;
  state.lab5.moveT = 0;
}

function renderQuiz(mod) {
  els.quizQuestion.textContent = mod.quiz.question;
  els.quizOptions.innerHTML = '';
  const picked = state.quizPicked[mod.id];
  mod.quiz.options.forEach((optText, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'quiz-opt';
    b.textContent = optText;
    if (picked !== undefined) {
      b.disabled = true;
      if (i === mod.quiz.correctIndex) b.classList.add('is-correct');
      else if (i === picked) b.classList.add('is-wrong');
    }
    b.addEventListener('click', () => {
      state.quizPicked[mod.id] = i;
      if (i === mod.quiz.correctIndex) {
        state.solved.add(mod.id);
        saveProgress();
        updateProgressUI();
        renderNav();
      }
      renderQuiz(mod);
    });
    els.quizOptions.appendChild(b);
  });

  if (picked !== undefined) {
    const ok = picked === mod.quiz.correctIndex;
    els.quizFeedback.hidden = false;
    els.quizFeedback.className = `quiz-feedback ${ok ? 'correct' : 'wrong'}`;
    els.quizFeedback.textContent = `${ok ? 'Correct — ' : 'Not quite — '}${mod.quiz.explanation}`;
  } else {
    els.quizFeedback.hidden = true;
  }
}

function selectModule(idx) {
  state.activeIdx = Math.max(0, Math.min(state.modules.length - 1, idx));
  const mod = state.modules[state.activeIdx];
  els.title.textContent = mod.title;
  els.step.textContent = `Module ${state.activeIdx + 1} of ${state.modules.length}`;
  els.duration.textContent = `${mod.durationMin} min`;
  els.lead.textContent = mod.lead;
  els.labTitle.textContent = LAB_TITLES[mod.id] || 'Live Simulation Bench';
  els.intuition.textContent = mod.intuition;
  if (mod.realLifeExample) {
    els.analogyTitle.textContent = `Real-life example · ${mod.realLifeExample.title}`;
    els.analogyStory.textContent = mod.realLifeExample.story;
  }
  els.deepDive.innerHTML = (mod.deepDive || [])
    .map((p) => `<p class="prose-text">${p}</p>`)
    .join('');
  els.loop.innerHTML = (mod.controlLoop || [])
    .map((st, i) => `
      <div class="loop-step">
        <div class="loop-step-head"><span class="loop-num">${i + 1}</span><span>${st.stage}</span></div>
        <p>${st.detail}</p>
      </div>
    `)
    .join('');
  if (window.katex && mod.equationLatex) {
    window.katex.render(mod.equationLatex, els.equation, {
      displayMode: true,
      throwOnError: false,
      strict: false,
    });
  } else {
    els.equation.textContent = mod.equationPlain;
  }
  els.equationCaption.textContent = mod.equationPlain;
  els.experiment.textContent = mod.experimentPrompt;
  els.cern.textContent = mod.cernContext || '';
  els.takeaways.innerHTML = mod.keyTakeaways
    .map((t) => `<li>${SVG_BULLET}<span>${t}</span></li>`)
    .join('');
  els.glossary.innerHTML = (mod.glossary || [])
    .map((g) => `<div class="glossary-item"><dt class="glossary-term">${g.term}</dt><dd class="glossary-def">${g.meaning}</dd></div>`)
    .join('');
  els.pitfalls.innerHTML = (mod.pitfalls || [])
    .map((pf) => `<div class="pitfall-item"><p class="pitfall-symptom">${pf.symptom}</p><p class="pitfall-fix">${pf.causeAndFix}</p></div>`)
    .join('');

  els.btnPrev.disabled = state.activeIdx === 0;
  els.btnNext.textContent = state.activeIdx === state.modules.length - 1 ? 'Review Module 1' : 'Next module';

  // Reset live sims cleanly when switching modules
  if (mod.id === 'mode5-current-position-control') {
    state.lab2Sim.reset();
    state.lab2Sim.setParams({
      kp: state.lab2.kp, kd: state.lab2.kd,
      currentLimitMa: state.lab2.mode === 'position' ? 910 : state.lab2.currentLimitMa,
      qCmd: 1.25,
    });
    state.lab2.history = [];
  } else if (mod.id === 'tactile-less-contact-stall-detection') {
    const limit = state.lab3.objectMode === 'jam' ? 910 : 550;
    state.lab3Sim.reset();
    state.lab3Sim.setParams({ objectMode: state.lab3.objectMode, currentLimitMa: limit, kp: 8.5, kd: 0.32, qCmd: 1.35 });
    state.lab3.history = [];
  }

  buildLabControls(mod.id);
  renderQuiz(mod);
  renderNav();
}

function setReadouts(items) {
  els.labReadouts.innerHTML = items.map((it) => {
    if (it.badge) {
      return `<span class="status-badge status-${it.tone || 'idle'}">${it.value}</span>`;
    }
    return `<span class="readout-chip">${it.label} <strong>${it.value}</strong></span>`;
  }).join('');
}

// =========================================================================
// 6 Bespoke 60 FPS Canvas Labs
// =========================================================================

function clearScope(w, h) {
  ctx.fillStyle = '#11161D';
  ctx.fillRect(0, 0, w, h);
  // Subtle instrument graticule
  ctx.strokeStyle = 'rgba(143, 161, 184, 0.08)';
  ctx.lineWidth = 1;
  for (let x = 40; x < w; x += 40) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let y = 40; y < h; y += 40) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
}

function drawLab1(w, h, dt) {
  const { currentMa, gearRatio, eta } = state.lab1;
  const iEffA = Math.max(0, (currentMa - 40) / 1000);
  const motorTorque = ORCA_SPECS.XC330_KT_NM_PER_A * iEffA;
  const jointTorque = eta * gearRatio * motorTorque;
  const speedNorm = 0.84 / gearRatio;
  state.lab1.motorAngle += dt * (1.2 + (currentMa / 910) * 2.2) * speedNorm;

  setReadouts([
    { label: 'Motor tau', value: `${motorTorque.toFixed(3)} N·m` },
    { label: 'Joint tau', value: `${jointTorque.toFixed(3)} N·m` },
    { label: 'Rel. Speed', value: `${Math.round(speedNorm * 100)}%` },
    { label: 'Loss', value: `${Math.round((1 - eta) * 100)}%` },
  ]);

  clearScope(w, h);

  // Left: Forearm XC330 Motor + Spool
  const mx = 165, my = 210, spoolR = 26 + (1.52 - gearRatio) * 18;
  ctx.strokeStyle = '#3A4B63';
  ctx.fillStyle = '#1B2432';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.roundRect(mx - 65, my - 58, 130, 116, 10); ctx.fill(); ctx.stroke();

  ctx.fillStyle = '#8FA1B8';
  ctx.font = '600 12px "JetBrains Mono", monospace';
  ctx.fillText('XC330-T288-T', mx - 46, my - 38);

  // Rotating spool
  ctx.save();
  ctx.translate(mx, my + 8);
  ctx.rotate(state.lab1.motorAngle);
  ctx.fillStyle = '#2A394E';
  ctx.strokeStyle = '#4DA3FF';
  ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(0, 0, spoolR, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  for (let k = 0; k < 4; k++) {
    const a = (k * Math.PI) / 2;
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(Math.cos(a) * spoolR, Math.sin(a) * spoolR); ctx.stroke();
  }
  ctx.restore();

  // Pulley guide + Tendon line
  const px = 370, py = 185;
  const fingerBaseX = 480, fingerBaseY = 250;
  const bendAngle = -0.3 - Math.min(1.15, jointTorque * 0.95);
  const seg1 = 92, seg2 = 68;
  const j2x = fingerBaseX + Math.cos(bendAngle) * seg1;
  const j2y = fingerBaseY + Math.sin(bendAngle) * seg1;
  const tipX = j2x + Math.cos(bendAngle * 1.65) * seg2;
  const tipY = j2y + Math.sin(bendAngle * 1.65) * seg2;

  // Tendon cable colored by tension
  ctx.strokeStyle = currentMa > 650 ? '#FF8A5B' : '#F2B84B';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(mx, my + 8 - spoolR);
  ctx.lineTo(px, py);
  ctx.lineTo(fingerBaseX + 6, fingerBaseY - 14);
  ctx.lineTo(j2x, j2y - 6);
  ctx.stroke();

  // Guide pulley
  ctx.fillStyle = '#243144';
  ctx.strokeStyle = '#8FA1B8';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(px, py + 8, 11, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#8FA1B8';
  ctx.fillText(`eta=${Math.round(eta * 100)}%`, px - 28, py + 38);

  // Finger phalanges
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#DCE6F2';
  ctx.lineWidth = 18;
  ctx.beginPath(); ctx.moveTo(fingerBaseX, fingerBaseY); ctx.lineTo(j2x, j2y); ctx.stroke();
  ctx.lineWidth = 14;
  ctx.beginPath(); ctx.moveTo(j2x, j2y); ctx.lineTo(tipX, tipY); ctx.stroke();
  ctx.fillStyle = '#4DA3FF';
  ctx.beginPath(); ctx.arc(fingerBaseX, fingerBaseY, 10, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(j2x, j2y, 8, 0, Math.PI * 2); ctx.fill();

  // Right: Torque & Speed comparison bars
  const bx = 635;
  const drawBar = (y, label, frac, color, valStr) => {
    ctx.fillStyle = '#8FA1B8';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillText(label, bx, y - 8);
    ctx.fillStyle = '#1D2735';
    ctx.beginPath(); ctx.roundRect(bx, y, 170, 20, 6); ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.roundRect(bx, y, Math.max(4, Math.min(170, frac * 170)), 20, 6); ctx.fill();
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(valStr, bx, y + 36);
  };
  drawBar(100, 'JOINT TORQUE', jointTorque / 1.35, '#FF8A5B', `${jointTorque.toFixed(3)} N·m`);
  drawBar(195, 'JOINT SPEED', speedNorm, '#4DA3FF', `${Math.round(speedNorm * 100)}% nominal`);
  drawBar(290, 'CURRENT DRAW', currentMa / 910, '#2ECC71', `${currentMa} / 910 mA`);
}

function drawLab2(w, h, dt) {
  const s = state.lab2Sim.step(dt);
  state.lab2.history.push({ q: s.q, qCmd: s.qCmd, i: s.currentMa, lim: s.currentLimitMa });
  if (state.lab2.history.length > 260) state.lab2.history.shift();

  const statusTone = s.contactForceN > 0.2 ? (s.currentMa > 700 ? 'warn' : 'ok') : 'idle';
  setReadouts([
    { label: 'q_act', value: `${s.qDeg.toFixed(1)}°` },
    { label: 'I_motor', value: `${s.currentMa.toFixed(0)} mA` },
    { label: 'F_contact', value: `${s.contactForceN.toFixed(2)} N` },
    { badge: true, tone: statusTone, value: s.contactForceN > 0.2 ? (state.lab2.mode === 'position' ? 'CRUSHING RISK' : 'COMPLIANT HOLD') : 'TRACKING' },
  ]);

  clearScope(w, h);

  // Left: Finger & soft cup
  const bx = 95, by = 290;
  const cupX = 240, cupY = 205;
  const squash = Math.min(18, s.contactForceN * 1.4);
  ctx.fillStyle = s.contactForceN > 6 ? 'rgba(231, 76, 60, 0.35)' : 'rgba(77, 163, 255, 0.22)';
  ctx.strokeStyle = s.contactForceN > 6 ? '#FF6B6B' : '#4DA3FF';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.ellipse(cupX, cupY, 34 - squash * 0.65, 34 + squash * 0.35, 0, 0, Math.PI * 2);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#C4D2E3';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText('SOFT OBJECT', cupX - 38, cupY + 54);

  const a1 = -1.45 + s.q * 0.9;
  const jx = bx + Math.cos(a1) * 110;
  const jy = by + Math.sin(a1) * 110;
  const tx = jx + Math.cos(a1 + 0.45) * 85;
  const ty = jy + Math.sin(a1 + 0.45) * 85;

  // Command ghost
  const ac = -1.45 + s.qCmd * 0.9;
  const jcx = bx + Math.cos(ac) * 110;
  const jcy = by + Math.sin(ac) * 110;
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = 'rgba(77, 163, 255, 0.5)';
  ctx.lineWidth = 3;
  ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(jcx, jcy); ctx.stroke();
  ctx.setLineDash([]);

  ctx.lineCap = 'round';
  ctx.strokeStyle = '#DCE6F2';
  ctx.lineWidth = 15;
  ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(jx, jy); ctx.stroke();
  ctx.lineWidth = 11;
  ctx.beginPath(); ctx.moveTo(jx, jy); ctx.lineTo(tx, ty); ctx.stroke();

  // Right: Dual Oscilloscope (Top = Angle, Bottom = Current)
  const ox = 345, ow = w - ox - 24;
  const drawPlot = (py, ph, title, maxVal, series) => {
    ctx.fillStyle = '#151D27';
    ctx.strokeStyle = '#2B3647';
    ctx.lineWidth = 1;
    ctx.fillRect(ox, py, ow, ph);
    ctx.strokeRect(ox, py, ow, ph);
    ctx.fillStyle = '#C4D2E3';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(title, ox + 10, py + 16);

    const hist = state.lab2.history;
    if (hist.length < 2) return;
    series.forEach(({ key, color, dash }) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      hist.forEach((pt, idx) => {
        const x = ox + (idx / 260) * ow;
        const y = py + ph - 10 - (Math.max(0, Math.min(maxVal, pt[key])) / maxVal) * (ph - 28);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
    ctx.setLineDash([]);
  };

  drawPlot(24, 160, 'JOINT ANGLE (rad) — Blue: q_cmd · White: q_act', 1.6, [
    { key: 'qCmd', color: '#4DA3FF', dash: [5, 4] },
    { key: 'q', color: '#FFFFFF' },
  ]);
  drawPlot(204, 160, 'MOTOR CURRENT (mA) — Amber: I_act · Red: I_lim ceiling', 950, [
    { key: 'i', color: '#FF9E5E' },
    { key: 'lim', color: '#FF6B6B', dash: [6, 4] },
  ]);
}

function drawLab3(w, h, dt) {
  const s = state.lab3Sim.step(dt);
  const errRad = Math.max(0, s.qCmd - s.q);
  const currOnlyHit = s.currentMa >= state.lab3.currentThreshMa;
  const combinedHit = currOnlyHit && errRad >= state.lab3.stallThreshRad;
  const isJam = s.status === 'JAM_ABORT' || s.jamTimerS >= 0.25;

  state.lab3.history.push({ i: s.currentMa, err: errRad });
  if (state.lab3.history.length > 240) state.lab3.history.shift();

  const badgeTone = isJam ? 'err' : (combinedHit ? 'ok' : (currOnlyHit ? 'warn' : 'idle'));
  const badgeTxt = isJam ? 'JAM_ABORT' : (combinedHit ? 'CONTACT_CONFIRMED' : (state.lab3.objectMode === 'air' && s.timeS > 0.7 ? 'MISSED_GRASP' : 'CLOSING'));
  setReadouts([
    { label: 'I', value: `${s.currentMa.toFixed(0)} mA` },
    { label: 'q_err', value: `${errRad.toFixed(2)} rad` },
    { label: 'Jam timer', value: `${s.jamTimerS.toFixed(2)}s / 0.25s` },
    { badge: true, tone: badgeTone, value: badgeTxt },
  ]);

  clearScope(w, h);

  // Left: Detector Comparison Cards inside scope
  const drawGate = (x, y, bw, title, ok, detail, color) => {
    ctx.fillStyle = '#17202C';
    ctx.strokeStyle = ok ? color : '#2B3647';
    ctx.lineWidth = ok ? 2.5 : 1;
    ctx.beginPath(); ctx.roundRect(x, y, bw, 94, 10); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#8FA1B8';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(title, x + 14, y + 24);
    ctx.fillStyle = ok ? color : '#7B8CA3';
    ctx.font = '700 16px "Schibsted Grotesk", sans-serif';
    ctx.fillText(ok ? 'TRIGGERED' : 'NOT TRIGGERED', x + 14, y + 52);
    ctx.fillStyle = '#C7D3E3';
    ctx.font = '500 12px "JetBrains Mono", monospace';
    ctx.fillText(detail, x + 14, y + 76);
  };

  const airFalseAlarm = state.lab3.objectMode === 'air' && currOnlyHit;
  drawGate(24, 28, 300, 'NAIVE: CURRENT-ONLY DETECTOR', currOnlyHit,
    airFalseAlarm ? 'FALSE ALARM IN EMPTY AIR!' : `I=${s.currentMa.toFixed(0)} vs ${state.lab3.currentThreshMa} mA`,
    airFalseAlarm ? '#FF6B6B' : '#FFAE7A');

  drawGate(24, 142, 300, 'ORCA: CURRENT + TRACKING STALL', combinedHit,
    `I>=${state.lab3.currentThreshMa}mA & err>=${state.lab3.stallThreshRad.toFixed(2)}rad`,
    '#6CE5B1');

  drawGate(24, 256, 300, 'SAFETY: JAM GUARD (820 mA / 0.25s)', isJam,
    `Hold timer: ${s.jamTimerS.toFixed(2)} s`,
    '#FF6B6B');

  // Right: Current + Tracking Error traces
  const ox = 350, ow = w - ox - 24;
  const plot = (py, ph, label, maxV, thresh, key, color) => {
    ctx.fillStyle = '#151D27';
    ctx.strokeStyle = '#2B3647';
    ctx.lineWidth = 1;
    ctx.fillRect(ox, py, ow, ph);
    ctx.strokeRect(ox, py, ow, ph);
    ctx.fillStyle = '#8FA1B8';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(label, ox + 10, py + 16);

    // Threshold line
    const ty = py + ph - 10 - (thresh / maxV) * (ph - 28);
    ctx.strokeStyle = 'rgba(255, 107, 107, 0.7)';
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(ox, ty); ctx.lineTo(ox + ow, ty); ctx.stroke();
    ctx.setLineDash([]);

    const hist = state.lab3.history;
    if (hist.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    hist.forEach((pt, idx) => {
      const x = ox + (idx / 240) * ow;
      const y = py + ph - 10 - (Math.min(maxV, pt[key]) / maxV) * (ph - 28);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  plot(28, 155, 'CURRENT (mA) — Dashed: threshold', 950, state.lab3.currentThreshMa, 'i', '#FF9E5E');
  plot(200, 155, 'TRACKING STALL q_cmd - q_act (rad)', 1.2, state.lab3.stallThreshRad, 'err', '#4DA3FF');
}

function drawLab4(w, h) {
  const preset = TASK_PRESETS[state.lab4.preset] || TASK_PRESETS.open;
  const skinScale = state.lab4.skinMode === 'silicone' ? 0.74 : 1.0;
  const groups = ['thumb', 'index', 'middle', 'ring', 'pinky'];
  const totalBudget = groups.reduce((acc, g) => acc + (preset.currentLimitsMa[g] || 300) * skinScale, 0);

  setReadouts([
    { label: 'Active DOF', value: '17 (16 XC330 + 1 XC430)' },
    { label: 'Preset', value: state.lab4.preset.toUpperCase() },
    { label: 'Surface', value: state.lab4.skinMode === 'silicone' ? 'Silicone (~0.74x I)' : 'MuJoCo Rigid' },
    { label: 'Peak Sum', value: `${Math.round(totalBudget)} mA` },
  ]);

  clearScope(w, h);

  // Left: Stylized Kinematic ORCA Hand Schematic (Palm + 5 fingers + Wrist M1)
  const cx = 215, cy = 245;
  ctx.fillStyle = '#1B2533';
  ctx.strokeStyle = '#3B4D66';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.roundRect(cx - 68, cy - 68, 136, 118, 18); ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#8FA1B8';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText('ORCA PALM · M1 WRIST', cx - 64, cy + 72);

  const fingerDefs = [
    { key: 'thumb',  x: cx - 74, y: cy - 10, ang: -2.35, mcp: 'thumb_mcp',  pip: 'thumb_dip',  ids: 'M14-17', dy: -14 },
    { key: 'index',  x: cx - 54, y: cy - 68, ang: -1.68, mcp: 'index_mcp',  pip: 'index_pip',  ids: 'M2-4',   dy: -14 },
    { key: 'middle', x: cx - 18, y: cy - 72, ang: -1.57, mcp: 'middle_mcp', pip: 'middle_pip', ids: 'M5,9,10', dy: -26 },
    { key: 'ring',   x: cx + 22, y: cy - 70, ang: -1.46, mcp: 'ring_mcp',   pip: 'ring_pip',   ids: 'M6-8',   dy: -14 },
    { key: 'pinky',  x: cx + 56, y: cy - 62, ang: -1.34, mcp: 'pinky_mcp',  pip: 'pinky_pip',  ids: 'M11-13', dy: -14 },
  ];

  fingerDefs.forEach((f) => {
    const mcpDeg = (preset.targetDeg[f.mcp] || 0) * state.lab4.synergy;
    const pipDeg = (preset.targetDeg[f.pip] || 0) * state.lab4.synergy;
    const curl = Math.max(0, Math.min(1, (mcpDeg + pipDeg) / 180));
    const len = 96 * (1 - 0.52 * curl);
    const lim = Math.round((preset.currentLimitsMa[f.key] || 300) * skinScale);
    const col = lim >= 750 ? '#FF8A5B' : (lim >= 500 ? '#4DA3FF' : '#6CE5B1');

    const ex = f.x + Math.cos(f.ang) * len;
    const ey = f.y + Math.sin(f.ang) * len;
    ctx.strokeStyle = col;
    ctx.lineCap = 'round';
    ctx.lineWidth = 14;
    ctx.beginPath(); ctx.moveTo(f.x, f.y); ctx.lineTo(ex, ey); ctx.stroke();
    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath(); ctx.arc(ex, ey, 4.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#C4D2E3';
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.fillText(f.ids, ex - 20, ey + f.dy);
  });

  // Right: Per-Group Current Budget Bars
  const bx = 435;
  ctx.fillStyle = '#E8EEF5';
  ctx.font = '700 13px "Schibsted Grotesk", sans-serif';
  ctx.fillText('Per-Group XC330 Current Budget (max 910 mA)', bx, 46);

  groups.forEach((g, idx) => {
    const y = 76 + idx * 58;
    const rawLim = preset.currentLimitsMa[g] || 300;
    const lim = Math.round(rawLim * skinScale);
    const frac = lim / 910;
    ctx.fillStyle = '#C7D3E3';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.fillText(g.toUpperCase(), bx, y);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(`${lim} mA`, bx + 305, y);

    ctx.fillStyle = '#1D2735';
    ctx.beginPath(); ctx.roundRect(bx, y + 8, 360, 18, 6); ctx.fill();
    ctx.fillStyle = lim >= 750 ? '#FF8A5B' : (lim >= 500 ? '#4DA3FF' : '#6CE5B1');
    ctx.beginPath(); ctx.roundRect(bx, y + 8, Math.max(6, frac * 360), 18, 6); ctx.fill();
  });
}

function drawLab5(w, h, dt) {
  const L = state.lab5;
  if (L.moveT < 1.0) {
    L.moveT = Math.min(1.0, L.moveT + dt * 0.75);
    const prof = trajectoryProfile(L.moveT, L.profile);
    L.q = L.qStart.map((q0, i) => q0 + prof.pos * (L.qGoal[i] - q0));
  }
  const fk = forwardKinematics(L.q, L.links);
  const profNow = trajectoryProfile(L.moveT, L.profile);

  setReadouts([
    { label: 'TCP', value: `(${(fk.x * 1000).toFixed(0)}, ${(fk.y * 1000).toFixed(0)}) mm` },
    { label: 'Vel', value: `${profNow.vel.toFixed(2)}` },
    { label: 'Acc', value: `${profNow.acc.toFixed(2)}` },
    { label: 'Profile', value: L.profile.toUpperCase() },
  ]);

  clearScope(w, h);

  // Left: Planar UR5 Arm + Draggable Target
  const baseX = 115, baseY = 315, scale = 300;
  const toPx = (x, y) => [baseX + x * scale, baseY - y * scale];

  // Reach circle
  ctx.strokeStyle = 'rgba(143, 161, 184, 0.16)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.arc(baseX, baseY, (L.links[0] + L.links[1] + L.links[2]) * scale, -Math.PI * 0.55, 0.1); ctx.stroke();
  ctx.setLineDash([]);

  // Target crosshair
  const [txp, typ] = toPx(L.targetX, L.targetY);
  ctx.strokeStyle = '#FF9E5E';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(txp, typ, 11, 0, Math.PI * 2); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(txp - 16, typ); ctx.lineTo(txp + 16, typ); ctx.moveTo(txp, typ - 16); ctx.lineTo(txp, typ + 16); ctx.stroke();

  // Links
  const pts = fk.points.map((p) => toPx(p.x, p.y));
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#9FB1C7';
  ctx.lineWidth = 14;
  ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[1][0], pts[1][1]); ctx.stroke();
  ctx.strokeStyle = '#DCE6F2';
  ctx.lineWidth = 11;
  ctx.beginPath(); ctx.moveTo(pts[1][0], pts[1][1]); ctx.lineTo(pts[2][0], pts[2][1]); ctx.stroke();
  // ORCA Hand end-effector
  ctx.strokeStyle = '#4DA3FF';
  ctx.lineWidth = 8;
  ctx.beginPath(); ctx.moveTo(pts[2][0], pts[2][1]); ctx.lineTo(pts[3][0], pts[3][1]); ctx.stroke();

  pts.forEach((p, idx) => {
    ctx.fillStyle = idx === 3 ? '#6CE5B1' : '#0053A1';
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(p[0], p[1], idx === 0 ? 10 : 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  });

  ctx.fillStyle = '#8FA1B8';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText('DRAG TARGET IN WORKSPACE', 24, 28);

  // Right: Trajectory Profile Curves (Position, Velocity, Acceleration)
  const ox = 465, ow = w - ox - 24;
  const drawCurve = (py, ph, label, fn, minV, maxV, color) => {
    ctx.fillStyle = '#151D27';
    ctx.strokeStyle = '#2B3647';
    ctx.lineWidth = 1;
    ctx.fillRect(ox, py, ow, ph);
    ctx.strokeRect(ox, py, ow, ph);
    ctx.fillStyle = '#8FA1B8';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(label, ox + 10, py + 15);

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i <= 80; i++) {
      const u = i / 80;
      const v = fn(u);
      const x = ox + u * ow;
      const y = py + ph - 10 - ((v - minV) / (maxV - minV)) * (ph - 26);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Current time cursor
    const cxCursor = ox + L.moveT * ow;
    ctx.strokeStyle = 'rgba(255,255,255,0.45)';
    ctx.beginPath(); ctx.moveTo(cxCursor, py); ctx.lineTo(cxCursor, py + ph); ctx.stroke();
  };

  drawCurve(24, 102, 'POSITION s(t)', (u) => trajectoryProfile(u, L.profile).pos, -0.05, 1.1, '#4DA3FF');
  drawCurve(142, 102, 'VELOCITY ds/dt', (u) => trajectoryProfile(u, L.profile).vel, -0.1, 2.2, '#6CE5B1');
  drawCurve(260, 102, 'ACCELERATION d²s/dt²', (u) => trajectoryProfile(u, L.profile).acc, -7, 7, '#FF9E5E');
}

function drawLab6(w, h, dt) {
  const L = state.lab6;
  // Animate 2-stage Pick-and-Reset when triggered
  if (L.resetPhase !== 'idle') {
    L.resetT += dt * 0.65;
    if (L.resetPhase === 'approach' && L.resetT >= 1) {
      L.resetPhase = 'carry'; L.resetT = 0;
    } else if (L.resetPhase === 'carry') {
      const s = trajectoryProfile(Math.min(1, L.resetT), 'scurve').pos;
      L.bottleX = L.startX * (1 - s);
      L.bottleY = L.startY * (1 - s);
      if (L.resetT >= 1) { L.resetPhase = 'seated'; L.resetT = 0; }
    } else if (L.resetPhase === 'seated' && L.resetT >= 1.2) {
      L.resetPhase = 'idle';
    }
  }

  const extraNoise = L.benchTags === 3 ? 1.4 : 0.0;
  const tri = stereoTriangulate2D(L.bottleX, L.bottleY, -0.24, 0.24, 0.56, L.noisePx + extraNoise);
  const offsetMm = Math.hypot(L.bottleX, L.bottleY) * 1000;

  setReadouts([
    { label: 'Cup offset', value: `${offsetMm.toFixed(1)} mm` },
    { label: 'Stereo err', value: `${tri.errMm.toFixed(2)} mm` },
    { label: 'Reproj', value: `${tri.reprojPx.toFixed(2)} px` },
    { badge: true, tone: offsetMm < 3 ? 'ok' : 'warn', value: offsetMm < 3 ? 'CENTERED IN CUP' : 'NEEDS PICK & RESET' },
  ]);

  clearScope(w, h);

  // Overhead Stereo Cross-Section (X horizontal, Z vertical)
  const midX = w * 0.5;
  const benchY = 315;
  const camY = 66;
  const scaleX = 1150;
  const camLX = midX - 0.24 * scaleX;
  const camRX = midX + 0.24 * scaleX;
  const bX = midX + L.bottleX * scaleX;
  const estX = midX + (Number.isFinite(tri.estX) ? tri.estX : L.bottleX) * scaleX;

  // Aluminum gantry bar
  ctx.fillStyle = '#334155';
  ctx.fillRect(camLX - 60, camY - 14, (camRX - camLX) + 120, 12);

  // Two stereo cameras
  [
    { x: camLX, name: 'stereo_cam_left' },
    { x: camRX, name: 'stereo_cam_right' },
  ].forEach((cam) => {
    ctx.fillStyle = '#1F2A3A';
    ctx.strokeStyle = '#4DA3FF';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(cam.x - 24, camY - 4, 48, 24, 5); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#E8EEF5';
    ctx.font = '600 11px "JetBrains Mono", monospace';
    ctx.fillText(cam.name, cam.x - 52, camY - 22);
  });

  // Rotary table + Blue guide cup at center (0, 0)
  ctx.fillStyle = '#1C2430';
  ctx.strokeStyle = '#39485E';
  ctx.lineWidth = 2;
  ctx.fillRect(midX - 240, benchY, 480, 18);
  ctx.strokeRect(midX - 240, benchY, 480, 18);

  // Flared blue guide cup at midX
  ctx.fillStyle = 'rgba(0, 119, 230, 0.35)';
  ctx.strokeStyle = '#4DA3FF';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(midX - 28, benchY - 26);
  ctx.lineTo(midX - 22, benchY);
  ctx.lineTo(midX + 22, benchY);
  ctx.lineTo(midX + 28, benchY - 26);
  ctx.closePath();
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#8FA1B8';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText('BLUE GUIDE CUP (0,0)', midX - 68, benchY + 38);

  // Stereo epipolar rays
  ctx.strokeStyle = 'rgba(108, 229, 177, 0.55)';
  ctx.lineWidth = 1.8;
  ctx.setLineDash([6, 4]);
  ctx.beginPath(); ctx.moveTo(camLX, camY + 20); ctx.lineTo(estX, benchY - 56); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(camRX, camY + 20); ctx.lineTo(estX, benchY - 56); ctx.stroke();
  ctx.setLineDash([]);

  // Matte-black bottle + ArUco ID 10 top sticker
  const liftPx = L.resetPhase === 'carry' ? Math.sin(Math.min(1, L.resetT) * Math.PI) * 58 : 0;
  const byTop = benchY - 56 - liftPx;
  ctx.fillStyle = '#0D1015';
  ctx.strokeStyle = '#63768F';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.roundRect(bX - 18, byTop, 36, 56, 5); ctx.fill(); ctx.stroke();
  // Crisp white/black ArUco sticker on cap
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(bX - 11, byTop - 6, 22, 6);
  ctx.fillStyle = '#000000';
  ctx.fillRect(bX - 7, byTop - 5, 14, 4);

  // Triangulated estimate reticle
  ctx.strokeStyle = '#FF9E5E';
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(estX, byTop, 9, 0, Math.PI * 2); ctx.stroke();

  ctx.fillStyle = '#8FA1B8';
  ctx.font = '600 11px "JetBrains Mono", monospace';
  ctx.fillText('DRAG MATTE-BLACK BOTTLE HORIZONTALLY ON TABLE', 24, 28);
}

// Pointer interaction for Lab 5 (UR5 IK) and Lab 6 (Stereo Bottle)
function canvasCoords(ev) {
  const rect = els.canvas.getBoundingClientRect();
  return {
    x: ((ev.clientX - rect.left) / rect.width) * els.canvas.width,
    y: ((ev.clientY - rect.top) / rect.height) * els.canvas.height,
  };
}

els.canvas.addEventListener('pointerdown', (ev) => {
  const mod = state.modules[state.activeIdx];
  if (!mod) return;
  const pt = canvasCoords(ev);
  if (mod.id === 'ur5-arm-complementing-hand' && pt.x < 450) {
    state.lab5.dragging = true;
    const tx = Math.max(0.15, Math.min(0.85, (pt.x - 115) / 300));
    const ty = Math.max(0.05, Math.min(0.75, (315 - pt.y) / 300));
    triggerUR5Target(tx, ty);
  } else if (mod.id === 'stereo-aruco-fixture-reindexing') {
    state.lab6.dragging = true;
    state.lab6.resetPhase = 'idle';
    state.lab6.bottleX = Math.max(-0.16, Math.min(0.16, (pt.x - els.canvas.width * 0.5) / 1150));
  }
});

window.addEventListener('pointermove', (ev) => {
  const mod = state.modules[state.activeIdx];
  if (!mod) return;
  const pt = canvasCoords(ev);
  if (mod.id === 'ur5-arm-complementing-hand' && state.lab5.dragging) {
    const tx = Math.max(0.15, Math.min(0.85, (pt.x - 115) / 300));
    const ty = Math.max(0.05, Math.min(0.75, (315 - pt.y) / 300));
    triggerUR5Target(tx, ty);
  } else if (mod.id === 'stereo-aruco-fixture-reindexing' && state.lab6.dragging) {
    state.lab6.bottleX = Math.max(-0.16, Math.min(0.16, (pt.x - els.canvas.width * 0.5) / 1150));
  }
});

window.addEventListener('pointerup', () => {
  state.lab5.dragging = false;
  state.lab6.dragging = false;
});

function tick(ts) {
  const dt = state.lastTs ? Math.min(0.05, (ts - state.lastTs) / 1000) : 0.016;
  state.lastTs = ts;
  state.t += dt;

  const mod = state.modules[state.activeIdx];
  if (mod) {
    const w = els.canvas.width;
    const h = els.canvas.height;
    if (mod.id === 'tendon-spool-mechanics') drawLab1(w, h, dt);
    else if (mod.id === 'mode5-current-position-control') drawLab2(w, h, dt);
    else if (mod.id === 'tactile-less-contact-stall-detection') drawLab3(w, h, dt);
    else if (mod.id === 'hand-synergies-current-budgets') drawLab4(w, h);
    else if (mod.id === 'ur5-arm-complementing-hand') drawLab5(w, h, dt);
    else if (mod.id === 'stereo-aruco-fixture-reindexing') drawLab6(w, h, dt);
  }
  requestAnimationFrame(tick);
}

els.btnPrev.addEventListener('click', () => selectModule(state.activeIdx - 1));
els.btnNext.addEventListener('click', () => {
  selectModule(state.activeIdx === state.modules.length - 1 ? 0 : state.activeIdx + 1);
});

async function boot() {
  const resp = await fetch('./curriculum_opus.json');
  const data = await resp.json();
  state.modules = data.modules;
  updateProgressUI();
  selectModule(0);
  initStudyModes();
  requestAnimationFrame(tick);
}

/* ==================== LAB PRESENTATION, RECALL DRILL & SCORECARD ==================== */
function initStudyModes() {
  const modeTabs = Array.from(document.querySelectorAll('.mode-tab'));
  const views = {
    learn: document.getElementById('view-learn'),
    present: document.getElementById('view-present'),
    drill: document.getElementById('view-drill'),
    exam: document.getElementById('view-exam'),
    scorecard: document.getElementById('view-scorecard'),
  };
  const progressLabel = document.getElementById('progress-label');
  const presentNav = document.getElementById('present-nav');

  let activeMode = 'learn';
  let presentIdx = 0;
  let soloMode = false;
  let soloRevealed = false;

  // Recall drill state (persisted in localStorage)
  const DRILL_KEY = 'orca_classroom_drill_ratings_v1';
  let drillRatings = JSON.parse(localStorage.getItem(DRILL_KEY) || '{}');
  let drillCategory = 'All';
  let drillCardId = null;
  let drillFlipped = false;

  // Scorecard state (persisted in localStorage)
  const SCORE_KEY = 'orca_classroom_scorecard_v1';
  let scoreData = JSON.parse(localStorage.getItem(SCORE_KEY) || '{}');

  function updateSidebarProgress() {
    if (activeMode === 'learn') {
      progressLabel.textContent = 'Mastery checks';
      const n = state.solved.size;
      const tot = state.modules.length || 6;
      els.progressCount.textContent = `${n} / ${tot}`;
      els.progressFill.style.width = `${(n / tot) * 100}%`;
    } else if (activeMode === 'present') {
      progressLabel.textContent = 'Demo walk-through';
      els.progressCount.textContent = `${presentIdx + 1} / ${PRESENTATION_STOPS.length}`;
      els.progressFill.style.width = `${((presentIdx + 1) / PRESENTATION_STOPS.length) * 100}%`;
    } else if (activeMode === 'drill') {
      progressLabel.textContent = 'Ready for lab';
      const nailed = RECALL_CARDS.filter((c) => drillRatings[c.id] === 'nailed').length;
      els.progressCount.textContent = `${nailed} / ${RECALL_CARDS.length}`;
      els.progressFill.style.width = `${(nailed / RECALL_CARDS.length) * 100}%`;
    } else if (activeMode === 'exam') {
      progressLabel.textContent = 'Exam answered';
      const ans = Object.keys(examAnswers).length;
      els.progressCount.textContent = `${ans} / ${examDeck.length}`;
      els.progressFill.style.width = `${(ans / examDeck.length) * 100}%`;
    } else {
      progressLabel.textContent = 'Lab verified';
      const done = SCORECARD_ROWS.filter((r) => (scoreData[r.id]?.status || r.defaultStatus) === 'pass').length;
      els.progressCount.textContent = `${done} / ${SCORECARD_ROWS.length}`;
      els.progressFill.style.width = `${(done / SCORECARD_ROWS.length) * 100}%`;
    }
  }

  function setMode(mode) {
    activeMode = mode;
    modeTabs.forEach((b) => {
      const on = b.dataset.mode === mode;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    Object.entries(views).forEach(([k, el]) => {
      el.hidden = k !== mode;
    });
    els.nav.hidden = mode !== 'learn';
    presentNav.hidden = mode !== 'present';
    if (mode === 'present') renderPresent();
    if (mode === 'drill') renderDrill();
    if (mode === 'exam') renderExam();
    if (mode === 'scorecard') renderScorecard();
    updateSidebarProgress();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  modeTabs.forEach((b) => b.addEventListener('click', () => setMode(b.dataset.mode)));

  // ---- Presentation Mode ----
  const pEls = {
    tag: document.getElementById('present-tag'),
    title: document.getElementById('present-title'),
    step: document.getElementById('present-step'),
    cue: document.getElementById('present-visual-cue'),
    keywords: document.getElementById('present-keywords'),
    say: document.getElementById('present-say'),
    followup: document.getElementById('present-followup'),
    numbers: document.getElementById('present-numbers'),
    soloToggle: document.getElementById('btn-solo-toggle'),
    soloBadge: document.getElementById('solo-badge'),
    revealBtn: document.getElementById('btn-reveal-stop'),
    prev: document.getElementById('btn-present-prev'),
    next: document.getElementById('btn-present-next'),
  };

  function renderPresentNav() {
    presentNav.innerHTML = '';
    PRESENTATION_STOPS.forEach((s, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'nav-item' + (idx === presentIdx ? ' is-active' : '');
      btn.innerHTML = `<span class="nav-num">${s.step}</span><span class="nav-label">${s.title}</span>`;
      btn.addEventListener('click', () => {
        presentIdx = idx;
        soloRevealed = false;
        renderPresent();
      });
      presentNav.appendChild(btn);
    });
  }

  function renderPresent() {
    const stop = PRESENTATION_STOPS[presentIdx];
    renderPresentNav();
    pEls.tag.textContent = stop.tag;
    pEls.title.textContent = stop.title;
    pEls.step.textContent = `Stop ${presentIdx + 1} of ${PRESENTATION_STOPS.length}`;
    pEls.cue.innerHTML = `<strong>On the bench:</strong> ${stop.visualCue}`;
    pEls.keywords.innerHTML = stop.keywords.map((k) => `<span class="keyword-chip">${k}</span>`).join('');
    pEls.say.innerHTML = stop.sayOutLoud.map((line) => `<li>${line}</li>`).join('');
    pEls.followup.textContent = stop.ifTheyAsk;
    pEls.numbers.innerHTML = stop.numbers.map((n) => `<div class="number-pill">${n}</div>`).join('');

    const hideScript = soloMode && !soloRevealed;
    pEls.say.hidden = hideScript;
    pEls.soloBadge.hidden = !soloMode;
    pEls.revealBtn.hidden = !hideScript;
    pEls.soloToggle.setAttribute('aria-pressed', soloMode ? 'true' : 'false');
    pEls.soloToggle.textContent = soloMode ? 'Show script' : 'Hide script (Practice solo)';
    pEls.prev.disabled = presentIdx === 0;
    pEls.next.textContent = presentIdx === PRESENTATION_STOPS.length - 1 ? 'Back to Stop 1' : 'Next stop';
    updateSidebarProgress();
  }

  pEls.soloToggle.addEventListener('click', () => {
    soloMode = !soloMode;
    soloRevealed = false;
    renderPresent();
  });
  pEls.revealBtn.addEventListener('click', () => {
    soloRevealed = true;
    renderPresent();
  });
  pEls.prev.addEventListener('click', () => {
    if (presentIdx > 0) { presentIdx -= 1; soloRevealed = false; renderPresent(); }
  });
  pEls.next.addEventListener('click', () => {
    presentIdx = (presentIdx + 1) % PRESENTATION_STOPS.length;
    soloRevealed = false;
    renderPresent();
  });

  // ---- Active Recall Drill ----
  const dEls = {
    filters: document.getElementById('drill-filters'),
    counter: document.getElementById('drill-counter'),
    category: document.getElementById('drill-category'),
    status: document.getElementById('drill-status'),
    prompt: document.getElementById('drill-prompt'),
    hint: document.getElementById('drill-hint'),
    answerBox: document.getElementById('drill-answer-box'),
    answer: document.getElementById('drill-answer'),
    numbers: document.getElementById('drill-numbers'),
    flipBtn: document.getElementById('btn-drill-flip'),
    rateRow: document.getElementById('drill-rate-row'),
    resetBtn: document.getElementById('btn-drill-reset'),
  };

  const categories = ['All', 'Weakest First', ...Array.from(new Set(RECALL_CARDS.map((c) => c.category)))];

  function getFilteredCards() {
    if (drillCategory === 'All') return RECALL_CARDS;
    if (drillCategory === 'Weakest First') {
      const rank = { miss: 0, shaky: 1, undefined: 2, nailed: 3 };
      return [...RECALL_CARDS].sort((a, b) => (rank[drillRatings[a.id]] ?? 2) - (rank[drillRatings[b.id]] ?? 2));
    }
    return RECALL_CARDS.filter((c) => c.category === drillCategory);
  }

  function renderDrill() {
    dEls.filters.innerHTML = '';
    categories.forEach((cat) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'filter-pill' + (cat === drillCategory ? ' is-active' : '');
      btn.textContent = cat;
      btn.addEventListener('click', () => {
        drillCategory = cat;
        drillCardId = null;
        drillFlipped = false;
        renderDrill();
      });
      dEls.filters.appendChild(btn);
    });

    const deck = getFilteredCards();
    let idx = deck.findIndex((c) => c.id === drillCardId);
    if (idx < 0) {
      idx = 0;
      drillCardId = deck[0].id;
    }
    const card = deck[idx];
    const rating = drillRatings[card.id];
    dEls.counter.textContent = `Card ${idx + 1} of ${deck.length}`;
    dEls.category.textContent = card.category;
    dEls.status.className = 'drill-status-pill' + (rating ? ` is-${rating}` : '');
    dEls.status.textContent = rating === 'nailed' ? 'Nailed it' : rating === 'shaky' ? 'Shaky' : rating === 'miss' ? 'Missed' : 'Unseen';
    dEls.prompt.textContent = card.prompt;
    dEls.answer.textContent = card.answer;
    dEls.numbers.textContent = `Key numbers: ${card.keyNumbers}`;
    dEls.answerBox.hidden = !drillFlipped;
    dEls.hint.hidden = drillFlipped;
    dEls.flipBtn.hidden = drillFlipped;
    dEls.rateRow.hidden = !drillFlipped;
    updateSidebarProgress();
  }

  dEls.flipBtn.addEventListener('click', () => {
    drillFlipped = true;
    renderDrill();
  });

  dEls.rateRow.querySelectorAll('button[data-rate]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const deck = getFilteredCards();
      const idx = Math.max(0, deck.findIndex((c) => c.id === drillCardId));
      drillRatings[deck[idx].id] = btn.dataset.rate;
      localStorage.setItem(DRILL_KEY, JSON.stringify(drillRatings));
      const nextDeck = getFilteredCards();
      const nextIdx = drillCategory === 'Weakest First' ? 0 : (idx + 1) % nextDeck.length;
      drillCardId = nextDeck[nextIdx].id;
      drillFlipped = false;
      renderDrill();
    });
  });

  dEls.resetBtn.addEventListener('click', () => {
    drillRatings = {};
    localStorage.removeItem(DRILL_KEY);
    drillFlipped = false;
    renderDrill();
  });

  // ---- Lab Readiness Exam ----
  const EXAM_BEST_KEY = 'orca_classroom_exam_best_v1';
  let examBest = JSON.parse(localStorage.getItem(EXAM_BEST_KEY) || 'null');
  let examDeck = [];
  let examIdx = 0;
  let examAnswers = {};
  let examSubmitted = false;
  let examStartMs = Date.now();

  const eEls = {
    bestPill: document.getElementById('exam-best-pill'),
    timerPill: document.getElementById('exam-timer-pill'),
    restartBtn: document.getElementById('btn-exam-restart'),
    taking: document.getElementById('exam-taking'),
    results: document.getElementById('exam-results'),
    dots: document.getElementById('exam-dots'),
    domain: document.getElementById('exam-domain'),
    counter: document.getElementById('exam-q-counter'),
    prompt: document.getElementById('exam-prompt'),
    options: document.getElementById('exam-options'),
    prev: document.getElementById('btn-exam-prev'),
    next: document.getElementById('btn-exam-next'),
    submit: document.getElementById('btn-exam-submit'),
    scoreBig: document.getElementById('exam-score-big'),
    verdict: document.getElementById('exam-verdict'),
    sub: document.getElementById('exam-sub'),
    retake: document.getElementById('btn-exam-retake'),
    domainBars: document.getElementById('exam-domain-bars'),
    reviewHeading: document.getElementById('exam-review-heading'),
    reviewList: document.getElementById('exam-review-list'),
  };

  function shuffleArr(arr) {
    const a = [...arr];
    for (let i = a.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  function startNewExam() {
    examDeck = shuffleArr(EXAM_QUESTIONS).map((q) => {
      const idxs = shuffleArr(q.options.map((_, i) => i));
      return {
        ...q,
        shuffledOptions: idxs.map((i) => q.options[i]),
        shuffledCorrect: idxs.indexOf(q.correct),
      };
    });
    examIdx = 0;
    examAnswers = {};
    examSubmitted = false;
    examStartMs = Date.now();
  }

  startNewExam();

  setInterval(() => {
    if (activeMode !== 'exam' || examSubmitted) return;
    const sec = Math.floor((Date.now() - examStartMs) / 1000);
    const m = String(Math.floor(sec / 60)).padStart(2, '0');
    const s = String(sec % 60).padStart(2, '0');
    eEls.timerPill.textContent = `${m}:${s}`;
  }, 500);

  function renderExam() {
    eEls.bestPill.textContent = examBest ? `Best: ${examBest.score}/${examBest.total} (${examBest.pct}%)` : 'Best: —';
    eEls.taking.hidden = examSubmitted;
    eEls.results.hidden = !examSubmitted;
    if (examSubmitted) {
      renderExamResults();
      updateSidebarProgress();
      return;
    }

    eEls.dots.innerHTML = '';
    examDeck.forEach((q, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'exam-dot'
        + (examAnswers[q.id] !== undefined ? ' is-answered' : '')
        + (i === examIdx ? ' is-current' : '');
      btn.textContent = String(i + 1);
      btn.addEventListener('click', () => { examIdx = i; renderExam(); });
      eEls.dots.appendChild(btn);
    });

    const q = examDeck[examIdx];
    eEls.domain.textContent = q.domain;
    eEls.counter.textContent = `Question ${examIdx + 1} of ${examDeck.length}`;
    eEls.prompt.textContent = q.question;
    eEls.options.innerHTML = '';
    q.shuffledOptions.forEach((opt, oi) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'quiz-opt exam-opt' + (examAnswers[q.id] === oi ? ' is-picked' : '');
      btn.textContent = `${String.fromCharCode(65 + oi)}.  ${opt}`;
      btn.addEventListener('click', () => {
        examAnswers[q.id] = oi;
        renderExam();
      });
      eEls.options.appendChild(btn);
    });

    eEls.prev.disabled = examIdx === 0;
    eEls.next.disabled = examIdx === examDeck.length - 1;
    const answered = Object.keys(examAnswers).length;
    eEls.submit.textContent = answered === examDeck.length
      ? 'Grade exam (20/20)'
      : `Grade exam (${answered}/${examDeck.length} answered)`;
    updateSidebarProgress();
  }

  function renderExamResults() {
    let score = 0;
    const byDomain = {};
    const missed = [];
    examDeck.forEach((q) => {
      if (!byDomain[q.domain]) byDomain[q.domain] = { right: 0, total: 0 };
      byDomain[q.domain].total += 1;
      const picked = examAnswers[q.id];
      if (picked === q.shuffledCorrect) {
        score += 1;
        byDomain[q.domain].right += 1;
      } else {
        missed.push({ q, picked });
      }
    });

    const pct = Math.round((score / examDeck.length) * 100);
    if (!examBest || pct >= examBest.pct) {
      examBest = { score, total: examDeck.length, pct };
      localStorage.setItem(EXAM_BEST_KEY, JSON.stringify(examBest));
      eEls.bestPill.textContent = `Best: ${score}/${examDeck.length} (${pct}%)`;
    }

    eEls.scoreBig.textContent = `${score} / ${examDeck.length} (${pct}%)`;
    if (pct >= 85) {
      eEls.verdict.textContent = 'Lab-Ready — You can stand in the lab and explain it solo';
      eEls.sub.textContent = 'Strong grasp of ORCA mechanics, physics, safety, and lab workflow.';
    } else if (pct >= 70) {
      eEls.verdict.textContent = 'Almost there — review your weak topics below';
      eEls.sub.textContent = 'Run 1 quick pass in Recall Drill (Weakest First) and retake.';
    } else {
      eEls.verdict.textContent = 'Needs another pass before presenting solo';
      eEls.sub.textContent = 'Review the missed questions below, practice Present (Solo mode), and retake.';
    }

    eEls.domainBars.innerHTML = '';
    Object.entries(byDomain).forEach(([dom, stat]) => {
      const dpct = Math.round((stat.right / stat.total) * 100);
      const cls = dpct >= 75 ? 'is-pass' : dpct >= 50 ? 'is-warn' : 'is-low';
      const row = document.createElement('div');
      row.className = 'domain-row';
      row.innerHTML = `
        <span>${dom}</span>
        <div class="domain-track"><div class="domain-fill ${cls}" style="width:${dpct}%"></div></div>
        <span class="domain-pct">${stat.right}/${stat.total}</span>
      `;
      eEls.domainBars.appendChild(row);
    });

    if (missed.length === 0) {
      eEls.reviewHeading.textContent = 'Perfect score — zero missed questions!';
      eEls.reviewList.innerHTML = '<p class="exam-sub">You nailed every single question across all 5 domains.</p>';
    } else {
      eEls.reviewHeading.textContent = `Missed questions (${missed.length})`;
      eEls.reviewList.innerHTML = missed.map(({ q, picked }) => `
        <div class="exam-review-item is-miss">
          <p class="exam-review-q">${q.question}</p>
          <p class="exam-review-meta is-wrong">Your answer: ${picked === undefined ? '(Skipped)' : q.shuffledOptions[picked]}</p>
          <p class="exam-review-meta is-right">Correct: ${q.shuffledOptions[q.shuffledCorrect]}</p>
          <p class="exam-review-exp">${q.explanation}</p>
        </div>
      `).join('');
    }
  }

  eEls.prev.addEventListener('click', () => { if (examIdx > 0) { examIdx -= 1; renderExam(); } });
  eEls.next.addEventListener('click', () => { if (examIdx < examDeck.length - 1) { examIdx += 1; renderExam(); } });
  eEls.submit.addEventListener('click', () => { examSubmitted = true; renderExam(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
  eEls.retake.addEventListener('click', () => { startNewExam(); renderExam(); window.scrollTo({ top: 0, behavior: 'smooth' }); });
  eEls.restartBtn.addEventListener('click', () => { startNewExam(); renderExam(); });

  // ---- Sim vs Real Scorecard ----
  const scBody = document.getElementById('scorecard-body');
  const copyBtn = document.getElementById('btn-copy-md');
  const copyToast = document.getElementById('copy-toast');

  function renderScorecard() {
    scBody.innerHTML = '';
    SCORECARD_ROWS.forEach((row) => {
      const saved = scoreData[row.id] || {};
      const realVal = saved.real ?? row.defaultReal;
      const statusVal = saved.status ?? row.defaultStatus;
      const notesVal = saved.notes ?? row.defaultNotes;
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${row.station}</td>
        <td class="sc-preset">${row.preset}</td>
        <td>${row.simMetric}</td>
        <td><input type="text" class="sc-input" data-field="real" placeholder="e.g. Passed on 1st try" value="${String(realVal).replace(/"/g, '&quot;')}" /></td>
        <td>
          <select class="sc-select" data-field="status">
            <option value="pending" ${statusVal === 'pending' ? 'selected' : ''}>Pending</option>
            <option value="pass" ${statusVal === 'pass' ? 'selected' : ''}>Lab Pass</option>
            <option value="tune" ${statusVal === 'tune' ? 'selected' : ''}>Needs Tuning</option>
          </select>
        </td>
        <td><input type="text" class="sc-input" data-field="notes" value="${String(notesVal).replace(/"/g, '&quot;')}" /></td>
      `;
      tr.querySelectorAll('[data-field]').forEach((inp) => {
        inp.addEventListener('input', () => {
          scoreData[row.id] = {
            real: tr.querySelector('[data-field="real"]').value,
            status: tr.querySelector('[data-field="status"]').value,
            notes: tr.querySelector('[data-field="notes"]').value,
          };
          localStorage.setItem(SCORE_KEY, JSON.stringify(scoreData));
          updateSidebarProgress();
        });
      });
      scBody.appendChild(tr);
    });
    updateSidebarProgress();
  }

  copyBtn.addEventListener('click', async () => {
    const lines = [
      '| Station / Test | Preset | Verified Simulation Result | Real Lab Result | Status | Notes |',
      '|---|---|---|---|---|---|',
      ...SCORECARD_ROWS.map((row) => {
        const s = scoreData[row.id] || {};
        const real = s.real || '*(pending lab run)*';
        const st = (s.status || row.defaultStatus).toUpperCase();
        const notes = s.notes ?? row.defaultNotes;
        return `| ${row.station} | ${row.preset} | ${row.simMetric} | ${real} | ${st} | ${notes} |`;
      }),
    ];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      copyToast.hidden = false;
      setTimeout(() => { copyToast.hidden = true; }, 2000);
    } catch {
      window.prompt('Copy Markdown table:', lines.join('\n'));
    }
  });
}

boot();
