import {
  HandLandmarker,
  FilesetResolver,
  DrawingUtils
} from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs';

const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

const NOTES = [
  { name: 'Do',  sym: '♪' },
  { name: 'Re',  sym: '♫' },
  { name: 'Mi',  sym: '♩' },
  { name: 'Fa',  sym: '♬' },
  { name: 'Sol', sym: '♪' },
  { name: 'La',  sym: '♫' },
  { name: 'Si',  sym: '♩' },
  { name: 'Do’', sym: '♬' }
];
const FREQS = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25];
const VOLUME = 0.5;
const NOTE_DURATION = 1.2;

const SWAP_HANDEDNESS = false;
const STABLE_FRAMES = 3;
const FINGER_RATIO = 1.1;
const THUMB_RATIO = 1.05;

const SYMBOLS = ['♪', '♫', '♩', '♬'];
const PARTICLES_PER_NOTE = 4;
const MAX_PARTICLES = 40;

const $ = (id) => document.getElementById(id);
const video = $('video');
const overlay = $('overlay');
const intro = $('intro');
const topbar = $('topbar');
const notes = $('notes');
const noteList = $('noteList');
const nowEl = $('nowPlaying');
const startBtn = $('startBtn');
const stopBtn = $('stopBtn');
const statusEl = $('status');
const pill = $('pill');
const helpBtn = $('helpBtn');
const introHelp = $('introHelp');
const guide = $('guide');
const guideClose = $('guideClose');
const muteBtn = $('muteBtn');

const ctx = overlay.getContext('2d');
const drawing = new DrawingUtils(ctx);
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

let stream = null;
let handLandmarker = null;
let rafId = null;
let lastVideoTime = -1;
let lastPillText = '';
let muted = false;

/* Panel nada */
NOTES.forEach((n) => {
  const li = document.createElement('li');
  const sym = document.createElement('span');
  sym.className = 'sym';
  sym.setAttribute('aria-hidden', 'true');
  sym.textContent = n.sym;
  const name = document.createElement('span');
  name.className = 'name';
  name.textContent = n.name;
  li.append(sym, name);
  noteList.appendChild(li);
});
const noteItems = Array.from(noteList.children);

/* UI */
function setStatus(text, type = '') {
  statusEl.textContent = text;
  statusEl.className = type;
}

function setPill(text, type = '') {
  if (text === lastPillText) return;
  lastPillText = text;
  pill.textContent = text;
  pill.className = 'pill' + (type ? ' ' + type : '');
}

function showCameraUI(on) {
  video.classList.toggle('on', on);
  overlay.classList.toggle('on', on);
  intro.hidden = on;
  topbar.hidden = !on;
  notes.hidden = !on;
}

/* Model */
async function loadModel() {
  if (handLandmarker) return handLandmarker;
  const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
  const create = (delegate) =>
    HandLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate },
      runningMode: 'VIDEO',
      numHands: 2,
      minHandDetectionConfidence: 0.6,
      minHandPresenceConfidence: 0.6,
      minTrackingConfidence: 0.6
    });
  try {
    handLandmarker = await create('GPU');
  } catch {
    handLandmarker = await create('CPU');
  }
  return handLandmarker;
}

/* Deteksi jari */
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

function fingerStates(lm) {
  const wrist = lm[0];
  const up = (tip, pip) => dist(lm[tip], wrist) > dist(lm[pip], wrist) * FINGER_RATIO;
  const f = {
    thumb: dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * THUMB_RATIO,
    index: up(8, 6),
    middle: up(12, 10),
    ring: up(16, 14),
    pinky: up(20, 18)
  };
  f.count = [f.thumb, f.index, f.middle, f.ring, f.pinky].filter(Boolean).length;
  f.pos = { x: lm[9].x, y: lm[9].y };
  return f;
}

function readHands(result) {
  const out = { right: null, left: null };
  const lms = result.landmarks || [];
  const hd = result.handedness || result.handednesses || [];

  lms.forEach((lm, i) => {
    let label = hd[i] && hd[i][0] && hd[i][0].categoryName;
    if (!label) return;
    if (SWAP_HANDEDNESS) label = label === 'Left' ? 'Right' : 'Left';
    const side = label === 'Right' ? 'right' : 'left';
    if (out[side] === null) out[side] = fingerStates(lm);
  });
  return out;
}

function gestureFrom({ right, left }) {
  if (right && right.count >= 1) {
    return { note: right.count - 1, pos: right.pos };
  }
  if (left) {
    if (left.count === 1 && left.thumb) return { note: 5, pos: left.pos };
    if (left.count === 2 && left.thumb && left.index) return { note: 6, pos: left.pos };
    if (left.count === 3 && left.thumb && left.index && left.middle) return { note: 7, pos: left.pos };
  }
  return null;
}

/* Stabilisasi: nada baru hanya terpicu setelah gesture stabil beberapa frame */
let candidateKey = 'none';
let candidateCount = 0;
let currentKey = 'none';

function updateGesture(g) {
  const key = g ? String(g.note) : 'none';
  if (key === candidateKey) {
    candidateCount++;
  } else {
    candidateKey = key;
    candidateCount = 1;
  }
  if (candidateCount === STABLE_FRAMES && key !== currentKey) {
    currentKey = key;
    if (g) onNote(g);
    else clearActive();
  }
}

function resetGesture() {
  candidateKey = 'none';
  candidateCount = 0;
  currentKey = 'none';
  clearActive();
}

/* Suara */
let audioCtx = null;
let master = null;

// Harus dipanggil dari klik pengguna
function ensureAudio() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    audioCtx = new AC();
    master = audioCtx.createGain();
    master.gain.value = muted ? 0 : VOLUME;
    const comp = audioCtx.createDynamicsCompressor();
    master.connect(comp);
    comp.connect(audioCtx.destination);
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

function playNote(index) {
  if (!audioCtx || audioCtx.state !== 'running') return;

  const now = audioCtx.currentTime;
  const freq = FREQS[index];

  const env = audioCtx.createGain();
  env.gain.setValueAtTime(0.0001, now);
  env.gain.exponentialRampToValueAtTime(1, now + 0.015);
  env.gain.exponentialRampToValueAtTime(0.0001, now + NOTE_DURATION);
  env.connect(master);

  const body = audioCtx.createOscillator();
  body.type = 'triangle';
  body.frequency.value = freq;

  const shimmer = audioCtx.createOscillator();
  shimmer.type = 'sine';
  shimmer.frequency.value = freq * 2;

  const shimmerGain = audioCtx.createGain();
  shimmerGain.gain.value = 0.25;

  body.connect(env);
  shimmer.connect(shimmerGain);
  shimmerGain.connect(env);

  [body, shimmer].forEach((o) => {
    o.start(now);
    o.stop(now + NOTE_DURATION + 0.05);
  });

  shimmer.onended = () => {
    env.disconnect();
    shimmerGain.disconnect();
  };
}

/* Simbol melayang */
const fx = document.createElement('div');
fx.className = 'fx';
fx.setAttribute('aria-hidden', 'true');
document.body.appendChild(fx);

// Koordinat MediaPipe (0..1) ke posisi layar, memperhitungkan object-fit: cover dan mode cermin
function toScreen(p) {
  const W = window.innerWidth;
  const H = window.innerHeight;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return { x: W / 2, y: H / 2 };

  const s = Math.max(W / vw, H / vh);
  const ox = (W - vw * s) / 2;
  const oy = (H - vh * s) / 2;
  return { x: W - (p.x * vw * s + ox), y: p.y * vh * s + oy };
}

function spawnSymbols(note, pos) {
  if (reduceMotion || !pos) return;
  const { x, y } = toScreen(pos);

  for (let i = 0; i < PARTICLES_PER_NOTE; i++) {
    const el = document.createElement('span');
    el.className = 'fx-note ' + ((i + note) % 2 === 0 ? 'lav' : 'peach');
    el.textContent = i === 0 ? NOTES[note].sym : SYMBOLS[Math.floor(Math.random() * SYMBOLS.length)];

    el.style.left = (x + (Math.random() - 0.5) * 60) + 'px';
    el.style.top = (y + (Math.random() - 0.5) * 40) + 'px';
    el.style.setProperty('--size', (28 + Math.random() * 28) + 'px');
    el.style.setProperty('--dur', (1.3 + Math.random() * 0.9) + 's');
    el.style.setProperty('--dx', ((Math.random() - 0.5) * 160) + 'px');
    el.style.setProperty('--dy', (-(120 + Math.random() * 160)) + 'px');
    el.style.setProperty('--rot', ((Math.random() - 0.5) * 50) + 'deg');

    el.addEventListener('animationend', () => el.remove(), { once: true });
    fx.appendChild(el);
  }

  while (fx.childElementCount > MAX_PARTICLES) {
    fx.firstElementChild.remove();
  }
}

/* Event nada */
let flashTimer = null;

function onNote({ note, pos }) {
  playNote(note);
  spawnSymbols(note, pos);

  noteItems.forEach((li, i) => li.classList.toggle('active', i === note));
  nowEl.textContent = `${NOTES[note].sym} ${NOTES[note].name}`;
  nowEl.classList.add('show');

  clearTimeout(flashTimer);
  flashTimer = setTimeout(clearActive, 600);
}

function clearActive() {
  clearTimeout(flashTimer);
  noteItems.forEach((li) => li.classList.remove('active'));
  nowEl.classList.remove('show');
}

/* Loop deteksi */
function loop() {
  if (!stream || !handLandmarker) return;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;
    }

    const result = handLandmarker.detectForVideo(video, performance.now());
    drawHands(result);
    handleResult(result);
  }
  rafId = requestAnimationFrame(loop);
}

function drawHands(result) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  for (const landmarks of result.landmarks || []) {
    ctx.shadowColor = '#8E78E6';
    ctx.shadowBlur = 12;
    drawing.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
      color: '#C9B8FF',
      lineWidth: 5
    });

    ctx.shadowColor = '#FF9F76';
    drawing.drawLandmarks(landmarks, {
      color: '#FFFFFF',
      fillColor: '#FFC2A1',
      lineWidth: 2,
      radius: 5
    });
  }
  ctx.shadowBlur = 0;
}

function handleResult(result) {
  const hands = readHands(result);
  const fmt = (h) => (h === null ? '–' : h.count);

  if (hands.right === null && hands.left === null) {
    setPill('Angkat tangan ke kamera 👋', 'warn');
  } else {
    setPill(`Kanan: ${fmt(hands.right)} jari · Kiri: ${fmt(hands.left)} jari`);
  }
  updateGesture(gestureFrom(hands));
}

/* Kamera */
async function startCamera() {
  ensureAudio();

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('Browser tidak mendukung kamera, atau halaman tidak lewat HTTPS/localhost. Coba Chrome terbaru.', 'error');
    return;
  }

  startBtn.disabled = true;
  setStatus('Meminta izin kamera...');

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false
    });

    stream.getVideoTracks()[0].addEventListener('ended', () => stopCamera('Kamera terputus.'));

    video.srcObject = stream;
    await video.play();

    showCameraUI(true);
    setStatus('');
    setPill('Memuat model tangan…');

    await loadModel();
    if (!stream) return;

    lastVideoTime = -1;
    resetGesture();
    rafId = requestAnimationFrame(loop);
  } catch (err) {
    console.error(err);
    if (stream) {
      setPill('Gagal memuat model. Cek internet lalu muat ulang halaman.', 'error');
    } else {
      startBtn.disabled = false;
      setStatus(describeError(err), 'error');
    }
  }
}

function stopCamera(message = 'Kamera dimatikan.') {
  if (rafId) cancelAnimationFrame(rafId);
  rafId = null;

  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }

  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
    master = null;
  }

  fx.replaceChildren();
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  lastPillText = '';
  resetGesture();
  showCameraUI(false);
  startBtn.disabled = false;
  setStatus(message);
}

function describeError(err) {
  switch (err.name) {
    case 'NotAllowedError':
      return 'Izin kamera ditolak. Klik ikon gembok di address bar, izinkan kamera, lalu coba lagi.';
    case 'NotFoundError':
      return 'Kamera tidak ditemukan. Pastikan webcam terpasang.';
    case 'NotReadableError':
      return 'Kamera sedang dipakai aplikasi lain (Zoom, Meet, dll). Tutup dulu, lalu coba lagi.';
    case 'OverconstrainedError':
      return 'Pengaturan kamera tidak cocok dengan perangkatmu.';
    default:
      return 'Gagal membuka kamera: ' + err.name;
  }
}

/* Panduan dan tombol suara */
let lastFocus = null;

function toggleGuide(open) {
  guide.hidden = !open;
  helpBtn.setAttribute('aria-expanded', String(open));
  if (open) {
    lastFocus = document.activeElement;
    guideClose.focus();
  } else if (lastFocus) {
    lastFocus.focus();
    lastFocus = null;
  }
}

helpBtn.addEventListener('click', () => toggleGuide(guide.hidden));
introHelp.addEventListener('click', () => toggleGuide(true));
guideClose.addEventListener('click', () => toggleGuide(false));
guide.addEventListener('click', (e) => {
  if (e.target === guide) toggleGuide(false);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !guide.hidden) toggleGuide(false);
});

muteBtn.addEventListener('click', () => {
  muted = !muted;
  if (master) master.gain.value = muted ? 0 : VOLUME;
  muteBtn.textContent = muted ? '🔇' : '🔊';
  muteBtn.setAttribute('aria-pressed', String(muted));
  muteBtn.setAttribute('aria-label', muted ? 'Aktifkan suara' : 'Bisukan suara');
});

startBtn.addEventListener('click', startCamera);
stopBtn.addEventListener('click', () => stopCamera());

window.addEventListener('pagehide', () => {
  if (stream) stream.getTracks().forEach((track) => track.stop());
});