// Interactive figures of the "depth-action consistency" post. Each is a small self-contained function;
// animations run only while visible and respect reduced motion.
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const RED = '#b81d2c', WINE = '#701329', CORAL = '#e2674f', SLATE = '#4d5873', GREEN = '#3a8f5c', INK = '#35171a', MUTED = '#6d4a4c';

function whenVisible(element, start) {
  let started = false;
  new IntersectionObserver((entries) => {
    if (!started && entries.some((e) => e.isIntersecting)) { started = true; start(); }
  }, { threshold: 0.2 }).observe(element);
}

function crisp(canvas) {
  const ratio = devicePixelRatio || 1;
  const { width, height } = canvas;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  return { ctx, width, height };
}

const huber = (x, delta) => (x <= delta ? 0.5 * x * x : delta * (x - 0.5 * delta));
// the loss of the post: a dead zone, then Huber, in centimetres
const penalty = (gapCm, tolerance = 0.0, delta = 1.0) => huber(Math.max(0, Math.abs(gapCm) - tolerance), delta);

// 1. The agreement loop: two claims about one movement, a wall, and an optional moving box.
function loopDemo(root) {
  const { ctx, width, height } = crisp(root.querySelector('canvas'));
  const a = root.querySelector('input.a'), d = root.querySelector('input.d'), say = root.querySelector('.say');
  const boxButton = root.querySelector('.box-toggle'), maskButton = root.querySelector('.mask-toggle');
  const TRUE_CM = 5, WALL_CM = 50, PIXELS = 40, BOX_FROM = 24, BOX_TO = 32, BOX_MOVE = 4;
  let box = false, mask = false;
  const toggle = (button, set) => button.addEventListener('click', () => {
    const on = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', String(on)); set(on); draw();
  });
  toggle(boxButton, (v) => { box = v; });
  toggle(maskButton, (v) => { mask = v; });
  function loss() {
    // each pixel's residual: the claims differ by this much; the box adds its own 4 cm
    const gap = Number(a.value) - Number(d.value);
    let total = 0, kept = 0;
    for (let i = 0; i < PIXELS; i++) {
      const inBox = box && i >= BOX_FROM && i < BOX_TO;
      const residual = gap + (inBox ? BOX_MOVE : 0);
      if (mask && inBox) continue;  // far from the others' common value: dropped
      total += penalty(residual); kept++;
    }
    return { value: total / Math.max(kept, 1), gap, kept };
  }
  function draw() {
    root.querySelector('.a-val').textContent = Number(a.value).toFixed(1);
    root.querySelector('.d-val').textContent = Number(d.value).toFixed(1);
    ctx.clearRect(0, 0, width, height);
    const left = 40, right = width - 40, wallX = right - 20, scale = (wallX - left - 40) / WALL_CM;
    // wall
    ctx.fillStyle = '#e8d5d0'; ctx.fillRect(wallX, 40, 14, 170);
    ctx.fillStyle = MUTED; ctx.font = '600 13px Geist, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('wall', wallX + 7, 232);
    // camera before, true after, claimed by the action head
    const camAt = (cm) => left + cm * scale;
    const drawCam = (cm, colour, label, y, dashed) => {
      ctx.setLineDash(dashed ? [5, 4] : []); ctx.strokeStyle = colour; ctx.fillStyle = colour; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(camAt(cm), y - 16); ctx.lineTo(camAt(cm) + 34, y); ctx.lineTo(camAt(cm), y + 16); ctx.closePath();
      dashed ? ctx.stroke() : ctx.fill();
      ctx.setLineDash([]); ctx.font = '600 12px Geist, sans-serif'; ctx.textAlign = 'left'; ctx.fillText(label, camAt(cm) - 4, y + 34);
    };
    drawCam(0, SLATE, 'now', 70, false);
    drawCam(TRUE_CM, GREEN, 'true: +5 cm', 130, true);
    drawCam(Number(a.value), RED, 'action head says', 170, true);
    // distance claimed by the depth head
    const depthCm = WALL_CM - Number(d.value);
    ctx.strokeStyle = CORAL; ctx.lineWidth = 2; ctx.beginPath();
    ctx.moveTo(camAt(0) + 34, 100); ctx.lineTo(wallX, 100); ctx.stroke();
    ctx.fillStyle = CORAL; ctx.textAlign = 'center';
    ctx.fillText(`depth head: wall is ${depthCm.toFixed(1)} cm away`, (camAt(0) + wallX) / 2, 92);
    // pixel strip: residual per pixel
    const l = loss(), top = 252, cell = (right - left) / PIXELS;
    for (let i = 0; i < PIXELS; i++) {
      const inBox = box && i >= BOX_FROM && i < BOX_TO;
      const residual = l.gap + (inBox ? BOX_MOVE : 0);
      const dropped = mask && inBox;
      const t = Math.min(1, Math.abs(residual) / 6);
      ctx.fillStyle = dropped ? '#f0eae8' : `rgb(${Math.round(240 - 55 * t)},${Math.round(234 - 190 * t)},${Math.round(232 - 175 * t)})`;
      ctx.fillRect(left + i * cell, top, cell - 1, 26);
      if (inBox) { ctx.strokeStyle = SLATE; ctx.lineWidth = 1.5; ctx.strokeRect(left + i * cell + 0.5, top + 0.5, cell - 2, 25); }
    }
    ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.font = '500 12px Geist, sans-serif';
    ctx.fillText('disagreement at each pixel (pale = none or ignored)', left, top + 44);
    const exact = Math.abs(l.gap) < 0.05 && !box;
    say.innerHTML = `Loss: <b>${l.value.toFixed(3)}</b> cm² (Huber). ` + (exact
      ? 'Both heads tell the true story: zero.'
      : box && !mask && Math.abs(l.gap) < 0.05 ? 'The heads <b>agree and are right</b>, yet the loss is not zero: the box moved by itself. That would push the action head away from the correct answer.'
        : box && mask ? `With the mask the box's pixels are ignored (${l.kept} of ${PIXELS} kept).` : `The heads disagree by ${Math.abs(l.gap).toFixed(1)} cm.`);
  }
  a.addEventListener('input', draw); d.addEventListener('input', draw);
  whenVisible(root, draw);
}

// 2. The blind spot: sliding sideways in front of three surfaces.
function blindDemo(root) {
  const { ctx, width, height } = crisp(root.querySelector('canvas'));
  const slider = root.querySelector('input.s'), say = root.querySelector('.say'), buttons = root.querySelectorAll('button');
  const surfaces = {
    flat: () => 1.0,
    tilted: (x) => 0.9 + 0.35 * x,
    steps: (x) => (x < -0.2 ? 1.2 : x < 0.15 ? 0.85 : 1.1),
  };
  let name = 'flat';
  buttons.forEach((b) => b.addEventListener('click', () => {
    name = b.dataset.surface; buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b))); draw();
  }));
  // depth along each ray u from a camera at lateral position c: z = f(c + u z), by fixed point
  const depthAt = (f, c, u) => { let z = 1; for (let k = 0; k < 30; k++) z = f(c + u * z); return z; };
  function draw() {
    const shift = Number(slider.value) / 100;  // metres
    root.querySelector('.s-val').textContent = Number(slider.value).toFixed(1);
    ctx.clearRect(0, 0, width, height);
    const f = surfaces[name], rays = 60, span = 0.45;
    const xs = Array.from({ length: rays }, (_, i) => -span + (2 * span * i) / (rays - 1));
    const before = xs.map((u) => depthAt(f, 0, u)), after = xs.map((u) => depthAt(f, shift, u));
    const left = 40, plotW = width - 80, top = 30, plotH = 180;
    const lo = 0.6, hi = 1.5, y = (z) => top + ((z - lo) / (hi - lo)) * plotH;
    ctx.strokeStyle = 'rgba(150,40,45,.18)'; ctx.lineWidth = 1; ctx.strokeRect(left, top, plotW, plotH);
    ctx.fillStyle = MUTED; ctx.font = '500 12px Geist, sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('near', 6, top + 8); ctx.fillText('far', 10, top + plotH);
    const line = (values, colour, dashed) => {
      ctx.beginPath(); ctx.setLineDash(dashed ? [6, 5] : []); ctx.strokeStyle = colour; ctx.lineWidth = 3;
      values.forEach((z, i) => { const x = left + (i / (rays - 1)) * plotW; i ? ctx.lineTo(x, y(z)) : ctx.moveTo(x, y(z)); });
      ctx.stroke(); ctx.setLineDash([]);
    };
    line(before, SLATE, true); line(after, name === 'flat' ? SLATE : RED, false);
    ctx.fillStyle = INK; ctx.textAlign = 'center'; ctx.fillText('distance to the surface, along each ray of the picture (left to right)', left + plotW / 2, top + plotH + 28);
    ctx.fillStyle = SLATE; ctx.fillText('dashed: before the slide', left + 110, top + plotH + 50);
    ctx.fillStyle = name === 'flat' ? SLATE : RED; ctx.fillText('solid: after', left + plotW - 80, top + plotH + 50);
    const change = after.reduce((s, z, i) => s + Math.abs(z - before[i]), 0) / rays * 100;
    say.innerHTML = Math.abs(shift) < 1e-9 ? 'The camera has not moved.'
      : change < 0.05 ? `The depth map changed by <b>${change.toFixed(2)} cm</b> on average: <b>nothing</b>. A correct "slid ${Math.abs(shift * 100).toFixed(1)} cm" and a wrong "did not move" cost the same: zero. The loss is blind here.`
        : `The depth map changed by <b>${change.toFixed(1)} cm</b> on average, so a wrong claim of "did not move" is <b>seen</b> by the loss.`;
  }
  slider.addEventListener('input', draw);
  whenVisible(root, draw);
}

// 3. Which rule a camera gets: a swinging arm with a wrist camera and a fixed camera.
function mountDemo(root) {
  const { ctx, width, height } = crisp(root.querySelector('canvas'));
  const say = root.querySelector('.say'), buttons = root.querySelectorAll('button');
  let mode = 'wrist', t = 0;
  buttons.forEach((b) => b.addEventListener('click', () => {
    mode = b.dataset.camera; buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    say.innerHTML = mode === 'wrist'
      ? '<b>Moving camera.</b> It rides on the arm, so the <em>whole picture</em> shifts as the arm moves. Rule: move the predicted future depth into today\'s camera with the pose the actions imply, and compare with today\'s depth.'
      : '<b>Fixed camera.</b> The picture only changes <em>where the arm is</em>. Rule: place points on the arm with the predicted joint angles (forward kinematics), project them into the camera, and compare their distance with the predicted depth at those pixels.';
  }));
  buttons[0].click();
  function frame() {
    ctx.clearRect(0, 0, width, height);
    const base = [140, 270], a1 = 0.9 + 0.35 * Math.sin(t), a2 = -0.5 + 0.5 * Math.sin(t * 1.3 + 1);
    const l1 = 120, l2 = 100;
    const elbow = [base[0] + l1 * Math.cos(-a1), base[1] + l1 * Math.sin(-a1)];
    const wrist = [elbow[0] + l2 * Math.cos(-a1 - a2), elbow[1] + l2 * Math.sin(-a1 - a2)];
    ctx.fillStyle = '#e8d5d0'; ctx.fillRect(40, 280, width - 80, 14);          // table
    ctx.strokeStyle = INK; ctx.lineWidth = 12; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(...base); ctx.lineTo(...elbow); ctx.lineTo(...wrist); ctx.stroke();
    ctx.fillStyle = INK; for (const p of [base, elbow, wrist]) { ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, 7); ctx.fill(); }
    // arm surface points
    const points = [];
    for (let i = 0; i <= 5; i++) points.push([base[0] + (elbow[0] - base[0]) * i / 5, base[1] + (elbow[1] - base[1]) * i / 5]);
    for (let i = 1; i <= 5; i++) points.push([elbow[0] + (wrist[0] - elbow[0]) * i / 5, elbow[1] + (wrist[1] - elbow[1]) * i / 5]);
    // the wall the cameras look at, and the cone of each camera
    ctx.fillStyle = '#f3e4e0'; ctx.fillRect(width - 150, 30, 14, 250);
    const cone = (x, y, angle, colour) => {
      ctx.fillStyle = colour; ctx.beginPath(); ctx.moveTo(x, y);
      ctx.lineTo(x + 230 * Math.cos(angle - 0.35), y + 230 * Math.sin(angle - 0.35));
      ctx.lineTo(x + 230 * Math.cos(angle + 0.35), y + 230 * Math.sin(angle + 0.35)); ctx.closePath(); ctx.fill();
    };
    if (mode === 'wrist') {
      const angle = -a1 - a2 + 0.2;
      cone(wrist[0], wrist[1], angle, 'rgba(226,103,79,.22)');
      ctx.fillStyle = CORAL; ctx.beginPath(); ctx.arc(wrist[0], wrist[1], 11, 0, 7); ctx.fill();
      ctx.fillStyle = WINE; ctx.font = '650 13px Geist, sans-serif'; ctx.textAlign = 'left'; ctx.fillText('wrist camera: moves with the arm', wrist[0] + 14, wrist[1] - 14);
    } else {
      const cam = [width - 70, 60];
      cone(cam[0], cam[1], Math.PI * 0.85, 'rgba(77,88,115,.18)');
      ctx.fillStyle = SLATE; ctx.fillRect(cam[0] - 12, cam[1] - 12, 24, 24);
      ctx.fillStyle = SLATE; ctx.font = '650 13px Geist, sans-serif'; ctx.textAlign = 'right'; ctx.fillText('fixed camera: never moves', cam[0] + 12, cam[1] - 22);
      ctx.fillStyle = CORAL; for (const p of points) { ctx.beginPath(); ctx.arc(p[0], p[1], 4.5, 0, 7); ctx.fill(); }
    }
    if (!reduced) { t += 0.02; requestAnimationFrame(frame); }
  }
  whenVisible(root, frame);
}

// 4. The timeline: which action step commands which predicted frame.
function timelineDemo(root) {
  const { ctx, width, height } = crisp(root.querySelector('canvas'));
  const say = root.querySelector('.say'), STRIDE = 5, STEPS = 16, FRAMES = 5;
  let phase = 0;
  function draw() {
    ctx.clearRect(0, 0, width, height);
    const left = 40, cell = (width - 80) / STEPS, active = Math.floor(phase) % (FRAMES + 1);
    for (let i = 0; i < STEPS; i++) {
      const linked = Array.from({ length: FRAMES }, (_, f) => (f + 1) * STRIDE - 1).indexOf(i);
      ctx.fillStyle = linked >= 0 && linked <= active - 1 ? RED : linked >= 0 ? CORAL : '#f1dfda';
      ctx.fillRect(left + i * cell, 40, cell - 4, 36);
      ctx.fillStyle = INK; ctx.font = '500 11px Geist, sans-serif'; ctx.textAlign = 'center'; ctx.fillText(String(i), left + i * cell + cell / 2 - 2, 62);
    }
    ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.font = '600 12px Geist, sans-serif';
    ctx.fillText('action steps of the chunk (about one second)', left, 28);
    for (let f = 0; f < FRAMES; f++) {
      const stepIndex = (f + 1) * STRIDE - 1, x = left + stepIndex * cell + cell / 2 - 2, within = stepIndex < STEPS;
      const lit = f < active;
      ctx.fillStyle = within ? (lit ? RED : SLATE) : '#c9c2c0';
      ctx.fillRect(left + stepIndex * cell - 20 + (within ? 0 : 0), 130, 40, 30);
      if (within) { ctx.strokeStyle = lit ? RED : '#c9a9a3'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, 130); ctx.lineTo(x, 78); ctx.stroke(); }
      ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.fillText(`frame ${f + 1}`, left + stepIndex * cell + 0, 150);
    }
    ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.fillText('predicted future frames, 5 steps apart', left, 182);
    say.innerHTML = 'Frame <em>f</em> is (<em>f</em>+1)×5 steps ahead and is commanded by action step (<em>f</em>+1)×5 − 1: steps 4, 9, 14 for the first three frames. Frames 4 and 5 would need steps 19 and 24, beyond the 16-step chunk, so they are skipped.';
    if (!reduced) { phase += 0.018; requestAnimationFrame(draw); }
  }
  whenVisible(root, draw);
}

// 5. The gravity gotcha: grouped bars from the dry run.
async function gravityChart(root) {
  const data = await (await fetch(root.dataset.src)).json();
  const svg = root.querySelector('svg'), say = root.querySelector('.say'), buttons = root.querySelectorAll('button');
  const names = { 'observation.images.exterior_image_1_left': 'overhead / world (fixed)', 'observation.images.exterior_image_2_left': 'operator / head', 'observation.images.wrist_image_left': 'left wrist (moves)', 'observation.images.wrist_image_right': 'right wrist (moves)' };
  const series = [['realized', GREEN], ['commanded', RED], ['commanded_minus_gravity', SLATE]];
  let set = 'aloha';
  function draw() {
    const rows = Object.entries(data[set]), rowH = 74, left = 190, width = 720, top = 6, max = 5.2;
    svg.setAttribute('viewBox', `0 0 ${width + 60} ${rows.length * rowH + 20}`);
    svg.innerHTML = '';
    rows.forEach(([key, row], i) => {
      const y = top + i * rowH;
      const label = (set === 'g1' && key.endsWith('_2_left')) ? 'head (moves)' : (set === 'g1' && key.endsWith('_1_left')) ? 'world (fixed)' : names[key];
      svg.insertAdjacentHTML('beforeend', `<text x="0" y="${y + 34}" fill="${INK}">${label}</text>`);
      series.forEach(([name, colour], k) => {
        const value = row[name], w = Math.min(1, value / max) * (width - left);
        svg.insertAdjacentHTML('beforeend',
          `<rect x="${left}" y="${y + 6 + k * 19}" height="15" rx="4" width="0" fill="${colour}"><animate attributeName="width" to="${w}" dur="${reduced ? 0.01 : 0.7}s" fill="freeze"/></rect>` +
          `<text x="${left + w + 8}" y="${y + 18 + k * 19}" fill="${MUTED}">${value.toFixed(2)} cm</text>`);
      });
    });
    say.textContent = set === 'aloha'
      ? 'On the wrist cameras the geometry checks out (green, 0.25 cm). The raw commands are 4.5 cm off (red). Subtracting the gravity extra brings them to 1.0 cm (blue), the size of the arm\'s tracking gap.'
      : 'G1 has a smaller sample (9 episodes). Its head camera agrees less well even with the true motion (green, 2.1 cm); we have not found why.';
  }
  buttons.forEach((b) => b.addEventListener('click', () => {
    set = b.dataset.set; buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b))); draw();
  }));
  whenVisible(root, draw);
}

// 6. Training: the loss and its weight over the run.
async function lossChart(root) {
  const points = await (await fetch(root.dataset.src)).json();
  const svg = root.querySelector('svg'), say = root.querySelector('.say');
  if (!points.length) { say.textContent = 'No data.'; return; }
  const w = 760, h = 240, last = points[points.length - 1].step;
  const top = Math.max(...points.map((p) => p.consistency)) || 1;
  svg.setAttribute('viewBox', `0 0 ${w + 40} ${h + 44}`);
  const x = (s) => 40 + (s / last) * (w - 40);
  const path = (key, scale) => points.map((p, i) => `${i ? 'L' : 'M'}${x(p.step)},${h - (p[key] / scale) * (h - 10)}`).join('');
  svg.innerHTML = `<line x1="40" y1="${h}" x2="${w}" y2="${h}" stroke="rgba(150,40,45,.18)"/>` +
    `<text x="40" y="${h + 22}" fill="${MUTED}">step 0</text><text x="${w}" y="${h + 22}" text-anchor="end" fill="${MUTED}">step ${last}</text>` +
    `<path d="${path('weight', 1)}" fill="none" stroke="${CORAL}" stroke-width="2.5" stroke-dasharray="6 5"/>` +
    `<path d="${path('consistency', top)}" fill="none" stroke="${RED}" stroke-width="3" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${reduced ? 0 : 1}">${reduced ? '' : '<animate attributeName="stroke-dashoffset" to="0" dur="1.6s" fill="freeze"/>'}</path>`;
  root.querySelector('.legend').innerHTML = `<span><i style="background:${RED}"></i>consistency loss (cm², peak ${top.toFixed(2)})</span><span><i style="background:${CORAL}"></i>its weight (0 to 1)</span>`;
  const rise = points.filter((p) => p.weight >= 0.99);
  if (rise.length > 2) {
    const first = rise.slice(0, Math.min(5, rise.length)), final = rise.slice(-5);
    const mean = (a) => a.reduce((s, p) => s + p.consistency, 0) / a.length;
    say.innerHTML = `At full weight the loss goes from <b>${mean(first).toFixed(2)}</b> to <b>${mean(final).toFixed(2)}</b> cm² (mean of the first and last 5 logged points).`;
  }
}

const run = { loop: loopDemo, blind: blindDemo, mount: mountDemo, timeline: timelineDemo, gravity: gravityChart, losses: lossChart };
document.querySelectorAll('[data-demo]').forEach((el) => run[el.dataset.demo](el));

const links = [...document.querySelectorAll('.toc a')];
const reading = new IntersectionObserver((entries) => entries.forEach((e) => {
  if (e.isIntersecting) links.forEach((a) => a.classList.toggle('here', a.getAttribute('href') === `#${e.target.id}`));
}), { rootMargin: '0px 0px -70% 0px' });
document.querySelectorAll('article h2[id]').forEach((h) => reading.observe(h));
