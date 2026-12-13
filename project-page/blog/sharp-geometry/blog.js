// Interactive figures of the "sharp geometry" post. Every figure is built from a small,
// self-contained function; animations run only while visible and respect reduced motion.
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const RED = '#b81d2c', WINE = '#701329', CORAL = '#e2674f', SLATE = '#4d5873', LINE = 'rgba(150,40,45,.18)';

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

// 1. A sphere coloured by its normals, next to the same sphere lit by a moving light.
function normalSphere(root) {
  const canvas = root.querySelector('canvas');
  const { ctx, width, height } = crisp(canvas);
  const size = Math.min(width / 2, height) - 30, r = size / 2;
  const image = ctx.createImageData(Math.round(size), Math.round(size));
  const say = root.querySelector('.say');
  let angle = 0;
  function frame() {
    const light = [Math.cos(angle), -0.5, -Math.sin(angle) * 0.6 - 0.6];
    const norm = Math.hypot(...light);
    for (let half = 0; half < 2; half++) {
      for (let y = 0; y < image.height; y++) {
        for (let x = 0; x < image.width; x++) {
          const nx = (x - r) / r, ny = (y - r) / r, d = nx * nx + ny * ny, i = (y * image.width + x) * 4;
          if (d > 1) { image.data[i + 3] = 0; continue; }
          const nz = -Math.sqrt(1 - d);  // facing the camera
          if (half === 0) {  // normal colours: x -> red, up -> green, towards us -> blue
            image.data[i] = (nx + 1) * 127.5; image.data[i + 1] = (-ny + 1) * 127.5; image.data[i + 2] = (-nz + 1) * 127.5;
          } else {           // shading: brightness = how much the surface faces the light
            const s = Math.max(0, (nx * light[0] + ny * light[1] + nz * light[2]) / norm);
            image.data[i] = 60 + 190 * s; image.data[i + 1] = 30 + 110 * s; image.data[i + 2] = 40 + 100 * s;
          }
          image.data[i + 3] = 255;
        }
      }
      ctx.putImageData(image, half * width / 2 + (width / 2 - size) / 2, 10);
    }
    ctx.fillStyle = '#35171a'; ctx.font = '600 14px Geist, sans-serif'; ctx.textAlign = 'center';
    ctx.clearRect(0, height - 18, width, 18);
    ctx.fillText('normals: the same in any light', width / 4, height - 4);
    ctx.fillText('colours: change as the light moves', 3 * width / 4, height - 4);
    if (!reduced) { angle += 0.03; requestAnimationFrame(frame); }
  }
  say.innerHTML = 'Left: each pixel is coloured by the direction its surface faces. <b>Right</b>: the same ball as a camera sees it. Watch the right one change while the left one stays put.';
  whenVisible(root, frame);
}

// 2. Shrinking two pixels to one across an edge: averaging invents a depth, picking does not.
function flyingPixels(root) {
  const canvas = root.querySelector('canvas');
  const { ctx, width, height } = crisp(canvas);
  // labels at 2x: an arm at 1 m in front of a wall at 5 m; the third pair straddles the edge
  const big = [1, 1, 1, 1, 1, 5, 5, 5, 5, 5];
  const say = root.querySelector('.say');
  const buttons = root.querySelectorAll('button');
  let method = 'average', t = 0;
  buttons.forEach((b) => b.addEventListener('click', () => {
    method = b.dataset.method; t = 0;
    buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    draw();
  }));
  function shrink() {
    const out = [];
    for (let i = 0; i < big.length; i += 2) {
      const [a, b] = [big[i], big[i + 1]];
      // the median of two is either of them; keep the first, as a real pixel
      out.push(method === 'average' ? (a + b) / 2 : a);
    }
    return out;
  }
  function bars(values, top, cell, alpha) {
    values.forEach((v, i) => {
      const x = 40 + i * cell, h = v * 22, invented = v !== 1 && v !== 5;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = invented ? CORAL : top < 100 ? SLATE : RED;
      ctx.fillRect(x + 3, top + 120 - h, cell - 6, h);
      ctx.fillStyle = '#35171a'; ctx.font = '500 12px Geist, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(`${v} m`, x + cell / 2, top + 136);
      ctx.globalAlpha = 1;
    });
  }
  function draw() {
    ctx.clearRect(0, 0, width, height);
    const cell = (width - 80) / big.length;
    ctx.font = '650 13px Geist, sans-serif'; ctx.textAlign = 'left'; ctx.fillStyle = WINE;
    ctx.fillText('labels at 2x: a robot arm (1 m) in front of a wall (5 m)', 40, 18);
    bars(big, 24, cell, 1);
    const small = shrink(), alpha = reduced ? 1 : Math.min(1, t / 40);
    ctx.globalAlpha = alpha; ctx.fillStyle = WINE; ctx.textAlign = 'left';
    ctx.fillText(method === 'average' ? 'shrunk by averaging each pair' : 'shrunk by keeping one real pixel of each pair', 40, 190);
    ctx.globalAlpha = 1;
    bars(small, 196, cell * 2, alpha);
    say.innerHTML = method === 'average'
      ? '<b>Averaging</b> gives the pair that straddles the edge a depth of <b>3 m</b>: a point floating in empty air between the arm and the wall, a "flying pixel".'
      : 'The <b>median pick</b> keeps one real pixel of every pair, so every depth belongs to a real surface and the edge stays one pixel sharp.';
    if (!reduced && t < 40) { t++; requestAnimationFrame(draw); }
  }
  whenVisible(root, draw);
}

// 3. Before/after slider over two images.
function compareSlider(root) {
  const after = root.querySelector('.after'), handle = root.querySelector('.handle');
  function move(clientX) {
    const box = root.getBoundingClientRect();
    const share = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
    after.style.clipPath = `inset(0 0 0 ${share * 100}%)`;
    handle.style.left = `${share * 100}%`;
  }
  root.addEventListener('pointerdown', (e) => { root.setPointerCapture(e.pointerId); move(e.clientX); });
  root.addEventListener('pointermove', (e) => { if (e.buttons) move(e.clientX); });
  root.tabIndex = 0;
  root.addEventListener('keydown', (e) => {
    const left = parseFloat(handle.style.left || '50') + (e.key === 'ArrowRight' ? 5 : e.key === 'ArrowLeft' ? -5 : 0);
    const box = root.getBoundingClientRect();
    move(box.left + (left / 100) * box.width);
  });
}

// 4. Teacher benchmark: one grouped bar chart, metric chosen with buttons.
async function benchmarkChart(root) {
  const data = await (await fetch(root.dataset.src)).json();
  const svg = root.querySelector('svg'), say = root.querySelector('.say');
  const metrics = {
    depth_boundary_f1: ['depth edge F1 (higher = sharper)', 1, false],
    normal_boundary_f1: ['normal edge F1 (higher = sharper)', 1, false],
    depth_abs_rel: ['depth error (lower is better)', 0.3, true],
    normal_deg: ['normal error in degrees (lower is better)', 30, true],
    seconds_per_frame: ['seconds per frame on an Apple M4', 14, true],
  };
  const setups = [...new Set(data.rows.map((r) => r.setup))];
  const colours = { aloha: RED, g1: SLATE };
  function draw(metric) {
    const [label, top] = metrics[metric];
    const rowH = 54, left = 250, width = 760;
    svg.setAttribute('viewBox', `0 0 ${width + 40} ${setups.length * rowH + 30}`);
    svg.innerHTML = '';
    setups.forEach((setup, i) => {
      const y = 10 + i * rowH;
      svg.insertAdjacentHTML('beforeend', `<text x="0" y="${y + 26}" fill="#35171a">${setup}</text>`);
      ['aloha', 'g1'].forEach((robot, k) => {
        const row = data.rows.find((r) => r.setup === setup && r.robot === robot);
        const value = row[metric], w = Math.min(1, value / top) * (width - left);
        svg.insertAdjacentHTML('beforeend',
          `<rect x="${left}" y="${y + 6 + k * 20}" height="16" rx="4" width="0" fill="${colours[robot]}"><animate attributeName="width" to="${w}" dur="${reduced ? 0.01 : 0.7}s" fill="freeze"/></rect>` +
          `<text x="${left + w + 8}" y="${y + 19 + k * 20}" fill="#6d4a4c">${value < 10 ? value.toFixed(3) : value.toFixed(1)}</text>`);
      });
    });
    say.textContent = `${label}. ${data.frames_per_robot} simulator frames per robot, with the renderer's exact depth as the answer.`;
  }
  root.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
    root.querySelectorAll('button').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
    draw(b.dataset.metric);
  }));
  whenVisible(root, () => draw('depth_boundary_f1'));
}

// 5. Why slope losses catch blur: a sharp target, a blurred prediction, their errors.
function derivativeDemo(root) {
  const canvas = root.querySelector('canvas'), slider = root.querySelector('input'), say = root.querySelector('.say');
  const { ctx, width, height } = crisp(canvas);
  const n = 120, target = Array.from({ length: n }, (_, i) => (i < n / 2 ? 1 : 2));
  function blur(blurWidth) {
    return target.map((_, i) => {
      if (blurWidth === 0) return target[i];
      const t = (i - n / 2) / blurWidth;
      return 1.5 + 0.5 * Math.tanh(t * 2);
    });
  }
  function plot(values, y0, h, low, high, colour, dashed) {
    ctx.beginPath(); ctx.setLineDash(dashed ? [6, 5] : []); ctx.strokeStyle = colour; ctx.lineWidth = 2.5;
    values.forEach((v, i) => {
      const x = 30 + (i / (n - 1)) * (width - 60), y = y0 + h - ((v - low) / (high - low)) * h;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke(); ctx.setLineDash([]);
  }
  function draw() {
    const blurWidth = Number(slider.value), pred = blur(blurWidth);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = WINE; ctx.font = '650 13px Geist, sans-serif'; ctx.textAlign = 'left';
    ctx.fillText('depth along one row of pixels', 30, 16);
    plot(target, 24, 120, 0.8, 2.2, SLATE, true); plot(pred, 24, 120, 0.8, 2.2, RED, false);
    const slope = (a) => a.slice(1).map((v, i) => v - a[i]);
    ctx.fillText('its slope (the first derivative)', 30, 176);
    plot(slope(target), 184, 90, -0.1, 1.05, SLATE, true); plot(slope(pred), 184, 90, -0.1, 1.05, RED, false);
    const valueError = pred.reduce((s, v, i) => s + Math.abs(v - target[i]), 0) / n;
    const st = slope(target), sp = slope(pred);
    const slopeError = sp.reduce((s, v, i) => s + Math.abs(v - st[i]), 0);
    say.innerHTML = `Blur of ${blurWidth} pixels: average depth error <b>${valueError.toFixed(3)}</b>, total slope error <b>${slopeError.toFixed(2)}</b>. ` +
      (blurWidth ? 'A little blur barely moves the average error, but the slope error is large at once: the sharp jump of the dashed slope is missing.' : 'No blur: both errors are zero.');
  }
  slider.addEventListener('input', draw);
  whenVisible(root, draw);
}

// 6. Which targets fit in a DiT token: patch values against the token width.
function channelFit(root) {
  const say = root.querySelector('.say'), bar = root.querySelector('.fill'), chosen = new Set(['depth', 'normal']);
  const channels = { rgb: 3, depth: 1, normal: 3 };
  function update() {
    const c = [...chosen].reduce((s, k) => s + channels[k], 0), values = 8 * 8 * c, token = 256;
    bar.style.width = `${Math.min(100, (values / 448) * 100)}%`;
    bar.style.background = values <= token ? '#3a8f5c' : RED;
    say.innerHTML = c === 0 ? 'Pick at least one target.'
      : `${c} channel${c > 1 ? 's' : ''}: an 8 × 8 patch holds <b>${values}</b> numbers, the token has room for <b>256</b>. ` +
        (values <= token ? 'It fits: the network can pass every value through.' : 'It does not fit: some noise cannot be cancelled, and samples stay grainy.');
  }
  root.querySelectorAll('button').forEach((b) => {
    b.setAttribute('aria-pressed', String(chosen.has(b.dataset.target)));
    b.addEventListener('click', () => {
      chosen.has(b.dataset.target) ? chosen.delete(b.dataset.target) : chosen.add(b.dataset.target);
      b.setAttribute('aria-pressed', String(chosen.has(b.dataset.target)));
      update();
    });
  });
  update();
}

// 7. Loss curves of the short training run.
async function lossChart(root) {
  const curves = await (await fetch(root.dataset.src)).json();
  const svg = root.querySelector('svg');
  const series = [['depth', 'depth error', RED], ['depth_ms', 'depth slopes, all scales', CORAL], ['normal', 'normal error', SLATE], ['normal_ms', 'normal slopes, all scales', '#8f9bb8']];
  const points = curves.filter((p) => p.depth !== undefined), w = 760, h = 260;
  const top = Math.max(...points.flatMap((p) => series.map(([k]) => p[k])));
  const last = points[points.length - 1].step;
  svg.setAttribute('viewBox', `0 0 ${w + 40} ${h + 40}`);
  svg.innerHTML = `<line x1="40" y1="${h}" x2="${w}" y2="${h}" stroke="${LINE}"/><text x="40" y="${h + 22}" fill="#6d4a4c">step 0</text><text x="${w}" y="${h + 22}" text-anchor="end" fill="#6d4a4c">step ${last}</text>`;
  series.forEach(([key, , colour]) => {
    const d = points.map((p, i) => `${i ? 'L' : 'M'}${40 + (p.step / last) * (w - 40)},${h - (p[key] / top) * (h - 10)}`).join('');
    svg.insertAdjacentHTML('beforeend', `<path d="${d}" fill="none" stroke="${colour}" stroke-width="2.5" pathLength="1" stroke-dasharray="1" stroke-dashoffset="${reduced ? 0 : 1}">${reduced ? '' : '<animate attributeName="stroke-dashoffset" to="0" dur="1.6s" fill="freeze"/>'}</path>`);
  });
  root.querySelector('.legend').innerHTML = series.map(([, name, colour]) => `<span><i style="background:${colour}"></i>${name}</span>`).join('');
}

const run = { 'normal-sphere': normalSphere, 'flying-pixels': flyingPixels, compare: compareSlider, benchmark: benchmarkChart, derivative: derivativeDemo, 'channel-fit': channelFit, losses: lossChart };
document.querySelectorAll('[data-demo]').forEach((el) => run[el.dataset.demo](el));

// highlight the section being read in the contents
const links = [...document.querySelectorAll('.toc a')];
const reading = new IntersectionObserver((entries) => entries.forEach((e) => {
  if (e.isIntersecting) links.forEach((a) => a.classList.toggle('here', a.getAttribute('href') === `#${e.target.id}`));
}), { rootMargin: '0px 0px -70% 0px' });
document.querySelectorAll('article h2[id]').forEach((h) => reading.observe(h));
