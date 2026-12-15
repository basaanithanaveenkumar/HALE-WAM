/** Entry point: wires the page's elements to their classes. */
import { CitationCopier } from './citation_copier.js';
import { HeroStream } from './hero_stream.js';
import { LensViewer } from './lens_viewer.js';
import { LossChart } from './loss_chart.js';
import { SamplingDemo } from './sampling_demo.js';

const byId = (id) => document.getElementById(id);

const stream = new HeroStream(byId('hero-canvas'));
const pause = byId('pause');
const showPause = () => {
  pause.textContent = stream.paused ? 'Play' : 'Pause';
  pause.setAttribute('aria-pressed', String(stream.paused));
};
pause.addEventListener('click', () => {
  stream.setPaused(!stream.paused);
  showPause();
});
showPause();

const demos = [new SamplingDemo(byId('euler-canvas'), 'euler'), new SamplingDemo(byId('mean-canvas'), 'mean')];
byId('steps').addEventListener('input', (event) => {
  const steps = Number(event.target.value);
  byId('steps-value').textContent = steps;
  demos.forEach((demo) => demo.restart(steps));
});
byId('replay').addEventListener('click', () => demos.forEach((demo) => demo.restart()));

new LensViewer(byId('lens-frame'), byId('lens-open'), document.querySelectorAll('#lens [data-src]'));

new CitationCopier(byId('copy'), byId('bibtex'), byId('copy-status'));

const HERO_ROLLOUTS = {
  transfer: {
    src: './blog/three-stage-rl-recipe/figures/transfer_rollout_task.gif',
    alt: 'ALOHA Bar-Transfer 4-quadrant rollout comparing Behavior Cloning upper two quadrants vs After RL PPO bottom two quadrants',
    badge: 'ALOHA 2 · TransferTask (MANIPULATION_TASKS)',
    title: 'Bimanual Bar-Transfer: Behavior Cloning vs Stabilized PPO',
    desc: 'Upper 2 quadrants play the deterministic Behavior Cloning policy (100% eval, 11.6 cm final). Bottom 2 play stabilized PPO (initial_std=0.02, lr=2e-6, target_kl=0.008), completing goal placement squarely on the blue stand.',
    m1: '0.350 → 0.403 (ρ 0.997)',
    m2: '11.8 cm / 13.9 cm',
  },
  carry: {
    src: './blog/three-stage-rl-recipe/figures/bimanual_rollout_task.gif',
    alt: 'ALOHA Carry-Bar 4-quadrant rollout: upper 2 Behavior Cloning 95% vs bottom 2 After RL PPO 100%',
    badge: 'ALOHA 2 · Carry-Bar (40-episode eval)',
    title: 'Dual-Arm Carry-Bar: 95.0% BC → 100.0% Clipped PPO',
    desc: '300 scripted demos warm-start BC to 95.0% over 40 episodes; 60 iterations of clipped PPO (clip=0.2, target_kl=0.03) lift evaluation success to 100.0%.',
    m1: '0.9423 → 0.9548 score',
    m2: '95.0% → 100.0% (40 eps)',
  },
  lift: {
    src: './blog/three-stage-rl-recipe/figures/barlift_rollout_task.gif',
    alt: 'ALOHA Bar-Lift HaleTrunk 4-quadrant rollout comparing BC vs Stabilized PPO',
    badge: 'ALOHA 2 · Bar-Lift (HaleTrunk + SimHeightJudge)',
    title: 'Bar-Lift on Vision-Language Trunk: Preventing PPO Collapse',
    desc: 'Unadjusted VLM-PPO defaults collapsed 100% BC to 0%. Zero baseline offset, lr=5e-6, target_kl=0.012, and 5 critic warm-up steps sustain 50–100% exploration and 100% eval.',
    m1: 'ρ = 0.984 / AUC = 1.000',
    m2: '100% → 100% (11.2 cm)',
  },
  droid: {
    src: './assets/hale_wam_droid.webp',
    alt: 'Animation of HALE-WAM predicting 5 future frames and 16 actions on a DROID episode',
    badge: 'DROID · 4-Step MeanFlow DiT World Model',
    title: 'Imagining Future Frames Alongside Continuous Action Chunks',
    desc: 'Observes 3 past frames + state, generates a language response, predicts 5 future RGB frames via MeanFlow, and samples a 16-step action chunk.',
    m1: '341 ms (4-step) / 88 ms (1-step)',
    m2: '22.29 dB vs 21.65 dB copy',
  },
};

const heroImg = byId('hero-rollout-img');
let currentRolloutKey = 'transfer';
const selectHeroRollout = (key) => {
  const item = HERO_ROLLOUTS[key];
  if (!item || !heroImg) return;
  currentRolloutKey = key;
  heroImg.src = item.src;
  heroImg.alt = item.alt;
  byId('hero-rollout-badge').textContent = item.badge;
  byId('hero-rollout-title').textContent = item.title;
  byId('hero-rollout-desc').textContent = item.desc;
  byId('hero-m1').textContent = item.m1;
  byId('hero-m2').textContent = item.m2;
  document.querySelectorAll('[data-hero-rollout]').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(btn.dataset.heroRollout === key));
  });
};

document.querySelectorAll('[data-hero-rollout]').forEach((btn) => {
  btn.addEventListener('click', () => selectHeroRollout(btn.dataset.heroRollout));
});

const replayBtn = byId('hero-replay');
if (replayBtn && heroImg) {
  replayBtn.addEventListener('click', () => {
    const src = HERO_ROLLOUTS[currentRolloutKey]?.src || heroImg.src;
    heroImg.src = '';
    requestAnimationFrame(() => { heroImg.src = src; });
  });
}

async function loadChart() {
  const svg = byId('loss-chart');
  try {
    const response = await fetch('./data/droid_losses.json');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const chart = new LossChart(svg, await response.json());
    const buttons = document.querySelectorAll('[data-metric]');
    buttons.forEach((button) => button.addEventListener('click', () => {
      buttons.forEach((other) => other.setAttribute('aria-pressed', String(other === button)));
      chart.show(button.dataset.metric);
    }));
    chart.show('video');
  } catch (error) {
    console.error('Could not load the loss curves', error);
    svg.closest('figure').querySelector('figcaption').textContent = 'The loss curves could not be loaded.';
  }
}

loadChart();
