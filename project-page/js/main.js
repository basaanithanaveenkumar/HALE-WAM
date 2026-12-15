/** Entry point: wires the page's elements to their classes. */
import { ArchSwitcher } from './arch_switcher.js';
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

new ArchSwitcher(
  byId('arch-demo-img'),
  byId('arch-demo-link'),
  byId('arch-demo-caption'),
  document.querySelectorAll('#arch-tabs [data-arch-src]'),
);

new CitationCopier(byId('copy'), byId('bibtex'), byId('copy-status'));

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
