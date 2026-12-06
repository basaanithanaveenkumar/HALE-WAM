/** Wires the report's interactive figures. */
import { AttentionExplorer } from './attention_explorer.js';
import { LossChart } from '../js/loss_chart.js';
import { SamplingDemo } from '../js/sampling_demo.js';

const byId = (id) => document.getElementById(id);

new AttentionExplorer(byId('attn'));

const demos = [new SamplingDemo(byId('euler-canvas'), 'euler'), new SamplingDemo(byId('mean-canvas'), 'mean')];
byId('steps').addEventListener('input', (event) => {
  const steps = Number(event.target.value);
  byId('steps-value').textContent = steps;
  demos.forEach((demo) => demo.restart(steps));
});
byId('replay').addEventListener('click', () => demos.forEach((demo) => demo.restart()));

async function loadChart() {
  const svg = byId('loss-chart');
  try {
    const response = await fetch('../data/droid_losses.json');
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

// Highlight the section being read in the table of contents.
const links = [...document.querySelectorAll('.toc a')];
const seen = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (entry.isIntersecting) links.forEach((a) => a.classList.toggle('here', a.getAttribute('href') === `#${entry.target.id}`));
  });
}, { rootMargin: '-20% 0px -70% 0px' });
document.querySelectorAll('article h2[id]').forEach((h) => seen.observe(h));
