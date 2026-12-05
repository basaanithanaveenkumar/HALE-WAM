const SVG = 'http://www.w3.org/2000/svg';
const BOX = { left: 52, right: 628, top: 12, bottom: 268 };

/** Log-scale line chart of one loss for the single-decoder and MoT runs. */
export class LossChart {
  constructor(svg, data) {
    this.svg = svg;
    this.data = data;
  }

  show(metric) {
    const column = this.data.columns.indexOf(metric);
    const runs = ['single', 'mot'];
    const values = runs.flatMap((run) => this.data[run].map((row) => row[column]));
    // Logged values are rounded to 4 decimals, so floor them to keep log() finite.
    const low = Math.log10(Math.max(Math.min(...values), 1e-4));
    const high = Math.log10(Math.max(...values));
    const maxStep = this.data.single.at(-1)[0];
    const x = (step) => BOX.left + (step / maxStep) * (BOX.right - BOX.left);
    const y = (value) => BOX.bottom - ((Math.log10(Math.max(value, 1e-4)) - low) / (high - low)) * (BOX.bottom - BOX.top);

    this.svg.replaceChildren();
    for (let i = 0; i <= 4; i += 1) {
      const value = 10 ** (low + ((high - low) * i) / 4);
      this.add('line', { class: 'gridline', x1: BOX.left, x2: BOX.right, y1: y(value), y2: y(value) });
      this.add('text', { x: BOX.left - 8, y: y(value) + 4, 'text-anchor': 'end' }, value.toPrecision(2));
      const step = (maxStep * i) / 4;
      this.add('text', { x: x(step), y: BOX.bottom + 22, 'text-anchor': i === 4 ? 'end' : 'middle' }, step.toLocaleString('en-US'));
    }
    for (const run of runs) {
      const points = this.data[run].map((row) => `${x(row[0]).toFixed(1)},${y(row[column]).toFixed(1)}`);
      this.add('polyline', { class: run, points: points.join(' ') });
    }
  }

  add(tag, attributes, text = '') {
    const element = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([name, value]) => element.setAttribute(name, value));
    element.textContent = text;
    this.svg.append(element);
  }
}
