import { CanvasScene } from './canvas_scene.js';
import { DigitShape } from './digit_shape.js';

const POINTS = 700;
const SECONDS = 3.4; // time to run all sampling steps once
const SAMPLED = 7; // particles whose full curved path is drawn

/**
 * Turns a cloud of noise into a handwritten digit, to show why the size of a sampling step matters.
 * Every dot follows its own curved path from noise to a point of the digit.
 * "euler" steps along the tangent at the start of the step (instantaneous velocity);
 * "mean" steps along the chord (the exact average velocity), which is what MeanFlow learns.
 */
export class SamplingDemo extends CanvasScene {
  constructor(canvas, mode) {
    super(canvas);
    this.mode = mode;
    this.steps = 4;
    this.digit = new DigitShape(POINTS);
    this.random = DigitShape.generator(21);
    // Each dot's noise start (unit offsets from the cloud centre) and the sign and size of its bend.
    this.noise = this.digit.points.map(() => [this.gauss(), this.gauss()]);
    this.bend = this.digit.points.map(() => (this.random() < 0.5 ? -1 : 1) * (0.05 + 0.05 * this.random()));
  }

  gauss() {
    return Math.sqrt(-2 * Math.log(1 - this.random())) * Math.cos(2 * Math.PI * this.random());
  }

  restart(steps = this.steps) {
    this.steps = steps;
    this.time = 0;
    this.redraw();
  }

  /** Where things sit on this canvas, in pixels. */
  layout() {
    const unit = this.height * 0.3;
    return {
      unit,
      cloud: [this.width * 0.15, this.height * 0.6],
      digit: [this.width * 0.74, this.height * 0.62],
    };
  }

  /** Start, end and curved bend (all pixels) of the path of dot `index`. */
  route(index, place) {
    const start = [place.cloud[0] + this.noise[index][0] * place.unit * 0.42, place.cloud[1] + this.noise[index][1] * place.unit * 0.42];
    const [x, y] = this.digit.points[index];
    const end = [place.digit[0] + x * place.unit, place.digit[1] + y * place.unit];
    const run = [end[0] - start[0], end[1] - start[1]];
    const length = Math.hypot(run[0], run[1]);
    const side = [-run[1] / length, run[0] / length];
    return { start, end, run, side, bend: this.bend[index] * length };
  }

  /** Point of the true path at time t in [0, 1]. */
  along(route, t) {
    const swing = route.bend * Math.sin(Math.PI * t);
    return [route.start[0] + route.run[0] * t + route.side[0] * swing, route.start[1] + route.run[1] * t + route.side[1] * swing];
  }

  /** Instantaneous velocity of the true path at time t (pixels per unit time). */
  velocity(route, t) {
    const swing = route.bend * Math.PI * Math.cos(Math.PI * t);
    return [route.run[0] + route.side[0] * swing, route.run[1] + route.side[1] * swing];
  }

  /** Positions after each sampling step, from the noise sample to the final one. */
  trajectory(route) {
    const dt = 1 / this.steps;
    const points = [route.start];
    for (let k = 0; k < this.steps; k += 1) {
      if (this.mode === 'mean') {
        points.push(this.along(route, (k + 1) * dt));
      } else {
        const v = this.velocity(route, k * dt);
        points.push([points[k][0] + dt * v[0], points[k][1] + dt * v[1]]);
      }
    }
    return points;
  }

  draw() {
    const { context } = this;
    const place = this.layout();
    // Loop with a short pause on the finished picture; a still frame if motion is reduced.
    const done = this.reducedMotion ? 1 : Math.min((this.time % (SECONDS + 1.6)) / SECONDS, 1);
    const position = done * this.steps;
    const whole = Math.min(Math.floor(position), this.steps - 1);
    const routes = this.digit.points.map((_, index) => this.route(index, place));
    const stride = Math.floor(routes.length / SAMPLED);

    // 1. The goal: the digit as faint dots.
    routes.forEach((route) => this.dot(route.end, 2.6, '#ead0cb'));
    routes.forEach((route) => this.dot(route.start, 1.8, '#e3cbc7'));
    context.font = '600 12px ui-monospace, monospace';
    context.fillStyle = '#6d4a4c';
    context.textAlign = 'center';
    context.fillText('noise: where every dot starts', place.cloud[0] + 40, this.height - 12);
    context.fillText('goal: a handwritten 2 (MNIST)', place.digit[0], this.height - 12);

    // 2. A few true curved paths (dashed) and the steps taken along them.
    let miss = 0;
    routes.forEach((route, index) => {
      const points = this.trajectory(route);
      const head = points[whole].map((v, axis) => v + (points[whole + 1][axis] - v) * (position - whole));
      if (index % stride === 0) {
        const truth = Array.from({ length: 41 }, (_, i) => this.along(route, i / 40));
        this.line(truth, '#d9b8b3', 1, [3, 5]);
        this.line([...points.slice(0, whole + 1), head], '#701329', 1.3, []);
      }
      const last = points[this.steps];
      miss += Math.hypot(last[0] - route.end[0], last[1] - route.end[1]);
      this.dot(head, 2.5, this.digit.colors[index]);
    });

    // 3. The verdict, once every step has been taken.
    const width = place.unit * this.digit.width;
    const percent = Math.round((100 * miss) / routes.length / width);
    context.textAlign = 'left';
    context.font = '700 13px ui-monospace, monospace';
    context.fillStyle = done >= 1 ? (percent === 0 ? '#2f7d4f' : '#b81d2c') : '#6d4a4c';
    context.fillText(done >= 1 ? `average miss: ${percent}% of the digit's width` : `step ${Math.min(whole + 1, this.steps)} of ${this.steps}`, 12, 22);
  }

  line(points, color, width, dash) {
    const { context } = this;
    context.strokeStyle = color;
    context.lineWidth = width;
    context.setLineDash(dash);
    context.beginPath();
    points.forEach((p) => context.lineTo(p[0], p[1]));
    context.stroke();
    context.setLineDash([]);
  }

  dot(point, radius, color) {
    const { context } = this;
    context.beginPath();
    context.arc(point[0], point[1], radius, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();
  }
}
