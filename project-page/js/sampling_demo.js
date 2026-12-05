import { CanvasScene } from './canvas_scene.js';

const PATHS = 9;
const ZOOM = 0.72; // leaves room for Euler overshoot above and below the paths
const SECONDS = 3.2; // time to run all sampling steps once

/**
 * Toy sampler on curved 2-D paths.
 * "euler" steps along the tangent (instantaneous velocity); "mean" steps along the
 * chord (exact average velocity), which is what MeanFlow learns to predict.
 */
export class SamplingDemo extends CanvasScene {
  constructor(canvas, mode) {
    super(canvas);
    this.mode = mode;
    this.steps = 4;
  }

  restart(steps = this.steps) {
    this.steps = steps;
    this.time = 0;
    this.redraw();
  }

  /** Point on path `index` at time t, in unit coordinates. */
  point(index, t) {
    const lane = index / (PATHS - 1);
    const angle = (lane - 0.5) * 2.1;
    const start = [0.12 + 0.05 * Math.sin(index * 7), 0.5 + (lane - 0.5) * 0.28];
    const end = [0.68 + 0.2 * Math.cos(angle), 0.5 + 0.4 * Math.sin(angle)];
    const bend = (index % 2 ? 1 : -1) * 0.2;
    return [
      start[0] + (end[0] - start[0]) * t,
      start[1] + (end[1] - start[1]) * t + bend * Math.sin(Math.PI * t),
    ];
  }

  /** Positions after each of the sampling steps, starting from the noise sample. */
  trajectory(index) {
    const dt = 1 / this.steps;
    const points = [this.point(index, 0)];
    for (let k = 0; k < this.steps; k += 1) {
      const t = k * dt;
      if (this.mode === 'mean') {
        points.push(this.point(index, t + dt));
        continue;
      }
      const ahead = this.point(index, t + 1e-4);
      const here = this.point(index, t);
      const last = points[k];
      points.push(last.map((value, axis) => value + (dt * (ahead[axis] - here[axis])) / 1e-4));
    }
    return points;
  }

  draw() {
    // Loop with a short pause on the finished picture; a still frame if motion is reduced.
    const done = this.reducedMotion ? 1 : Math.min((this.time % (SECONDS + 1.4)) / SECONDS, 1);
    for (let index = 0; index < PATHS; index += 1) {
      const truth = Array.from({ length: 41 }, (_, i) => this.point(index, i / 40));
      this.line(truth, '#c99a9a', 1, [3, 5]);
      this.dot(truth[40], 6, '#701329', false);

      const points = this.trajectory(index);
      const position = done * this.steps;
      const whole = Math.min(Math.floor(position), this.steps - 1);
      const head = points[whole].map((v, axis) => v + (points[whole + 1][axis] - v) * (position - whole));
      this.line([...points.slice(0, whole + 1), head], '#b81d2c', 2, []);
      points.slice(0, whole + 1).forEach((p) => this.dot(p, 2.5, '#b81d2c', true));
      this.dot(head, 4.5, '#e2674f', true);
    }
  }

  pixel([x, y]) {
    return [x * this.width, (0.5 + (y - 0.5) * ZOOM) * this.height];
  }

  line(points, color, width, dash) {
    const { context } = this;
    context.strokeStyle = color;
    context.lineWidth = width;
    context.setLineDash(dash);
    context.beginPath();
    points.forEach((p) => context.lineTo(...this.pixel(p)));
    context.stroke();
    context.setLineDash([]);
  }

  dot(point, radius, color, filled) {
    const { context } = this;
    context.beginPath();
    context.arc(...this.pixel(point), radius, 0, Math.PI * 2);
    context.fillStyle = color;
    context.strokeStyle = color;
    context.lineWidth = 1.5;
    if (filled) context.fill();
    else context.stroke();
  }
}
