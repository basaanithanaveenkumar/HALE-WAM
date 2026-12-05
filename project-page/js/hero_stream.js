import { CanvasScene } from './canvas_scene.js';
import { FlowField } from './flow_field.js';

const NARROW = 700; // px; below this the stream is thinned

/** Draws a FlowField behind the hero: dots, a trail on every third and a halo on every twelfth. */
export class HeroStream extends CanvasScene {
  constructor(canvas, field = new FlowField()) {
    super(canvas);
    this.field = field;
  }

  draw() {
    // The base class may draw once while it is still constructing, before the field exists.
    if (!this.field) return;
    const { colors } = this.field.config;
    const narrow = this.width < NARROW;
    this.field.particles.forEach((particle, i) => {
      if (narrow && i % 2 === 1) return; // half the dots on phones, so they do not clump
      const color = colors[i % colors.length];
      const progress = this.field.progress(particle, this.time);
      const head = this.field.position(particle, progress);
      const size = (1.1 + 1.5 * progress) * (narrow ? 0.7 : 1);
      if (i % 3 === 0) this.trail(particle, progress, color); // shows the direction of flow
      if (i % 12 === 0) this.dot(head, size * 3, color, 0.18); // bright "signals"
      this.dot(head, size, color, 0.6 + 0.4 * progress);
    });
    this.context.globalAlpha = 1;
  }

  dot(point, radius, color, alpha) {
    const { context } = this;
    context.globalAlpha = alpha;
    context.fillStyle = color;
    context.beginPath();
    context.arc(point.x * this.width, point.y * this.height, radius, 0, 2 * Math.PI);
    context.fill();
  }

  trail(particle, progress, color) {
    const { context } = this;
    context.globalAlpha = 0.4;
    context.strokeStyle = color;
    context.lineWidth = 1.2;
    context.beginPath();
    for (let k = 0; k <= 8; k += 1) {
      const point = this.field.position(particle, Math.max(0, progress - 0.018 * k));
      context.lineTo(point.x * this.width, point.y * this.height);
    }
    context.stroke();
  }
}
