import { CanvasScene } from './canvas_scene.js';

const LANES = [-1, 0, 1]; // three inputs on the left, three heads on the right
const COLORS = ['#701329', '#b81d2c', '#e2674f'];
const PARTICLES = 210;

/** Particles from three input streams merge into one sequence and fan out to three heads. */
export class HeroStream extends CanvasScene {
  draw() {
    const { context, width, height } = this;
    for (let i = 0; i < PARTICLES; i += 1) {
      const progress = (i * 0.618034 + this.time * 0.055) % 1;
      const source = LANES[i % 3];
      const target = LANES[Math.floor(i / 3) % 3];
      // 0 at the centre of the page, 1 at either edge.
      const spread = Math.min(Math.abs(progress - 0.5) * 2.2, 1) ** 1.7;
      const lane = progress < 0.5 ? source : target;
      const wobble = Math.sin(i * 12.9 + this.time * 1.3 + progress * 9) * (4 + 15 * spread);
      const x = progress * width;
      const y = height / 2 + lane * spread * height * 0.36 + wobble;
      context.globalAlpha = 0.25 + 0.5 * Math.sin(progress * Math.PI);
      context.fillStyle = COLORS[(lane + 1) % 3];
      context.beginPath();
      context.arc(x, y, 1.6 + (i % 4) * 0.6, 0, Math.PI * 2);
      context.fill();
    }
    context.globalAlpha = 1;
  }
}
