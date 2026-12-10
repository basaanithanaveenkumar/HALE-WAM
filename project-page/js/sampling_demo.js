import { CanvasScene } from './canvas_scene.js';

const SECONDS = 3.4; // time to run all sampling steps once

/**
 * Turns noise into a real frame, one sampling step at a time.
 * "euler" is the flow-matching model stepping along the instantaneous velocity; "mean" is the
 * MeanFlow model stepping along the average velocity. Both start from the same noise and are
 * drawn from frames computed offline (see tools/make_meanflow_frames.py), so what you see is what
 * the trained models produced.
 */
export class SamplingDemo extends CanvasScene {
  constructor(canvas, mode, sheets) {
    super(canvas);
    this.mode = mode;
    this.sheets = sheets;
    this.steps = 4;
    this.state = 'idle'; // idle -> loading -> ready | failed
  }

  restart(steps = this.steps) {
    this.steps = steps;
    this.time = 0;
    this.redraw();
  }

  /** Called when the canvas first scrolls into view: fetch the frames. */
  start() {
    if (this.state === 'idle') {
      this.state = 'loading';
      this.sheets.load().then(() => { this.state = 'ready'; }, (error) => {
        console.error('Could not load the demo frames', error);
        this.state = 'failed';
      }).finally(() => this.redraw());
    }
    super.start();
  }

  /** Draw the state after `step` steps, faded in by `alpha`, in the square `box`. */
  paintState(step, alpha, box) {
    const { context } = this;
    context.globalAlpha = alpha;
    context.drawImage(this.sheets.images[this.mode], ...this.sheets.cell(this.steps, step), ...box);
    context.globalAlpha = 1;
  }

  draw() {
    const { context } = this;
    context.textAlign = 'center';
    context.font = '600 13px ui-monospace, monospace';
    context.fillStyle = '#6d4a4c';
    if (this.state !== 'ready') {
      context.fillText(this.state === 'failed' ? 'The frames could not be loaded.' : 'Loading frames…', this.width / 2, this.height / 2);
      return;
    }
    // Loop with a short pause on the finished picture; a still frame if motion is reduced.
    const done = this.reducedMotion ? 1 : Math.min((this.time % (SECONDS + 1.6)) / SECONDS, 1);
    const position = done * this.steps;
    const whole = Math.min(Math.floor(position), this.steps - 1);
    const blend = position - whole;
    const side = Math.min(this.width - 24, this.height - 78);
    const box = [(this.width - side) / 2, 12, side, side];
    context.imageSmoothingQuality = 'high';

    // 1. The picture: the state before this step, with the state after it fading in.
    this.paintState(whole, 1, box);
    if (blend > 0) this.paintState(whole + 1, blend, box);

    // 2. One segment per step taken, and the step count.
    const reached = done >= 1 ? this.steps : whole;
    const gap = 4;
    const segment = (side - gap * (this.steps - 1)) / this.steps;
    for (let i = 0; i < this.steps; i += 1) {
      context.fillStyle = i < reached ? '#701329' : '#e3cbc7';
      context.fillRect(box[0] + i * (segment + gap), side + 22, segment, 6);
    }

    // 3. How close the picture is to the recorded frame.
    const shown = done >= 1 ? this.steps : whole;
    const psnr = this.sheets.psnr(this.mode, this.steps, shown);
    context.font = '700 13px ui-monospace, monospace';
    context.fillStyle = done >= 1 ? '#2f7d4f' : '#6d4a4c';
    context.fillText(`step ${shown} of ${this.steps}   ·   PSNR ${psnr.toFixed(1)} dB`, this.width / 2, side + 52);
  }
}
