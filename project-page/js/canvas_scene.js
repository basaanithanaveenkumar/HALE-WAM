/**
 * Base class for an animated canvas: handles HiDPI sizing, redraws on resize and
 * runs the animation only while the canvas is on screen.
 */
export class CanvasScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d');
    this.reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.time = 0;
    this.frame = 0;
    this.last = 0;
    // A still frame if motion is reduced; a page may offer a button that overrides this.
    this.paused = this.reducedMotion;
    this.visible = false;
    new ResizeObserver(() => this.resize()).observe(canvas);
    // Off-screen scenes stop their loop so the page stays cheap to scroll.
    new IntersectionObserver((entries) => {
      this.visible = entries.at(-1).isIntersecting;
      if (this.visible) this.start();
      else this.stop();
    }).observe(canvas);
  }

  /** Pause or resume at the visitor's request. */
  setPaused(paused) {
    this.paused = paused;
    if (paused) this.stop();
    else if (this.visible) this.start();
  }

  resize() {
    const ratio = window.devicePixelRatio || 1;
    this.width = this.canvas.clientWidth;
    this.height = this.canvas.clientHeight;
    this.canvas.width = this.width * ratio;
    this.canvas.height = this.height * ratio;
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.redraw();
  }

  start() {
    if (this.paused || this.frame) return;
    this.last = performance.now();
    const tick = (now) => {
      // Cap the step so a background tab does not jump ahead on return.
      this.time += Math.min(now - this.last, 50) / 1000;
      this.last = now;
      this.redraw();
      this.frame = requestAnimationFrame(tick);
    };
    this.frame = requestAnimationFrame(tick);
  }

  stop() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  redraw() {
    if (!this.width) return;
    this.context.clearRect(0, 0, this.width, this.height);
    this.draw();
  }

  /** Paint one frame; subclasses implement this. */
  draw() {
    throw new Error('CanvasScene.draw must be implemented');
  }
}
