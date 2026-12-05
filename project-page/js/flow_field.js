/** Tunable settings of the hero flow animation. */
export const FLOW_CONFIG = Object.freeze({
  particleCount: 1000,  // dots travelling at once
  speed: 0.13,          // share of the path covered per second
  overshoot: 0.1,       // how far past each side the path reaches, as a share of width
  spread: 0.17,         // vertical scatter on the left, as a share of height
  startHeight: 0.79,    // centre of the stream on the left, as a share of height
  endHeight: 0.75,      // centre of the stream on the right
  targetSpread: 0.17,   // height of the stream on the right, as a share of height
  colors: Object.freeze(['#e60023', '#ff2d55', '#ff6a00', '#a3001a']),
});

/**
 * Particles that stream across the whole width, entering off the left edge and leaving off
 * the right edge. Works in shares of width and height and never touches the DOM.
 */
export class FlowField {
  /**
   * @param {object} config Settings shaped like FLOW_CONFIG.
   * @param {() => number} random Source of numbers in [0, 1), injectable for checks.
   */
  constructor(config = FLOW_CONFIG, random = Math.random) {
    this.config = config;
    this.particles = Array.from({ length: config.particleCount }, () => ({
      offset: random(),
      angle: 2 * Math.PI * random(),
      radius: Math.sqrt(random()), // square root spreads dots evenly over the disc
      lane: random(),              // fixed place within the band on the right
    }));
  }

  /** How far along its path a particle is after `seconds`, wrapping back to the start. */
  progress(particle, seconds) {
    return (particle.offset + this.config.speed * seconds) % 1;
  }

  /** Position of a particle at `progress`, as {x, y} shares of width and height. */
  position(particle, progress) {
    const { spread, startHeight, endHeight, targetSpread, overshoot } = this.config;
    const entry = startHeight + spread * particle.radius * Math.sin(particle.angle);
    const exit = endHeight + targetSpread * (particle.lane - 0.5);
    const eased = progress * progress * (3 - 2 * progress); // gentle bend between the heights
    // x is linear and runs past both edges, so no dot is ever seen starting or stopping.
    return { x: -overshoot + (1 + 2 * overshoot) * progress, y: entry + (exit - entry) * eased };
  }
}
