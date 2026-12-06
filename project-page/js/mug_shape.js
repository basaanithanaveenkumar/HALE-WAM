/** A mug made of points (handle and steam included), the object the MeanFlow demo turns noise into. */
export class MugShape {
  /**
   * @param {number} count number of points on the mug itself
   * @param {number} seed makes the same mug every time
   */
  constructor(count, seed = 7) {
    this.random = MugShape.generator(seed);
    /** Points in local units: x to the right, y down, the mug about 1.75 wide and 1.85 tall. */
    this.points = [];
    /** One colour per point, so the object shows up as it forms. */
    this.colors = [];
    this.fill(count);
    this.addSteam(Math.round(count * 0.12));
  }

  /** Small seeded random numbers in [0, 1). */
  static generator(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let mixed = Math.imul(state ^ (state >>> 15), state | 1);
      mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
      return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** The colour of a point of the body or handle, or null when the point is outside the mug. */
  static colorAt(x, y) {
    const handle = Math.hypot(x - 0.42, y - 0.1);
    if (x >= 0.3 && handle <= 0.42 && handle >= 0.2) return '#f2a65a';
    const insideBody = x >= -0.8 && x <= 0.4 && y >= -0.55 && y <= 0.75 && MugShape.roundedBottom(x, y);
    if (!insideBody) return null;
    if (y < -0.35) return '#701329'; // the coffee at the top
    const share = (y + 0.35) / 1.1;
    return share < 0.5 ? '#e2674f' : '#b81d2c';
  }

  /** True unless the point falls in a rounded bottom corner that is cut away. */
  static roundedBottom(x, y) {
    const radius = 0.22;
    const dx = Math.max(-0.8 + radius - x, x - (0.4 - radius), 0);
    const dy = Math.max(y - (0.75 - radius), 0);
    return Math.hypot(dx, dy) <= radius;
  }

  fill(count) {
    while (this.points.length < count) {
      const x = -0.85 + this.random() * 1.75;
      const y = -0.6 + this.random() * 1.4;
      const color = MugShape.colorAt(x, y);
      if (color) {
        this.points.push([x, y]);
        this.colors.push(color);
      }
    }
  }

  /** Two wavy lines of steam above the mug. */
  addSteam(count) {
    for (let i = 0; i < count; i += 1) {
      const line = i % 2;
      const along = this.random();
      const y = -0.72 - along * 0.42;
      const x = -0.4 + line * 0.5 + 0.09 * Math.sin(along * 9 + line * 2) + (this.random() - 0.5) * 0.04;
      this.points.push([x, y]);
      this.colors.push('#e08aa9');
    }
  }
}
