/** One handwritten digit from MNIST (training image 25, a 2), as 28 rows of intensities 0 to 9. */
const IMAGE = [
  '0000000000000000000000000000',
  '0000000000000000000000000000',
  '0000000000000000000000000000',
  '0000000000000000000000000000',
  '0000000000003359731000000000',
  '0000000000179999998600000000',
  '0000000146999999999994100000',
  '0000000499998888899999400000',
  '0000000469850000049999400000',
  '0000000001100000029999300000',
  '0000000000000000589994000000',
  '0000000000000026999980000000',
  '0000000000000399999410000000',
  '0000000000014999996100000000',
  '0000000000189999940000000000',
  '0000000004999740000000000000',
  '0000000018997000000000000000',
  '0000000499970000000000000000',
  '0000001899700000011688872000',
  '0000018999520055589999930000',
  '0000005999998899999999940000',
  '0000000699999999999994400000',
  '0000000279999999820000000000',
  '0000000003499533200000000000',
  '0000000000000000000000000000',
  '0000000000000000000000000000',
  '0000000000000000000000000000',
  '0000000000000000000000000000',
];

/** The digit as a cloud of points: the object the MeanFlow demo turns noise into. */
export class DigitShape {
  /**
   * @param {number} count number of points
   * @param {number} seed makes the same cloud every time
   */
  constructor(count, seed = 7) {
    this.random = DigitShape.generator(seed);
    /** Points in local units: x to the right, y down, the whole 28 x 28 image spans -1 to 1. */
    this.points = [];
    /** One colour per point, from coral at the top to wine at the bottom. */
    this.colors = [];
    this.fill(count);
    const xs = this.points.map((p) => p[0]);
    /** Width of the ink, the yardstick for how far the dots miss. */
    this.width = Math.max(...xs) - Math.min(...xs);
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

  /** Pick pixels in proportion to their ink, then a random spot inside each pixel. */
  fill(count) {
    const ink = IMAGE.flatMap((row, y) => [...row].map((value, x) => [x, y, Number(value)])).filter((pixel) => pixel[2] > 0);
    const total = ink.reduce((sum, pixel) => sum + pixel[2], 0);
    while (this.points.length < count) {
      let target = this.random() * total;
      const [x, y] = ink.find((pixel) => (target -= pixel[2]) <= 0) ?? ink.at(-1);
      const px = ((x + this.random()) / 28) * 2 - 1;
      const py = ((y + this.random()) / 28) * 2 - 1;
      this.points.push([px, py]);
      this.colors.push(DigitShape.colorAt((py + 0.7) / 1.4));
    }
  }

  /** Coral at the top, red in the middle, wine at the bottom; `share` runs from 0 to 1. */
  static colorAt(share) {
    const stops = [[226, 103, 79], [184, 29, 44], [112, 19, 41]];
    const s = Math.min(Math.max(share, 0), 1) * 2;
    const i = Math.min(Math.floor(s), 1);
    const mix = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * (s - i)));
    return `rgb(${mix.join(',')})`;
  }
}
