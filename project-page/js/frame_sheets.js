/**
 * The pre-computed frames of the MeanFlow demo: one sprite sheet per sampler plus a manifest.
 *
 * Row n-1 of a sheet holds the states after 1 .. n steps of an n-step run; the first cell of the
 * last row is the starting noise. The manifest gives the cell size and the PSNR of every state
 * against the recorded frame. Everything loads the first time the demo is asked for it.
 */
export class FrameSheets {
  constructor(base) {
    this.base = base;
    this.ready = null;
    this.manifest = null;
    this.images = {};
  }

  /** Resolves with this object once the manifest and both sheets are in; rejects if any fails. */
  load() {
    if (!this.ready) {
      this.ready = (async () => {
        const response = await fetch(`${this.base}/manifest.json`);
        if (!response.ok) throw new Error(`manifest: HTTP ${response.status}`);
        this.manifest = await response.json();
        await Promise.all(['euler', 'mean'].map((mode) => this.#image(mode)));
        return this;
      })();
    }
    return this.ready;
  }

  #image(mode) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => { this.images[mode] = image; resolve(); };
      image.onerror = () => reject(new Error(`could not load ${mode}.webp`));
      image.src = `${this.base}/${mode}.webp`;
    });
  }

  /** Source rectangle in the sheet of the state after `step` of `steps` steps (step 0 is the noise). */
  cell(steps, step) {
    const size = this.manifest.cell;
    return step === 0 ? [0, size * this.manifest.maxSteps, size, size] : [size * (step - 1), size * (steps - 1), size, size];
  }

  /** PSNR in dB of the state after `step` of `steps` steps against the recorded frame. */
  psnr(mode, steps, step) {
    return step === 0 ? this.manifest.noisePsnr : this.manifest.psnr[mode][steps][step - 1];
  }
}
