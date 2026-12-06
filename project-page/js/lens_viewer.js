/** Switches the Hale-NeuralLens iframe between the diagram alone and the diagram with source code. */
export class LensViewer {
  /**
   * @param {HTMLIFrameElement} frame the embedded NeuralLens page
   * @param {HTMLAnchorElement} fullScreen link that opens the same page in its own tab
   * @param {NodeListOf<HTMLButtonElement>} buttons one per view; `data-src` holds the page to show
   */
  constructor(frame, fullScreen, buttons) {
    this.frame = frame;
    this.fullScreen = fullScreen;
    this.buttons = buttons;
    buttons.forEach((button) => button.addEventListener('click', () => this.show(button)));
  }

  /** Show the view of `chosen` and mark it as the pressed button. */
  show(chosen) {
    this.buttons.forEach((button) => button.setAttribute('aria-pressed', String(button === chosen)));
    this.frame.src = chosen.dataset.src;
    this.fullScreen.href = chosen.dataset.src;
  }
}
