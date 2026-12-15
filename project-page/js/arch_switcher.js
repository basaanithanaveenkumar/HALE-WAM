/** Switches the interactive HALE-WAM architecture diagram card between variants. */
export class ArchSwitcher {
  /**
   * @param {HTMLImageElement} image the preview animated WebP inside `#model`
   * @param {HTMLAnchorElement} link full-size link wrapping the image
   * @param {HTMLElement} caption figcaption updated with honest architecture notes
   * @param {NodeListOf<HTMLButtonElement>} buttons one tab button per architecture variant
   */
  constructor(image, link, caption, buttons) {
    this.image = image;
    this.link = link;
    this.caption = caption;
    this.buttons = buttons;
    buttons.forEach((button) => button.addEventListener('click', () => this.show(button)));
  }

  /** Activate `chosen` and swap the diagram image, full-size link, and caption. */
  show(chosen) {
    this.buttons.forEach((button) => button.setAttribute('aria-pressed', String(button === chosen)));
    const src = chosen.dataset.archSrc;
    const alt = chosen.dataset.archAlt;
    const cap = chosen.dataset.archCaption;
    if (src) {
      this.image.src = src;
      this.link.href = src;
    }
    if (alt) this.image.alt = alt;
    if (cap) this.caption.textContent = cap;
  }
}
