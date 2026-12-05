/** Copies the BibTeX entry and reports the outcome on the button. */
export class CitationCopier {
  constructor(button, source, status) {
    this.button = button;
    this.source = source;
    this.status = status;
    button.addEventListener('click', () => this.copy());
  }

  async copy() {
    let message = 'Copied';
    try {
      await navigator.clipboard.writeText(this.source.textContent);
    } catch (error) {
      // Clipboard access can be refused; select the text so it can be copied by hand.
      console.warn('Clipboard write failed', error);
      getSelection().selectAllChildren(this.source);
      message = 'Selected: press Ctrl/⌘ C';
    }
    this.button.textContent = message;
    this.status.textContent = message;
    setTimeout(() => { this.button.textContent = 'Copy BibTeX'; }, 2200);
  }
}
