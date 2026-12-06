const SVG = 'http://www.w3.org/2000/svg';

/** The groups of tokens in the sequence, in order, with who reads them. */
const GROUPS = [
  { key: 'image', name: 'image patches', size: 3, color: '#b81d2c', note: 'mean-pooled per frame to give the world model its context' },
  { key: 'state', name: 'state', size: 1, color: '#e2674f', note: 'read by every token after it' },
  { key: 'prompt', name: 'prompt words', size: 3, color: '#4d5873', note: 'the instruction; the language head is not trained on them' },
  { key: 'reply', name: 'reply words', size: 3, color: '#7d89a8', note: 'the language head predicts each of them from the ones before' },
  { key: 'frames', name: 'frame queries ×5', size: 2, color: '#c2456f', note: 'one decoder state per future frame; it conditions the world model' },
  { key: 'action', name: 'action query', size: 1, color: '#e2742a', note: 'its decoder state conditions the flow-matching head' },
];

/** A block-level causal mask: click a row to see what that group of tokens can read. */
export class AttentionExplorer {
  /** @param {HTMLElement} root holds `.attn-map` and `.attn-say` */
  constructor(root) {
    this.map = root.querySelector('.attn-map');
    this.say = root.querySelector('.attn-say');
    this.selected = GROUPS.length - 1;
    this.draw();
    this.describe();
  }

  element(tag, attributes, parent) {
    const node = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    parent.append(node);
    return node;
  }

  draw() {
    const cell = 52;
    const left = 150;
    const top = 8;
    const side = left + GROUPS.length * cell;
    this.map.replaceChildren();
    this.map.setAttribute('viewBox', `0 0 ${side + 4} ${top + GROUPS.length * cell + 6}`);
    GROUPS.forEach((row, r) => {
      const tag = this.element('text', { x: left - 10, y: top + r * cell + cell / 2 + 5, 'text-anchor': 'end', class: 'tag', 'font-size': 14, 'font-weight': r === this.selected ? 700 : 400, fill: r === this.selected ? '#701329' : '#35171a' }, this.map);
      tag.textContent = row.name;
      tag.addEventListener('click', () => this.select(r));
      GROUPS.forEach((column, c) => {
        const reads = c <= r;
        const active = r === this.selected;
        const node = this.element('rect', {
          x: left + c * cell + 2, y: top + r * cell + 2, width: cell - 4, height: cell - 4, rx: 9, class: 'cell',
          fill: reads ? column.color : '#f4e7e4', opacity: reads ? (active ? 1 : 0.28) : 0.55,
          stroke: active && reads ? '#35171a' : 'none', 'stroke-width': 1.5,
        }, this.map);
        node.addEventListener('click', () => this.select(r));
      });
    });
  }

  select(index) {
    this.selected = index;
    this.draw();
    this.describe();
  }

  describe() {
    const row = GROUPS[this.selected];
    const visible = GROUPS.slice(0, this.selected + 1).map((g) => g.name);
    const hidden = GROUPS.slice(this.selected + 1).map((g) => g.name);
    const own = row.size > 1 ? ' (and, inside the group, only the ones before it)' : '';
    this.say.innerHTML = `<b>${row.name}</b> reads ${visible.join(', ')}${own}.` +
      (hidden.length ? ` It cannot see ${hidden.join(', ')}: they come later in the sequence.` : ' It is last, so it sees everything.') +
      `<br><br><b>Why it matters:</b> ${row.note}.`;
  }
}
