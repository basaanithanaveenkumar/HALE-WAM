# Project page

Static site, no build step. Published to GitHub Pages by `.github/workflows/pages.yml`
on every push to `main` that touches it.

## Preview

```bash
cp assets/hale_wam_droid.webp assets/hale_wam_banner.png project-page/assets/   # the workflow does this when publishing
python3 -m http.server -d project-page 8000
```

## Contents

| Path | Contents |
|---|---|
| `index.html`, `style.css` | page and red theme |
| `js/` | hero particle flow, MeanFlow toy, loss chart, BibTeX copy (one class per file) |
| `data/droid_losses.json` | per-epoch losses of the two one-episode DROID runs, read from their `train.log` |
