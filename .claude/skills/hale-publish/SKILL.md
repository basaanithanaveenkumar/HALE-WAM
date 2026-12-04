---
name: hale-publish
description: Update this repository's written material - the technical report (technical_report/), the docs (docs/), the Mermaid diagrams and the blog (docs/blog/). Use after changing the architecture or results, or when asked to write up or refresh the report, docs or blog.
---

# Writing: technical report, docs, blog

| Material | Location | Source of truth |
|---|---|---|
| Technical report | `technical_report/main.tex`, `technical_report/references.bib` | code + recorded experiments |
| Docs | `docs/*.md` | code |
| Architecture diagrams | `docs/architecture.md` (Mermaid) | code |
| Blog | `docs/blog/*.md` | narrative version of the report |

## Rules

- **Never invent numbers.** Tables hold only results you ran and can reproduce with a command
  in the repo. Unrun experiments are listed as not yet measured.
- When the architecture changes, update in this order: code, `docs/architecture.md`, the report's
  method section and figure, then the blog if the story changed.
- Mermaid labels containing brackets, parentheses or `<tokens>` must be quoted.

## Build the report

```bash
cd technical_report && make        # latexmk -pdf main.tex
```

## Blog

One Markdown file per post in `docs/blog/`, named `YYYY-MM-DD-slug.md`. Link new posts from
`docs/blog/README.md`.
