# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## 5. Engineering Spec

**Apply to all code you write, in addition to the guidelines above.**

1. **Production code:** handle real failures, no demo shortcuts.
2. **SOLID and OOP:** small classes with one job, depend on abstractions.
3. **Modular, packagable code:** importable package, no script-style logic in modules.
4. **One class per file.**
5. **Naming:** clear, conventional names (PEP 8 for Python).
6. **Documentation:** proper docs, with Mermaid diagrams where they help.
7. **Docstrings and comments:** docstrings on public code, comments that explain the why.
8. **Tests:** unit tests and integration tests.
9. **Logging and exceptions:** proper logging (use loguru or the language's standard tool) and explicit exception handling.
10. **Efficiency:** use the right data structures and algorithms where it matters.
11. **Repo structure:** follow a standard production layout (`src/`, `tests/`, `configs/`, `docs/`).
12. **Design patterns:** use them where they fit, not for show.
13. **Configs:** YAML or JSON files with a config loader, where a base file can be referenced and overridden.
14. **Registries:** MMDetection-style registries where swappable components need them.
15. **Licenses:** pick MIT or Apache licensed libraries only.
16. **Readable code, no AI slop:** a human can follow it, with comments that explain the steps one by one.

When this spec conflicts with Simplicity First, keep the logic simple and keep the structure rules (one class per file, registries, tests).

## HALE-WAM project rules

- Push to `main` only when the user explicitly asks.
- Code style: one class per file, SOLID, docstrings, step-by-step `forward` with a shape comment on every line.
- Layers: `nn` never imports `models`, `training`, `dual_system`, `simulation`, or `rl`; `rl` contains only RL algorithms/policies/rewards/pipelines and imports simulation environments from `Halo_VLA.simulation`.
- Use loguru for logging, YAML configs with inheritance (`configs/`), registries for swappable parts, and MIT/Apache libraries only.
- Commands, layout and testing notes: see `.claude/skills/hale-wam-dev/SKILL.md` (and `.agents/skills/hale-wam-dev/SKILL.md` for Antigravity).

## Spec-Driven Development

**Write the spec before the code. If the spec has a hole, ask. Don't guess.**

Before building anything non-trivial (a feature, module, notebook, pipeline or refactor), check that the request answers all five questions:

1. **What is it?** The thing being built, in one or two sentences.
2. **Who is it for?** The user or system that will use it.
3. **What is it not?** The non-goals and out-of-scope items.
4. **What does done look like?** Observable, checkable criteria (tests that pass, outputs produced, numbers reached).
5. **What feature do I want in this?** The specific capabilities it must have.

Rules:
- If any answer is missing or vague, stop and ask for exactly the missing ones, in a single message. Don't ask about the ones already answered.
- Once all five are known, write them as a short spec (in the reply, or in `docs/` for larger work) and get a go-ahead before implementing.
- Turn "what does done look like" into the success criteria for Goal-Driven Execution: write the tests or checks first, then build until they pass.
- Anything in "what is it not" is a hard boundary. If it seems needed, raise it instead of building it.
- Skip this for trivial tasks (a typo, a rename, a one-line fix) and for requests that already state all five.

## Blog post per topic

Every new topic (a feature, a model change, a study or an experiment) gets a blog post, written as part of the work, not afterwards:

- **Where:** on the repository's project page, as a new post in the page's existing theme (same fonts, colours, layout and navigation), linked from the page's index. A repository without a project page gets the post under `docs/blog/`, styled like its nearest sibling project's page.
- **Format:** every post opens with two short sections before any detail: **Why** (the problem, and why it matters, in plain words) and **What** (what was built or changed, and the headline result with its number). The details, figures and limits follow.
- **Reader:** a beginner in deep learning. Build every idea from scratch: a picture or a tiny worked example first, then the definition, then how this project does it. Expand every acronym on first use; no unexplained jargon.
- **Visuals:** clear, attractive figures and short looping animations that make the idea obvious at a glance (diagrams, before/after comparisons, step-by-step builds), each with a caption that says what to notice.
- **Honesty:** real measured numbers against a named baseline; say plainly what failed and what is still open. No hype words.
- Link the post from the pull request that introduces the topic.
