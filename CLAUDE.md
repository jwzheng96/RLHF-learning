# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Purpose

This is a **tutorial repository** (not a runnable framework). Its goal is to teach LLM RLHF end-to-end — from theory, through preference data, reward modeling, PPO/DPO/GRPO, all the way to industrial-scale deployment — by walking through real open-source code (TRL, OpenRLHF, DeepSpeed-Chat, veRL).

Audience: practitioners who already know PyTorch and Transformers basics but are new to alignment / RLHF.

## Repository Layout

- `README.md` — entry point, learning roadmap, full table of contents.
- `docs/NN-topic/MM-section.md` — numbered chapters. Two-level numbering means *chapter / section order is load-bearing*; later sections assume earlier ones.
- `examples/minimal-*/` — minimal end-to-end runnable scripts (SFT, RM, PPO, DPO). Each is self-contained and deliberately small (< 300 LOC). They are pedagogical, not production.
- `assets/` — diagrams and figures referenced from chapters.

## Writing Conventions

When adding or editing tutorial content, follow these rules — they are what give the tutorial its consistency:

1. **Bilingual Chinese-first, English technical terms.** Body prose is Chinese (Simplified). Keep technical terms in English on first mention, then use Chinese consistently (e.g. "Reward Model (奖励模型, RM)"). Math symbols, code, library names stay English.
2. **Code-anchored explanations.** Every algorithm section must cite the actual function in a real framework — TRL (`trl/trainer/*.py`), OpenRLHF (`openrlhf/trainer/*.py`), DeepSpeed-Chat, or veRL — using `path:line` format, with the relevant snippet quoted inline. Never explain an algorithm in the abstract without showing how a real repo implements it.
3. **One concept → one chapter section.** Don't pile multiple algorithms into a single section. PPO, DPO, GRPO, KTO, SimPO, ORPO, IPO each get their own section, even if short.
4. **Math + intuition + code, in that order.** Each algorithm section is structured: (a) problem this solves, (b) loss / update equation with derivation, (c) intuitive picture, (d) minimal pseudo-code, (e) walkthrough of the real implementation.
5. **Mark industry-practice callouts.** Use a blockquote starting with `> 工业实践：` for anything that comes from deployment experience (data scale, hyperparameters that matter, common failure modes, monitoring). Beginners should be able to skim these for "what actually matters."
6. **Every chapter ends with "延伸阅读" (Further Reading).** List papers + the specific code files in open-source repos that implement the chapter's content.

## Source Frameworks Referenced

When writing or updating chapters, prefer code from these repos in this priority order:

1. **TRL** (`huggingface/trl`) — canonical reference for SFT / RM / PPO / DPO / GRPO trainers. Most accessible code.
2. **OpenRLHF** (`OpenRLHF/OpenRLHF`) — Ray + vLLM + ZeRO-3 production-scale PPO/GRPO. Use this for distributed / engineering sections.
3. **DeepSpeed-Chat** (`microsoft/DeepSpeedExamples/applications/DeepSpeed-Chat`) — historical reference for the InstructGPT 3-stage pipeline.
4. **veRL** (`volcengine/verl`) — HybridFlow architecture, used for advanced engineering (separated actor/rollout/critic).

When code references go stale, prefer fixing the line number to a stable symbol (function/class name) rather than dropping the citation.

## Editing Workflow

- Chapters under `docs/` can be edited independently; there are no build steps. Markdown renders directly on GitHub.
- When a new chapter is added, update `README.md`'s table of contents in the same edit.
- Diagrams in `assets/` should be source-controlled as `.svg` or `.drawio` when possible (regeneratable), with rendered `.png` alongside for GitHub preview.
- Code examples in `examples/` should be runnable on a single A100/H100 with a small open model (e.g. `Qwen2.5-0.5B` or `TinyLlama-1.1B`) so readers can actually execute them.

## What Not To Do

- Do not include benchmark numbers without citing the source paper and date.
- Do not vendor large model checkpoints or datasets into the repo.
- Do not duplicate framework documentation — link to it. The tutorial's value is the *path through* the frameworks, not a re-statement of their READMEs.
