# LFM3-1.7B with LoRA & universal special tokens

## Why

Swapping in modern pretrained LLMs previously broke discrete `<act_k>` action tokens because `FIRST_ACTION_TOKEN_ID` assumed the 49,156-token Cosmo2 vocabulary.

## What

- Registered `lfm3-1.7b-base` (`LiquidAI/LFM3-1.7B-Base`) and `lfm3-1.7b` (`LiquidAI/LFM3-1.7B`) with `LFM3_TARGETS` LoRA adapters and made `lfm3-1.7b-base` the default in `configs/base.yaml`.
- Added `register_universal_special_tokens` (`src/Navik_VLA/config/tokens.py`) and `ActionTokenVocab.for_tokenizer` so structural VLA tokens and discrete `<act_k>` tokens register cleanly on any tokenizer before LoRA resizing.
