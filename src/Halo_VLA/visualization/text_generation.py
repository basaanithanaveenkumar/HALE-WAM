"""Greedy decoding of a reply, and making it readable."""

from __future__ import annotations

import torch

#: tokens that close an assistant turn in the ChatML prompts (the tokenizer's eos is added to them)
END_OF_TURN = "<|im_end|>"


def stop_token_ids(tokenizer) -> set[int]:
    """Ids at which a reply is over: end-of-sequence and the ChatML end of turn."""
    ids = {tokenizer.eos_token_id}
    end = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if end is not None and end != tokenizer.unk_token_id:
        ids.add(end)
    return ids


def readable_answer(text: str) -> str:
    """A reply for display: turn markers removed, the VLA's special tokens spelled out."""
    frames = text.count("<halo_world_video>")
    action = "<halo_action>" in text
    for token in ("<halo_world_video>", "<halo_action>", "<image>", "<state>", END_OF_TURN, "<|endoftext|>"):
        text = text.replace(token, "")
    markers = ([f"[{frames} future frames]"] if frames else []) + (["[action]"] if action else [])
    return " ".join([text.strip(), *markers]).strip()


@torch.no_grad()
def generate_text(model, tokenizer, images, input_ids, attention_mask, states, *, max_new_tokens, device):
    """Greedy auto-regressive generation. Returns the readable reply and the sampled actions."""
    stop_ids = stop_token_ids(tokenizer)
    blocked_ids = []
    for tok in ("<image>", "<state>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != getattr(tokenizer, "unk_token_id", None) and tid >= 0:
            blocked_ids.append(tid)
    original_len = input_ids.size(1)
    latest_hiddens = None  # decoder states at the <halo_action> tokens seen so far

    # 1. Greedy decoding. The extra last pass reads a token appended by the final step.
    for step in range(max_new_tokens + 1):
        logits, action_hiddens, _, _ = model(
            images=images, input_ids=input_ids,
            attention_mask=attention_mask, states=states,
        )
        # 2. Remember the action states before deciding whether to stop: a reply usually ends
        #    with <halo_action> followed directly by end-of-sequence.
        if action_hiddens is not None:
            latest_hiddens = action_hiddens
        if step == max_new_tokens:
            break
        # 3. Most likely next token (mask placeholder tokens & damp repeats cleanly).
        step_logits = logits[:, -1, :].clone()
        for tid in blocked_ids:
            if tid < step_logits.size(-1):
                step_logits[:, tid] = -float("inf")
        if input_ids.size(1) > original_len:
            seen = input_ids[0, original_len:].unique()
            vals = step_logits[0, seen]
            step_logits[0, seen] = torch.where(vals > 0, vals / 1.25, vals * 1.25)
        next_token = step_logits.argmax(dim=-1, keepdim=True)
        if next_token.item() in stop_ids:
            break
        # 4. Append it to the sequence.
        input_ids = torch.cat([input_ids, next_token], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones(1, 1, dtype=torch.long, device=device)],
            dim=1,
        )

    # 5. Sample the actions once, and decode only the new tokens.
    action_preds = model.sample_actions(latest_hiddens) if latest_hiddens is not None else None
    gen_ids = input_ids[0, original_len:].cpu().tolist()
    text = readable_answer(tokenizer.decode(gen_ids, skip_special_tokens=False))
    return text, action_preds
