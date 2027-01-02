"""Language loss, perplexity and action error of a checkpoint on EO-Data1.5M."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from loguru import logger

from Navik_VLA.data.datasets.eo_dataset import build_eo_dataloader
from Navik_VLA.evaluation.model_loader import load_model


# Dataset evaluation mode
@torch.no_grad()
def evaluate_dataset(args):
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device)

    # 1. The evaluation data.
    loader = build_eo_dataloader(
        subset=args.subset,
        split="train",       # use "train" if no val split is available
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=config.img_size,
        max_seq_len=args.max_seq_len,
        action_dim=config.action_dim,
        state_dim=config.state_dim,
        shuffle=False,
    )
    logger.info("Eval samples: {}  |  Batches: {}", len(loader.dataset), len(loader))

    total_lang_loss = 0.0
    total_act_loss = 0.0
    total_batches = 0
    t0 = time.time()

    # 2. For each batch: forward pass, language loss and action error.
    for step, batch in enumerate(loader, 1):
        images = batch["images"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        actions = batch["actions"].to(device)
        action_mask = batch["action_mask"].to(device)
        states = batch["states"].to(device)

        logits, action_hiddens, _, _ = model(
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            states=states,
        )

        # Next-token loss over the text; skip the image positions in front of it.
        num_images = (input_ids == config.image_token_id).sum(dim=1).max().item()
        num_patches = config.num_image_tokens_per_image
        num_prepended = num_images * num_patches

        text_logits = logits[:, num_prepended:-1, :]
        target = labels[:, 1:]
        min_len = min(text_logits.size(1), target.size(1))
        text_logits = text_logits[:, :min_len, :]
        target = target[:, :min_len]

        lang_loss = F.cross_entropy(
            text_logits.reshape(-1, text_logits.size(-1)),
            target.reshape(-1),
            ignore_index=-100,
        )

        # Sample actions and compare them with the targets over valid timesteps.
        act_loss = torch.tensor(0.0, device=device)
        # Sample actions from the flow decoder, then compute MSE against targets
        action_preds = model.sample_actions(action_hiddens) if action_hiddens is not None else None
        if action_preds is not None:
            B_a, n_act, chunk, dim = action_preds.shape
            preds_flat = action_preds.view(B_a, n_act * chunk, dim)
            T = min(preds_flat.size(1), actions.size(1))
            preds_flat = preds_flat[:, :T, :]
            targets = actions[:, :T, :]
            mask = action_mask[:, :T].unsqueeze(-1).float()
            if mask.sum() > 0:
                act_loss = ((preds_flat - targets) ** 2 * mask).sum() / mask.sum() / dim

        total_lang_loss += lang_loss.item()
        total_act_loss += act_loss.item()
        total_batches += 1

        if step % args.log_every == 0:
            logger.info(
                "Step {}/{} | lang={:.4f}  act={:.4f}",
                step, len(loader), lang_loss.item(), act_loss.item(),
            )

    # 3. Report the averages. Perplexity is exp(language loss).
    elapsed = time.time() - t0
    avg_lang = total_lang_loss / max(total_batches, 1)
    avg_act = total_act_loss / max(total_batches, 1)
    ppl = torch.exp(torch.tensor(avg_lang)).item()

    logger.info("=" * 60)
    logger.info("Evaluation done in {:.1f}s  ({} batches)", elapsed, total_batches)
    logger.info("  Avg language loss : {:.4f}", avg_lang)
    logger.info("  Perplexity        : {:.2f}", ppl)
    logger.info("  Avg action MSE    : {:.4f}", avg_act)
    logger.info("=" * 60)
