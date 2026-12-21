"""Chat with a checkpoint: type a question about the given images."""

from __future__ import annotations

import time

import torch

from Halo_VLA.core.prompts import get_prompt_template
from Halo_VLA.evaluation.generation import generate
from Halo_VLA.evaluation.model_loader import load_model
from Halo_VLA.evaluation.preprocessing import get_tokenizer, preprocess_image


# Interactive mode
def interactive(args):
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device)
    tokenizer = get_tokenizer(max_seq_len=args.max_seq_len)

    # 1. Load the images, or use a blank one.
    img_paths = args.image or []
    if img_paths:
        imgs = [preprocess_image(p, config.img_size) for p in img_paths]
        images = torch.stack([img.squeeze(0) for img in imgs], dim=0).unsqueeze(0).to(device)
        # [1, N_img, 3, H, W]
    else:
        images = torch.zeros(1, 1, 3, config.img_size, config.img_size, device=device)

    N_img = images.size(1)

    # 2. Zero robot state.
    states = torch.zeros(1, 1, config.state_dim, device=device)

    # 3. Conversation template.
    prompt_tpl = get_prompt_template(
        getattr(config, "prompt_template", "auto"),
        llm_backbone=getattr(config, "llm_backbone", None),
    )

    # Interactive REPL: the banner and the replies are the command's output, so they go to stdout.
    print("\n=== Halo-VLA Interactive Inference ===")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Images     : {len(img_paths)}")
    print(f"  Device     : {device}")
    print("  Type 'quit' or 'exit' to stop.\n")

    # 4. Read a question, generate a reply, repeat.
    while True:
        try:
            user_input = input("User > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() in ("quit", "exit", "q"):
            break
        if not user_input:
            continue

        # a. Build the prompt using the selected LLaMA-Factory template and leave assistant open.
        image_tags = " ".join(["<image>"] * N_img)
        prompt = prompt_tpl.build_generation_prompt(
            system_prompt=config.system_prompt,
            user_body=f"{image_tags} <state> {user_input}",
        )

        encoding = tokenizer(
            prompt,
            max_length=args.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        # b. Generate and show the reply.
        t0 = time.time()
        gen_ids, action_preds = generate(
            model=model,
            tokenizer=tokenizer,
            images=images,
            input_ids=input_ids,
            attention_mask=attention_mask,
            states=states,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        elapsed = time.time() - t0

        response = tokenizer.decode(gen_ids, skip_special_tokens=True)
        print(f"Assistant > {response}")
        print(f"  [{len(gen_ids)} tokens, {elapsed:.2f}s]")

        if action_preds is not None:
            print(f"  Action predictions shape: {action_preds.shape}")
            print(f"  Action[0]: {action_preds[0, 0].cpu().numpy()}")

        print()
