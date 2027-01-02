# Dreaming language: text in, the next words and pictures out

HALE-WAM can be trained on plain text (TinyStories by default) with no real images.

* The text goes in as **ordinary tokens**, with a normal next-token loss, like any LLM.
* The **MeanFlow world model** predicts the next chunks of the text as **pictures**: the words
  typed in black on a white background. This is how a text-only dataset gets frames to predict.

```mermaid
flowchart LR
    T[text] --> W[LanguageWindowGenerator<br/>8-word chunks, windows of 8+5]
    W --> P[LanguagePromptBuilder<br/>blank image, context text, 5 slots, next words]
    W --> R[TextFrameRenderer<br/>next 5 chunks typed on white]
    P --> M[NavikVLM decoder]
    M -->|next-token loss| L[words]
    M -->|slot states| D[DiT, MeanFlow]
    R -->|target| D
```

## One training item

```
<image>  context words (8 chunks)  <halo_world_video> x5  the next 5 chunks of words <eos>
```

| Key | Content | Trained by |
|---|---|---|
| `images` `[1,3,224,224]` | one blank white picture ("no image") | input only |
| `future_frames` `[5,3,224,224]` | the next 5 chunks typed on white | MeanFlow loss |
| `labels` | every text token (the placeholders are left out) | next-token loss |

The `<halo_world_video>` slots come after the context and before the next words. The decoder
is causal, so the slots see only the context: the world model must dream the pictures from it,
not copy them from the answer. There are no actions or states, so the flow head is skipped
(`act = 0` in the log).

## Two ways to read the data

| | `LanguageDataset` | `StreamingLanguageDataset` |
|---|---|---|
| Config | `streaming: false` | `streaming: true` |
| Reads | `max_samples` texts into memory | texts as they arrive from the Hub |
| `max_samples` means | texts | windows per epoch (required) |
| Validation split | yes | no (needs a map-style dataset) |

Both use `LanguageWindowGenerator` and `LanguageSampleBuilder`, so they give the same samples.
A stream restarts every epoch, so it repeats the first `max_samples` windows. DDP ranks and
loader workers each take every n-th window.

## Run it

```bash
hale-wam-train --config configs/smoke/language_dream_smoke.yaml      # CPU smoke test
hale-wam-train --config configs/smoke/language_dream.yaml            # a real run
hale-wam-train --config configs/smoke/language_dream_streaming.yaml  # on a stream

# dream a continuation from a checkpoint: prints the words, saves the pictures
hale-wam-dream --checkpoint checkpoints/navik_vla_epoch5.pt \
    --text "One day, a little girl named Lily found a needle in her room." --output dream.png
```

Settings are under `data.language` in the YAML, or the `--language_*` flags: `dataset_name` (any
Hugging Face text dataset), `text_column`, `split`, `streaming`, `words_per_frame` (8),
`context_chunks` (8). The number of dreamed chunks is `model.world_model.num_predict_frames`
(at least 5). A text shorter than `context_chunks + 5` chunks gives no window.

## Code

`src/Navik_VLA/dataloader/language_dataset/`: `LanguageWindowGenerator`,
`LanguagePromptBuilder`, `LanguageSampleBuilder`, `TextFrameRenderer`, `LanguageDataset`,
`StreamingLanguageDataset`, `build_language_dataloader`. `inference/language_dreamer.py` and
`cli/dream.py` do the dreaming. Pictures use Pillow's built-in scalable font (Pillow 10.1+).
