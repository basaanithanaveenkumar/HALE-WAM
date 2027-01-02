# Mixture of Transformers (MoT)

An alternative to the single causal decoder. It is **off by default**.

```bash
hale-wam-train --config configs/examples/mot.yaml
# or on any run:
hale-wam-train --config configs/droid/droid_one_episode.yaml --model_option use_mot=true
```

## Choosing the decoder

| Decoder | Config |
|---|---|
| single causal transformer | `model.llm.choice: navik_decoder` |
| Mixture of Transformers | `model.llm.choice: navik_mot` |
| pretrained LLM | `model.llm.choice: <name>` |

Because `model.llm.choice` picks one decoder, `navik_decoder` / `navik_mot` vs a pretrained LLM are
mutually exclusive. Both `navik_decoder` and `navik_mot` read layer, head, positional encoding,
and MoE settings from `model.llm.navik_decoder`.

## Idea

Frames, words and state, the future-frame queries and the action query are different kinds of
token. A single decoder gives them all the same weights. MoT gives each kind its own
transformer (an *expert*) and lets the experts talk through one shared attention.

```mermaid
flowchart LR
    S["sequence: image patches, state, text, frame queries, action query"] --> A{"expert of each token"}
    A --> C["context expert<br/>norms, Q K V, FFN"]
    A --> W["world expert<br/>norms, Q K V, FFN"]
    A --> X["action expert<br/>norms, Q K V, FFN"]
    C & W & X --> J["one causal attention over the whole sequence"]
    J --> C2["context states -> language head"]
    J --> W2["frame-query states -> frame predictor"]
    J --> X2["action-query state -> action head"]
```

## The algorithm

For a sequence `x [B, S, D]`:

1. **Assign** (`expert_assignment.py`): `owner[b, s]` is `world` for `<halo_world_video>`,
   `action` for `<halo_action>`, `context` for everything else.
2. For every layer (`mot_block.py`):
   1. each expert normalises its tokens with its own LayerNorm;
   2. each expert projects its tokens to queries, keys and values with its own weights;
   3. **one** causal attention runs over all tokens (`mot_joint_attention.py`), so the action
      query reads the video, the words, the state and the frame queries before it;
   4. each expert applies its own output projection; add the residual;
   5. each expert normalises again and runs its own feed-forward net; add the residual.
3. Each expert applies its final LayerNorm.

`per_expert.py` is the routing step all of these share: pick an expert's tokens, run its
module on them, put the results back in place. Tokens never move, so the heads read the same
positions as with the single decoder.

## Checks

* With identical weights in all three experts, MoT reproduces the single decoder exactly.
* It is causal, and a sample's outputs do not depend on the rest of the batch.
* The three experts triple the decoder's parameters.

MoT has not been compared with the single decoder on any benchmark.
