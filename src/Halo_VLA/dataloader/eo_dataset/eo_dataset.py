"""EO Dataset."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger
from torch.utils.data import Dataset

from Halo_VLA.config.tokens import get_all_custom_tokens, get_token

from .eo_dataset_config import EODatasetConfig

IMAGE_TOKEN = get_token("image_token")


ACTION_TOKEN = get_token("action_token")


STATE_TOKEN = get_token("state_token")


WORLD_VIDEO_TOKEN = get_token("world_video_token")


# Image transforms
def build_image_transform(img_size: int, mean: Tuple, std: Tuple):
    """Build torchvision transforms for images."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


# Main Dataset
class EODataset(Dataset):
    """
    PyTorch Dataset for IPEC-COMMUNITY/EO-Data1.5M.

    Each __getitem__ returns a dict with keys:
        - images        : Tensor [N, 3, H, W]  (N = number of images, 1..max_images)
        - input_ids     : Tensor [seq_len]       tokenised conversation
        - attention_mask : Tensor [seq_len]
        - labels        : Tensor [seq_len]       shifted targets (-100 for ignored)
        - actions       : Tensor [T, action_dim] continuous action chunks
        - action_mask   : Tensor [T]             1 where action is valid
        - states        : Tensor [T, state_dim]  proprioceptive state
        - state_mask    : Tensor [T]
        - num_images    : int                    actual number of images
        - source        : str                    source dataset id
    """

    def __init__(
        self,
        config: Optional[EODatasetConfig] = None,
        hf_dataset=None,
        tokenizer=None,
        **kwargs,
    ):
        super().__init__()
        # Set up in order: tokenizer, image transform, then the data itself.
        self.cfg = config or EODatasetConfig(**kwargs)
        self._setup_tokenizer(tokenizer)
        self._setup_transform()
        self._load_dataset(hf_dataset)

    # init
    def _setup_tokenizer(self, tokenizer):
        """Initialise or configure the tokenizer."""
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            # Use the caller's tokenizer (a pretrained LLM's) or load the default one.
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.tokenizer_name,
                trust_remote_code=True,
            )

        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Register the VLA's special tokens if the tokenizer does not know them.
        special_tokens: Dict[str, str] = {}
        additional_special: List[str] = []
        for tok in get_all_custom_tokens():
            if tok not in self.tokenizer.get_vocab():
                additional_special.append(tok)
        if additional_special:
            special_tokens["additional_special_tokens"] = additional_special
        if special_tokens:
            self.tokenizer.add_special_tokens(special_tokens)

        # Cache the ids, since every sample needs them.
        self.cfg.pad_token_id = self.tokenizer.pad_token_id
        self.cfg.bos_token_id = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.pad_token_id
        )
        self.cfg.eos_token_id = self.tokenizer.eos_token_id
        self.cfg.image_token_id = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        self.cfg.action_token_id = self.tokenizer.convert_tokens_to_ids(ACTION_TOKEN)
        self.cfg.state_token_id = self.tokenizer.convert_tokens_to_ids(STATE_TOKEN)

    def _setup_transform(self):
        self.img_transform = build_image_transform(
            self.cfg.img_size, self.cfg.img_mean, self.cfg.img_std
        )

    def _load_dataset(self, hf_dataset):
        """Load the HuggingFace dataset (or accept a pre-loaded one)."""
        if hf_dataset is not None:
            self.dataset = hf_dataset
            self._build_index()
            return

        # Download from the Hub, or read it from the local cache.
        from datasets import load_dataset

        logger.info(
            "Loading {} / {} [{}] …",
            self.cfg.dataset_name,
            self.cfg.subset,
            self.cfg.split,
        )
        self.dataset = load_dataset(
            self.cfg.dataset_name,
            name=self.cfg.subset,
            split=self.cfg.split,
            streaming=self.cfg.streaming,
            cache_dir=self.cfg.cache_dir,
        )
        # Cut the dataset down early for quick runs.
        if self.cfg.max_samples is not None and self.cfg.max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(self.cfg.max_samples))
            logger.info("Truncated to {} samples (--max_samples)", len(self.dataset))

        logger.info("Dataset loaded: {} samples", len(self.dataset))
        logger.info("Building pair index (splitting multi-turn conversations)...")
        self._build_index()

    def _build_index(self):
        """
        Build a compact cumulative-sum array so we can map a virtual index
        to (sample_idx, pair_idx) without storing a tuple per pair.

        Only reads the lightweight ``conversation`` column - never loads
        images, actions, or states - so it is fast and memory-efficient.
        The stored array has one int32 entry per sample (~125 KB for 31 K
        samples) instead of a list of tuples.
        """
        import numpy as np

        # One sample can hold several question-answer pairs. Count them per sample and keep a
        # running total, so a flat index can be mapped back to (sample, pair).
        n_samples = len(self.dataset)
        counts = np.empty(n_samples, dtype=np.int32)

        for i in range(n_samples):
            conv = self.dataset[i].get("conversation", [])
            n_pairs = 0
            j = 0
            while j < len(conv):
                role = conv[j].get("from", conv[j].get("role", "")).lower()
                if role in ("human", "user") and j + 1 < len(conv):
                    next_role = conv[j + 1].get("from", conv[j + 1].get("role", "")).lower()
                    if next_role not in ("human", "user"):
                        n_pairs += 1
                        j += 2
                        continue
                j += 1
            counts[i] = max(n_pairs, 1)  # at least 1 item per sample

        self._cum_pairs = np.cumsum(counts)          # [n_samples]
        self._total_items = int(self._cum_pairs[-1])

        logger.info(
            "Expanded to {} items ({} samples × avg {:.1f} pairs)",
            self._total_items, n_samples,
            self._total_items / max(n_samples, 1),
        )

    def _virtual_to_real(self, idx: int) -> Tuple[int, int]:
        """Map a flat virtual index -> (sample_idx, pair_idx) via binary search."""
        import numpy as np
        # Binary search for the sample whose running total passes idx.
        sample_idx = int(np.searchsorted(self._cum_pairs, idx, side="right"))
        pair_idx = idx if sample_idx == 0 else idx - int(self._cum_pairs[sample_idx - 1])
        return sample_idx, pair_idx

    # length / get
    def __len__(self) -> int:
        return self._total_items

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample_idx, pair_idx = self._virtual_to_real(idx)
        sample = self.dataset[sample_idx]

        # 1. The frames this question shows, and the frames to predict after them.
        own, future = self._split_images(sample, pair_idx)
        images = self._process_images({"image": own})  # [N, 3, H, W]; one black frame when empty
        future_frames = self._process_images({"image": future}) if future else None  # [P, 3, H, W]

        # Conversation -> token ids (single user-assistant pair)
        input_ids, attention_mask, labels = self._process_conversation(
            sample, pair_idx=pair_idx, max_images=len(own), predicts_frames=future_frames is not None
        )

        # Actions
        actions, action_mask = self._process_actions(sample)
        # A sample stores one action chunk; only the question-answer pair that asks for it may
        # train on it. Other pairs have no <halo_action> token to predict it from.
        if not (input_ids == self.cfg.action_token_id).any():
            actions, action_mask = actions[:0], action_mask[:0]

        # States
        states, state_mask = self._process_states(sample)

        item = {
            "images": images,                 # [N-P, 3, H, W]
            "input_ids": input_ids,           # [seq_len]
            "attention_mask": attention_mask,  # [seq_len]
            "labels": labels,                 # [seq_len]
            "actions": actions,               # [T, action_dim]
            "action_mask": action_mask,        # [T]
            "states": states,                 # [T, state_dim]
            "state_mask": state_mask,          # [T]
            "num_images": images.size(0),
            "pad_token_id": self.cfg.pad_token_id,
        }
        if future_frames is not None:
            item["future_frames"] = future_frames  # [P, 3, H, W]
        return item

    # images
    def _split_images(self, sample: Dict, pair_idx: int) -> Tuple[List, List]:
        """``(the images this question shows, the frames to predict)``, both as raw entries.

        A sample lists its images in the order of the ``<image>`` placeholders of the whole
        conversation, so a question's images start after those of the turns before it. Only
        images that no turn shows can be future frames: the last ``num_predict_frames`` of
        them, and only when there are at least that many.
        """
        raw = sample.get("image")
        if raw is None:
            return [], []
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        turns = sample.get("conversation", [])
        shown = [str(t.get("value", t.get("content", ""))).count(IMAGE_TOKEN) for t in turns]

        pairs = self._pair_conversations(sample)
        pair = pairs[min(pair_idx, len(pairs) - 1)] if pairs else []
        if not pair:
            return [], []
        first = next(i for i, turn in enumerate(turns) if turn is pair[0])
        start = sum(shown[:first])
        count = sum(shown[first : first + len(pair)])
        own = list(raw[start : start + count])[: self.cfg.max_images]

        predict = self.cfg.num_predict_frames
        surplus = len(raw) - sum(shown)
        future = list(raw[-predict:]) if predict > 0 and surplus >= predict else []
        return own, future

    def _process_images(self, sample: Dict) -> torch.Tensor:
        """
        Extract and transform images.

        The `image` field can be:
            - a single PIL Image
            - a list of PIL Images (multi-view / temporal)
            - bytes that can be decoded
        Returns Tensor [N, 3, H, W], padded to max_images with zeros.
        """
        import io

        from PIL import Image

        raw = sample.get("image")
        imgs: List[torch.Tensor] = []

        # 1. A sample without images gets one black frame.
        if raw is None:
            # No image -> return a black placeholder
            return torch.zeros(1, 3, self.cfg.img_size, self.cfg.img_size)

        # 2. Accept a single image or a list.
        if not isinstance(raw, (list, tuple)):
            raw = [raw]

        # 3. Decode every supported format to RGB and apply the transform.
        for item in raw[: self.cfg.max_images]:
            if isinstance(item, Image.Image):
                img = item.convert("RGB")
            elif isinstance(item, bytes):
                img = Image.open(io.BytesIO(item)).convert("RGB")
            elif isinstance(item, dict) and "bytes" in item:
                img = Image.open(io.BytesIO(item["bytes"])).convert("RGB")
            elif isinstance(item, str):
                img = Image.open(item).convert("RGB")
            else:
                # Last resort: treat it as a pixel array.
                try:
                    img = Image.fromarray(np.uint8(item)).convert("RGB")
                except Exception:
                    logger.warning("Skipping unrecognised image format: {}", type(item))
                    continue
            imgs.append(self.img_transform(img))

        if not imgs:
            return torch.zeros(1, 3, self.cfg.img_size, self.cfg.img_size)

        return torch.stack(imgs, dim=0)  # [N, 3, H, W]

    # conversation
    def _pair_conversations(self, sample: Dict) -> List[List[Dict]]:
        """
        Split a multi-turn conversation into individual (user, assistant) pairs.

        Each pair is returned as a list of two dicts so that a single HF sample
        with N user-assistant exchanges produces N independent training items,
        each containing exactly one user question and one assistant response.
        """
        conversation = sample.get("conversation", [])
        pairs: List[List[Dict]] = []
        # Walk the turns and keep each user turn that is followed by a reply.
        i = 0
        while i < len(conversation):
            turn = conversation[i]
            role = turn.get("from", turn.get("role", "human")).lower()
            if role in ("human", "user"):
                if i + 1 < len(conversation):
                    next_turn = conversation[i + 1]
                    next_role = next_turn.get("from", next_turn.get("role", "")).lower()
                    if next_role not in ("human", "user"):
                        pairs.append([turn, next_turn])
                        i += 2
                        continue
                i += 1
            else:
                i += 1
        return pairs if pairs else [[]]

    def _process_conversation(
        self, sample: Dict, pair_idx: int = 0, max_images: Optional[int] = None, predicts_frames: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Build a token sequence for a single (system + user + assistant) triple.

        Args:
            sample:   Raw HF sample dict.
            pair_idx: Which user-assistant pair to use (0-indexed).
            max_images: Input frames available. Surplus ``<image>`` slots are removed.
            predicts_frames: add one ``<halo_world_video>`` token per future frame before the action.

        Returns:
            input_ids      : LongTensor [seq_len]
            attention_mask  : LongTensor [seq_len]
            labels          : LongTensor [seq_len]  (-100 for non-assistant tokens)
        """
        pairs = self._pair_conversations(sample)
        if not pairs or not pairs[0]:
            return self._empty_text()

        pair_idx = min(pair_idx, len(pairs) - 1)
        pair = pairs[pair_idx]
        images_left = max_images

        text_parts: List[str] = []
        role_is_assistant: List[bool] = []

        # 1. System prompt
        from Halo_VLA.config import HaloVLMConfig
        model_cfg = HaloVLMConfig()
        system_msg = f"{self.cfg.system_prefix}{model_cfg.system_prompt}{self.cfg.turn_end}"
        text_parts.append(system_msg)
        role_is_assistant.append(False)

        # 2. One user turn + one assistant turn
        for turn in pair:
            role = turn.get("from", turn.get("role", "human")).lower()
            value = turn.get("value", turn.get("content", ""))
            # Keep only as many image slots as there are frames, counted across both turns.
            if images_left is not None:
                value, images_left = self._limit_image_slots(value, images_left)
            # EO-Data marks action turns as "<action>" (and tags the question "<vla>").
            value = value.replace("<vla>", "")
            if role not in ("human", "user"):
                value = value.replace("<action>", ACTION_TOKEN)
            if role in ("human", "user"):
                text_parts.append(f"{self.cfg.human_prefix}{value}{self.cfg.turn_end}")
                role_is_assistant.append(False)
            else:
                # Inject one <halo_world_video> token per predicted future frame before
                # <halo_action> so each frame gets its own transformer hidden state for
                # DiT conditioning.
                if predicts_frames and ACTION_TOKEN in value and WORLD_VIDEO_TOKEN not in value:
                    wv_tokens = WORLD_VIDEO_TOKEN * self.cfg.num_predict_frames
                    value = value.replace(ACTION_TOKEN, f"{wv_tokens}{ACTION_TOKEN}", 1)
                text_parts.append(f"{self.cfg.assistant_prefix}{value}{self.cfg.turn_end}")
                role_is_assistant.append(True)

        full_text = "".join(text_parts)

        # Tokenise - no padding here; collate pads to per-batch max
        encoding = self.tokenizer(
            full_text,
            max_length=self.cfg.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)             # [seq_len]
        attention_mask = encoding["attention_mask"].squeeze(0)    # [seq_len]

        # Build labels: mask out human turns (set to -100 so loss ignores them)
        labels = input_ids.clone()
        # Simple heuristic: tokenise each turn individually to find boundaries
        labels = self._mask_human_turns(
            full_text, text_parts, role_is_assistant, labels
        )
        # Also mask padding
        labels[attention_mask == 0] = -100

        return input_ids, attention_mask, labels

    @staticmethod
    def _limit_image_slots(text: str, allowed: int) -> Tuple[str, int]:
        """Keep the first ``allowed`` image placeholders of ``text`` and drop the rest.

        Returns:
            The new text and how many placeholders may still be used by later turns.
        """
        pieces = text.split(IMAGE_TOKEN)
        found = len(pieces) - 1
        kept = min(found, allowed)
        # Re-join with a placeholder after each of the first ``kept`` pieces only.
        limited = IMAGE_TOKEN.join(pieces[: kept + 1]) + "".join(pieces[kept + 1 :])
        return limited, allowed - kept

    def _mask_human_turns(
        self,
        full_text: str,
        text_parts: List[str],
        role_is_assistant: List[bool],
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Set labels to -100 for tokens corresponding to human turns."""
        cursor = 0
        for part, is_assistant in zip(text_parts, role_is_assistant):
            start_char = full_text.find(part, cursor)
            if start_char == -1:
                continue
            end_char = start_char + len(part)

            if not is_assistant:
                # Find token offsets for this span
                prefix = full_text[:end_char]
                prefix_ids = self.tokenizer(
                    prefix,
                    max_length=self.cfg.max_seq_len,
                    truncation=True,
                    add_special_tokens=False,
                )["input_ids"]
                start_prefix = full_text[:start_char]
                start_ids = self.tokenizer(
                    start_prefix,
                    max_length=self.cfg.max_seq_len,
                    truncation=True,
                    add_special_tokens=False,
                )["input_ids"]
                tok_start = len(start_ids)
                tok_end = len(prefix_ids)
                if tok_end <= self.cfg.max_seq_len:
                    labels[tok_start:tok_end] = -100

            cursor = end_char
        return labels

    def _empty_text(self):
        """Return minimal empty tensors when no conversation is present."""
        ids = torch.full((1,), self.cfg.pad_token_id, dtype=torch.long)
        mask = torch.zeros(1, dtype=torch.long)
        labels = torch.full((1,), -100, dtype=torch.long)
        return ids, mask, labels

    # actions
    def _process_actions(
        self, sample: Dict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process robot action chunks - no zero-padding, original sizes.

        EO-Data format:
            action       : [num_chunks, steps_per_chunk, action_dim]
                           e.g. (1, 16, 32) - may also be 1-D or 2-D
            action_is_pad: optional mask indicating padded steps

        Returns:
            actions     : FloatTensor [T, action_dim]  (actual timesteps)
            action_mask : LongTensor  [T]              (1 = valid)
        """
        raw = sample.get("action")

        if raw is None:
            return torch.zeros(0, self.cfg.action_dim), torch.zeros(0, dtype=torch.long)

        # 1. Convert to a float array; missing or empty data gives an empty tensor.
        arr = self._to_numpy(raw)
        if arr is None or arr.size == 0:
            return torch.zeros(0, self.cfg.action_dim), torch.zeros(0, dtype=torch.long)

        # 2. Flatten chunks to [timesteps, dim].
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

        # 3. Keep at most action_dim values per step; every step starts out valid.
        D = min(arr.shape[1], self.cfg.action_dim)
        actions = torch.tensor(arr[:, :D], dtype=torch.float32)    # [T, D]
        action_mask = torch.ones(actions.shape[0], dtype=torch.long)

        # 4. Mark padded steps as invalid if the dataset says so.
        pad_flag = sample.get("action_is_pad")
        if pad_flag is not None:
            pad_arr = self._to_numpy(pad_flag)
            if pad_arr is not None:
                pad_arr = pad_arr.flatten()[: actions.shape[0]]
                for i, p in enumerate(pad_arr):
                    if p:
                        action_mask[i] = 0

        return actions, action_mask

    # states
    def _process_states(
        self, sample: Dict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process robot proprioceptive state - no zero-padding, original sizes.

        Returns:
            states     : FloatTensor [T, state_dim]  (actual timesteps)
            state_mask : LongTensor  [T]
        """
        raw = sample.get("state")

        if raw is None:
            return torch.zeros(0, self.cfg.state_dim), torch.zeros(0, dtype=torch.long)

        # 1. Convert to a float array.
        arr = self._to_numpy(raw)
        if arr is None or arr.size == 0:
            return torch.zeros(0, self.cfg.state_dim), torch.zeros(0, dtype=torch.long)

        # 2. Make it [timesteps, dim] and keep at most state_dim values.
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])

        D = min(arr.shape[1], self.cfg.state_dim)
        states = torch.tensor(arr[:, :D], dtype=torch.float32)
        state_mask = torch.ones(states.shape[0], dtype=torch.long)

        return states, state_mask

    # utils
    @staticmethod
    def _to_numpy(raw) -> Optional[np.ndarray]:
        """Convert various action/state representations to numpy."""
        if isinstance(raw, np.ndarray):
            return raw.astype(np.float32)
        if isinstance(raw, torch.Tensor):
            return raw.numpy().astype(np.float32)
        if isinstance(raw, (list, tuple)):
            try:
                return np.array(raw, dtype=np.float32)
            except (ValueError, TypeError):
                return None
        return None
