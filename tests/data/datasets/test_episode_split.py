"""Unit tests for EpisodeSplit from the public interface specification."""

import pytest

from Navik_VLA.data.datasets.episode_split import EpisodeSplit


def test_episode_split_defaults_and_all_split() -> None:
    """Spec 2: default EpisodeSplit('all', 0.0, 0) and any 'all' split include every episode."""
    default_split = EpisodeSplit()
    all_with_val = EpisodeSplit(split="all", val_fraction=0.25, seed=7)
    episode_ids: list[int | str] = [*range(300), *(f"ep_{idx:04d}" for idx in range(300))]
    for ep_id in episode_ids:
        assert default_split.includes(ep_id) is True
        assert default_split.is_validation_episode(ep_id) is False
        assert all_with_val.includes(ep_id) is True


@pytest.mark.parametrize(
    ("split", "val_fraction"),
    [
        ("test", 0.2),
        ("validation", 0.2),
        ("", 0.1),
        ("TRAIN", 0.1),
        ("all", -0.01),
        ("train", -0.5),
        ("all", 1.0),
        ("train", 1.0),
        ("val", 1.0),
        ("val", 1.25),
        ("val", 0.0),
    ],
)
def test_episode_split_invalid_arguments_raise_value_error(
    split: str,
    val_fraction: float,
) -> None:
    """Spec 2: unknown split, val_fraction outside [0.0, 1.0), or ('val', 0.0) raises ValueError."""
    with pytest.raises(ValueError):
        EpisodeSplit(split=split, val_fraction=val_fraction, seed=0)  # type: ignore[arg-type]


def test_train_with_zero_val_fraction_includes_all_episodes() -> None:
    """Spec 2: split='train' with val_fraction=0.0 assigns zero episodes to validation."""
    train_only = EpisodeSplit(split="train", val_fraction=0.0, seed=42)
    for ep_id in range(200):
        assert train_only.is_validation_episode(ep_id) is False
        assert train_only.includes(ep_id) is True


def test_sha256_formatting_key_equivalence_and_calibration() -> None:
    """Spec 2: is_validation_episode hashes f'{seed}:{episode_id}' deterministically via SHA-256."""
    splitter = EpisodeSplit(split="train", val_fraction=0.2, seed=11)
    for idx in range(250):
        res_int = splitter.is_validation_episode(idx)
        res_str = splitter.is_validation_episode(str(idx))
        assert isinstance(res_int, bool) and isinstance(res_str, bool)
        assert res_int == res_str
    # Uniform SHA-256 over 1000 episodes with val_fraction=0.2 yields ~0.20 (within +/-0.05).
    val_count = sum(splitter.is_validation_episode(i) for i in range(1000))
    assert 150 <= val_count <= 250


def test_train_and_val_strictly_disjoint_and_exhaustive_over_600_episodes() -> None:
    """Spec 2: train and val partitions are disjoint and cover all 600 int and str episode IDs."""
    train_split = EpisodeSplit(split="train", val_fraction=0.2, seed=123)
    val_split = EpisodeSplit(split="val", val_fraction=0.2, seed=123)
    all_ids: set[int | str] = {
        *range(300),
        *(f"airbot_episode_{idx:04d}" for idx in range(300)),
    }
    assert len(all_ids) == 600
    train_ids = {ep_id for ep_id in all_ids if train_split.includes(ep_id)}
    val_ids = {ep_id for ep_id in all_ids if val_split.includes(ep_id)}

    assert len(train_ids) > 0 and len(val_ids) > 0
    assert train_ids & val_ids == set()
    assert train_ids | val_ids == all_ids
    for ep_id in all_ids:
        is_val = val_split.is_validation_episode(ep_id)
        assert train_split.is_validation_episode(ep_id) is is_val
        assert (ep_id in val_ids) is is_val
        assert (ep_id in train_ids) is (not is_val)


def test_determinism_across_calls_and_seed_sensitivity() -> None:
    """Spec 2: repeated calls/instances match identically while different seeds reassign IDs."""
    episode_ids = [f"episode_{idx:04d}" for idx in range(600)]
    val_seed_a1 = EpisodeSplit(split="val", val_fraction=0.25, seed=7)
    val_seed_a2 = EpisodeSplit(split="val", val_fraction=0.25, seed=7)
    val_seed_b = EpisodeSplit(split="val", val_fraction=0.25, seed=8)

    assigned_a1 = [ep_id for ep_id in episode_ids if val_seed_a1.includes(ep_id)]
    assigned_a1_repeat = [ep_id for ep_id in episode_ids if val_seed_a1.includes(ep_id)]
    assigned_a2 = [ep_id for ep_id in episode_ids if val_seed_a2.includes(ep_id)]
    assigned_b = [ep_id for ep_id in episode_ids if val_seed_b.includes(ep_id)]

    assert assigned_a1 == assigned_a1_repeat == assigned_a2
    assert set(assigned_a1) != set(assigned_b)
