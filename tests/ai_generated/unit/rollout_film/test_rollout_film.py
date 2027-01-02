import numpy as np
import torch
from PIL import Image

from Navik_VLA.visualization.rollout import EpisodeRecorder, HandPathView, ModelViewFilm, RunLabel
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan

FRAME = np.zeros((224, 224, 3), np.uint8)


class FakeBackend:
    """Twelve expert steps; the single joint takes the commanded value."""

    expert_actions = np.arange(12, dtype=np.float32)[:, None]

    def __init__(self):
        self._data = type("Data", (), {"qpos": np.zeros(1)})()
        self.physics = (None, self._data)

    def reset(self, task, seed):
        self._data.qpos[0] = 0.0
        return "push the bar", len(self.expert_actions)

    def frame(self):
        return FRAME

    def state(self):
        return self._data.qpos.astype(np.float32).copy()

    def step(self, action):
        self._data.qpos[0] = action[0]

    def success(self):
        return True


class FakePolicy:
    def act(self, frames, state, instruction):
        return torch.rand(16, 1).numpy()

    def history_indices(self, t):
        return [t, t, t]


def recorder():
    return EpisodeRecorder(FakeBackend(), FakePolicy(), execute_steps=8, horizon_factor=1.25)


def test_recorder_replans_every_eight_steps_and_repeats_with_the_same_seed():
    first = recorder().record("push", (1, 2), imagine=False)
    second = recorder().record("push", (1, 2), imagine=False)

    assert [r.step for r in first.replans] == [0, 8]
    assert len(first.frames) == len(first.states) == len(first.positions) == 16
    assert first.success and first.instruction == "push the bar"
    np.testing.assert_array_equal(first.states, second.states)


def test_recording_finds_the_active_replan_and_holds_the_last_expert_command():
    episode = recorder().record("push", (1, 2), imagine=False)

    assert episode.replan_at(7).step == 0
    assert episode.replan_at(8).step == 8
    np.testing.assert_array_equal(episode.expert_chunk(10, 4)[:, 0], [10, 11, 11, 11])


def test_hand_movement_is_described_in_words():
    still = np.zeros((16, 3))
    down_and_forward = np.linspace([0, 0, 0], [0.001, 0.03, -0.04], 16)

    assert HandPathView._movement(None, still) == "holds still"
    assert HandPathView._movement(None, down_and_forward) == "moves 5.0 cm down, forward"


def test_model_view_plays_history_and_future_frames_as_video():
    class NoHands:
        def draw(self, panel, replan, step):
            pass

    replan = Replan(0, [FRAME] * 3, [FRAME] * 5, "Executing: push", np.zeros((16, 14)))
    episode = EpisodeRecording("push", "push", True, [FRAME] * 9, [], [], [replan], None)
    film = ModelViewFilm(episode, NoHands(), RunLabel("MuJoCo · ALOHA 2"))

    pictures = list(film.frames(every=2))

    # Four synchronized steps plus the final one, all stepping at the same uniform FPS.
    assert len(pictures) == 4 + 1
    assert all(isinstance(p, Image.Image) and p.size == (1680, 960) for p, _ in pictures)
    durations = [ms for _, ms in pictures[:-1]]
    assert len(set(durations)) == 1


def test_rollout_evaluator_enables_model_view_by_default(tmp_path, monkeypatch):
    from Navik_VLA.evaluation.rollout.rollout_evaluator import RolloutEvaluator

    class StubBackend(FakeBackend):
        task_names = ["push"]
        fps = 15
        display_name = "Stub"
        hands = staticmethod(lambda s: [])

    saved = []
    ev = RolloutEvaluator(StubBackend(), FakePolicy(), tmp_path)
    assert ev.visualize is True
    monkeypatch.setattr(ev, "_save_model_view", lambda task, seed: saved.append((task, seed)))
    ev.evaluate(episodes_per_task=1)
    assert saved == [("push", (RolloutEvaluator.SEED_NAMESPACE, 0, 0))]
