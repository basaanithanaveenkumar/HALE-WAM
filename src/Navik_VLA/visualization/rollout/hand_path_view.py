"""The action chunk shown in the scene: where the commands take each hand, against the expert."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.evaluation.rollout.hand_pose import HandPose
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.panel import Panel
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.rollout.scene_camera import SceneCamera
from Navik_VLA.visualization.showcase import palette as color

WIDTH, HEIGHT = 284, 262  # picture of one hand, pixels
DISTANCE, ELEVATION = 0.42, -35.0  # camera: metres from the hand, degrees looking down
STILL = 0.006  # a shorter move than this (metres) is called holding still
#: world axis, direction word when it grows, direction word when it shrinks
DIRECTIONS = ((0, "right", "left"), (1, "forward", "back"), (2, "up", "down"))


class HandPathView:
    """One close-up per hand: the predicted path (orange) and the expert's (green).

    The camera looks from the operator's side and follows the hand.

    Args:
        recording: the episode being drawn.
        model, data: the simulator's MuJoCo objects.
        hands: joint values to hand poses, for example ``AlohaBackend.hands``.
        fps: simulator steps per second.
    """

    def __init__(
        self,
        recording: EpisodeRecording,
        model,
        data,
        hands: Callable[[np.ndarray], list[HandPose]],
        *,
        fps: int = 15,
    ) -> None:
        self.recording, self.hands = recording, hands
        self.fps = fps
        self._tracks = np.array([[h.position for h in hands(s)] for s in recording.states])
        self._cameras = [mujoco.MjvCamera() for _ in range(self._tracks.shape[1])]
        for camera in self._cameras:
            camera.distance, camera.azimuth, camera.elevation = DISTANCE, 90.0, ELEVATION
        self._scene = SceneCamera(model, data, self._cameras, size=2 * WIDTH)
        self._fovy = np.radians(model.vis.global_.fovy)

    def close(self) -> None:
        self._scene.close()

    def draw(self, panel: Panel, replan: Replan, step: int) -> None:
        """Draw both hands at ``step`` with the path of ``replan``'s chunk."""
        for hand, camera in enumerate(self._cameras):
            # follow the hand smoothly: average of where it is over about a second
            nearby = self._tracks[max(0, step - 8) : step + 9, hand]
            camera.lookat[:] = nearby.mean(axis=0)
        pictures = self._scene.views(self.recording.positions[step])
        plan = [self.hands(command) for command in replan.chunk]
        truth = [
            self.hands(command)
            for command in self.recording.expert_chunk(replan.step, len(replan.chunk))
        ]
        now = min(step - replan.step, len(plan) - 1)

        for hand, (camera, picture) in enumerate(zip(self._cameras, pictures, strict=True)):
            predicted = np.array([poses[hand].position for poses in plan])
            expert = np.array([poses[hand].position for poses in truth])
            x = 18 + hand * (WIDTH + 12)
            panel.text(x, 52, f"{plan[0][hand].name.upper()} HAND", 14, color.INK, bold=True)
            view = Image.fromarray(picture)
            draw = ImageDraw.Draw(view)
            self._path(draw, self._project(camera, expert, view.width), color.GREEN, now)
            self._path(draw, self._project(camera, predicted, view.width), color.ACTION, now)
            cut = (view.height - 2 * HEIGHT) // 2
            view = view.crop((0, cut, view.width, cut + 2 * HEIGHT))
            view = view.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            panel.picture.paste(view, (panel.left + x, panel.top + 72))

            gap = 100 * float(np.linalg.norm(predicted - expert, axis=1).mean())
            panel.text(x, 340, self._movement(predicted), 14, color.INK, bold=True)
            panel.text(x, 360, f"{gap:.1f} cm from the expert on average", 13)
            self._gripper(
                panel,
                x,
                380,
                plan[now][hand].opening,
                plan[-1][hand].opening,
                truth[now][hand].opening,
            )

    def _path(self, draw: ImageDraw.ImageDraw, points: list, signal, now: int) -> None:
        """One continuous path: a dot per command, a ring at the end and a marker for now."""
        draw.line(points, signal.strong, 8)
        for px, py in points:
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), signal.strong)
        ex, ey = points[-1]
        draw.ellipse((ex - 14, ey - 14, ex + 14, ey + 14), None, signal.strong, 4)
        px, py = points[now]
        draw.ellipse((px - 11, py - 11, px + 11, py + 11), signal.strong, color.WHITE, 5)

    def _project(self, camera, points: np.ndarray, size: int) -> list[tuple[float, float]]:
        """World points to pixels of the picture taken by this free camera."""
        azimuth, elevation = np.radians(camera.azimuth), np.radians(camera.elevation)
        forward = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
        right = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        up = np.cross(right, forward)
        offsets = points - (camera.lookat - camera.distance * forward)
        scale = size / 2 / np.tan(self._fovy / 2) / (offsets @ forward)
        return list(
            zip(
                size / 2 + scale * (offsets @ right),
                size / 2 - scale * (offsets @ up),
                strict=True,
            )
        )

    def _movement(self, path: np.ndarray) -> str:
        """The planned move in words, for example ``moves 4.1 cm down, forward``."""
        move = path[-1] - path[0]
        distance = float(np.linalg.norm(move))
        if distance < STILL:
            return "holds still"
        biggest = np.abs(move).max()
        words = [
            grows if move[axis] > 0 else shrinks
            for axis, grows, shrinks in sorted(DIRECTIONS, key=lambda d: -abs(move[d[0]]))
            if abs(move[axis]) > 0.4 * biggest
        ]
        return f"moves {100 * distance:.1f} cm {', '.join(words)}"

    def _gripper(self, panel: Panel, x: int, y: int, now: float, end: float, expert: float) -> None:
        """Bar: how open the gripper is told to be. Green mark: what the expert tells it."""
        change = "closing" if end < now - 0.1 else "opening" if end > now + 0.1 else ""
        panel.text(x, y, "gripper", 13)
        left, top = panel.left + x + 60, panel.top + y + 3
        panel.draw.rounded_rectangle((left, top, left + 110, top + 11), 5, color.RULE)
        panel.draw.rounded_rectangle(
            (left, top, left + max(10, 110 * now), top + 11), 5, color.ACTION.strong
        )
        mark = left + 2 + 106 * expert
        panel.draw.rectangle((mark - 2, top - 4, mark + 2, top + 15), color.GREEN.strong)
        word = change or ("open" if now > 0.5 else "closed")
        panel.text(x + 180, y, word, 13, color.INK, bold=bool(change))
