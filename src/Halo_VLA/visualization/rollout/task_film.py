"""A clean video of the policy performing a task."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image, ImageDraw

from Halo_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Halo_VLA.visualization.rollout.run_label import RunLabel
from Halo_VLA.visualization.rollout.scene_camera import SceneCamera
from Halo_VLA.visualization.showcase import palette as color
from Halo_VLA.visualization.showcase.fonts import get_font

SIZE, GAP, HEADER = 620, 16, 124


class TaskFilm:
    """Large camera views, the instruction, a progress bar and the verdict at the end."""

    def __init__(
        self, recording: EpisodeRecording, camera: SceneCamera, label: RunLabel, fps: int = 15
    ) -> None:
        self.recording, self.camera, self.label, self.fps = recording, camera, label, fps

    def frames(self, every: int = 2) -> Iterator[tuple[Image.Image, int]]:
        """``(picture, milliseconds)`` for every ``every``-th step, at real speed."""
        last = len(self.recording.positions) - 1
        for step in range(0, last, every):
            yield self._picture(step), int(1000 * every / self.fps)
        yield self._picture(last, finished=True), 2500

    def _picture(self, step: int, finished: bool = False) -> Image.Image:
        views = self.camera.views(self.recording.positions[step])
        width = len(views) * SIZE + (len(views) + 1) * GAP
        picture = Image.new("RGB", (width, HEADER + SIZE + 46), color.PAGE)
        draw = ImageDraw.Draw(picture)
        draw.text(
            (GAP, 24),
            "Trained policy in the simulator",
            color.SOFT,
            get_font(17, bold=True),
        )
        draw.text((GAP, 80), f"“{self.recording.instruction}”", color.INK, get_font(23, bold=True))
        self.label.draw(picture, GAP)
        for i, view in enumerate(views):
            picture.paste(Image.fromarray(view), (GAP + i * (SIZE + GAP), HEADER))

        # progress bar and clock
        bar_top, done = HEADER + SIZE + 18, step / (len(self.recording.positions) - 1)
        draw.rounded_rectangle((GAP, bar_top, width - 110, bar_top + 10), 5, color.RULE)
        draw.rounded_rectangle(
            (GAP, bar_top, GAP + max(10, done * (width - 110 - GAP)), bar_top + 10),
            5,
            color.ACTION.strong,
        )
        draw.text((width - 90, bar_top - 6), f"{step / self.fps:.1f} s", color.INK, get_font(18))

        if finished:
            ok = self.recording.success
            fill = color.GREEN.strong if ok else (220, 38, 38)
            middle, bottom = width // 2, HEADER + SIZE - 20
            draw.rounded_rectangle((middle - 150, bottom - 62, middle + 150, bottom), 31, fill)
            draw.text(
                (middle, bottom - 31),
                "TASK COMPLETED" if ok else "TASK FAILED",
                color.WHITE,
                get_font(22, bold=True),
                anchor="mm",
            )
        return picture
