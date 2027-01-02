"""A clean video of the policy performing a task."""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image, ImageDraw

from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.run_label import RunLabel
from Navik_VLA.visualization.rollout.scene_camera import SceneCamera
from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font

SIZE, QUAD_SIZE, GAP, HEADER, ROW_LABEL_H = 620, 460, 16, 124, 34


class TaskFilm:
    """Large camera views, the instruction, a progress bar and the verdict at the end.

    When ``before_recording`` is supplied, renders a 4-quadrant layout with the upper row
    showing Behavior Cloning (before RL PPO) and the bottom row showing After RL PPO.
    """

    def __init__(
        self,
        recording: EpisodeRecording,
        camera: SceneCamera,
        label: RunLabel,
        fps: int = 15,
        before_recording: EpisodeRecording | None = None,
        before_title: str = "BEFORE RL · BEHAVIOR CLONING",
        after_title: str = "AFTER RL · PPO",
        header_title: str | None = None,
        single_title: str | None = None,
        single_badge_fill: tuple[int, int, int] = (37, 99, 235),
    ) -> None:
        self.recording = recording
        self.camera = camera
        self.label = label
        self.fps = fps
        self.before_recording = before_recording
        self.before_title = before_title
        self.after_title = after_title
        self.header_title = header_title
        self.single_title = single_title
        self.single_badge_fill = single_badge_fill

    @staticmethod
    def _fit_font(
        draw: ImageDraw.ImageDraw,
        text: str,
        max_width: int,
        start_size: int,
        min_size: int = 14,
    ):
        for size in range(start_size, min_size - 1, -1):
            font = get_font(size, bold=True)
            bbox = draw.textbbox((0, 0), text, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                return font
        return get_font(min_size, bold=True)

    def frames(self, every: int = 2) -> Iterator[tuple[Image.Image, int]]:
        """``(picture, milliseconds)`` for every ``every``-th step, at real speed."""
        n_rl = len(self.recording.positions)
        n_bc = len(self.before_recording.positions) if self.before_recording is not None else 0
        last = max(n_rl, n_bc) - 1
        for step in range(0, last, every):
            yield self._picture(step), int(1000 * every / self.fps)
        yield self._picture(last, finished=True), 2500

    def _draw_row(
        self,
        picture: Image.Image,
        draw: ImageDraw.ImageDraw,
        rec: EpisodeRecording,
        step: int,
        y_top: int,
        tile_size: int,
        row_title: str | None,
        badge_fill: tuple[int, int, int],
        finished: bool,
    ) -> int:
        clamped = min(step, len(rec.positions) - 1)
        views = self.camera.views(rec.positions[clamped])
        width = len(views) * tile_size + (len(views) + 1) * GAP
        y_img = y_top
        if row_title is not None:
            draw.rounded_rectangle((GAP, y_top, GAP + 360, y_top + 28), 6, badge_fill)
            draw.text((GAP + 12, y_top + 14), row_title, color.WHITE, get_font(14, bold=True), anchor="lm")
            y_img = y_top + ROW_LABEL_H

        for i, view in enumerate(views):
            tile = Image.fromarray(view)
            if tile.size != (tile_size, tile_size):
                tile = tile.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            picture.paste(tile, (GAP + i * (tile_size + GAP), y_img))

        if finished or clamped == len(rec.positions) - 1:
            ok = rec.success
            fill = color.GREEN.strong if ok else (220, 38, 38)
            middle, bottom = width // 2, y_img + tile_size - 16
            draw.rounded_rectangle((middle - 140, bottom - 50, middle + 140, bottom), 25, fill)
            draw.text(
                (middle, bottom - 25),
                "TASK COMPLETED" if ok else "TASK FAILED",
                color.WHITE,
                get_font(19, bold=True),
                anchor="mm",
            )
        return width

    def _picture(self, step: int, finished: bool = False) -> Image.Image:
        n_cols = max(len(self.camera.cameras), 1)
        is_quad = self.before_recording is not None
        has_single_badge = (not is_quad) and (self.single_title is not None)
        tile_size = QUAD_SIZE if is_quad else SIZE
        width = n_cols * tile_size + (n_cols + 1) * GAP
        row_height = (ROW_LABEL_H + tile_size) if (is_quad or has_single_badge) else tile_size
        body_height = (row_height * 2 + GAP) if is_quad else row_height
        total_height = HEADER + body_height + 46

        picture = Image.new("RGB", (width, total_height), color.PAGE)
        draw = ImageDraw.Draw(picture)
        title = self.header_title or (
            "Behavior Cloning vs. After RL PPO" if is_quad else "Trained policy in the simulator"
        )
        draw.text((GAP, 24), title, color.SOFT, get_font(17, bold=True))
        instr_text = f"“{self.recording.instruction}”"
        instr_font = self._fit_font(draw, instr_text, width - 2 * GAP, 22 if is_quad else 23)
        draw.text((GAP, 80), instr_text, color.INK, instr_font)
        self.label.draw(picture, GAP)

        if is_quad and self.before_recording is not None:
            self._draw_row(
                picture, draw, self.before_recording, step, HEADER, tile_size,
                self.before_title, (100, 116, 139), finished,
            )
            self._draw_row(
                picture, draw, self.recording, step, HEADER + row_height + GAP, tile_size,
                self.after_title, (37, 99, 235), finished,
            )
        else:
            self._draw_row(
                picture, draw, self.recording, step, HEADER, tile_size,
                self.single_title if has_single_badge else None, self.single_badge_fill, finished,
            )

        # progress bar and clock
        n_rl = len(self.recording.positions)
        n_bc = len(self.before_recording.positions) if self.before_recording is not None else 0
        last = max(max(n_rl, n_bc) - 1, 1)
        bar_top, done = HEADER + body_height + 18, min(step / last, 1.0)
        draw.rounded_rectangle((GAP, bar_top, width - 110, bar_top + 10), 5, color.RULE)
        draw.rounded_rectangle(
            (GAP, bar_top, GAP + max(10, done * (width - 110 - GAP)), bar_top + 10),
            5,
            color.ACTION.strong,
        )
        draw.text((width - 90, bar_top - 6), f"{step / self.fps:.1f} s", color.INK, get_font(18))
        return picture
