import av
import numpy as np
import torch

from Navik_VLA.data.datasets.droid_dataset.frame_store import FrameStore
from Navik_VLA.data.datasets.eo_dataset import build_image_transform

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def write_video(path, count=4, size=64):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=15)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        for i in range(count):
            image = np.full((size, size, 3), 40 * (i + 1), np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_matches_the_existing_image_transform(tmp_path):
    video = tmp_path / "cam" / "episode_000000.mp4"
    video.parent.mkdir()
    write_video(video)
    transform = build_image_transform(32, MEAN, STD)
    with av.open(str(video)) as container:
        expected = torch.stack(
            [transform(f.to_image().convert("RGB")) for f in container.decode(video=0)]
        )

    store = FrameStore(tmp_path / "cache", 32, MEAN, STD)
    got = store.get(video, [0, 2, 99])  # past the end repeats the last frame

    torch.testing.assert_close(got, expected[[0, 2, 3]])
    assert len(list((tmp_path / "cache").rglob("*.npy"))) == 1
