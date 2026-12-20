import av
import numpy as np
from mono2vr.bridge import job_from_message
from mono2vr.engine import convert
from mono2vr.job import Job, upscale_size
from mono2vr.mock_render import write_synthetic_video


def test_upscaling_is_opt_in(tmp_path):
    request = dict(path="video.mp4", output_dir=str(tmp_path))
    assert not job_from_message(request, preview=False).upscale_4k
    assert job_from_message(dict(request, upscale_4k=True), preview=True).upscale_4k


def test_fit_4k():
    assert upscale_size(832, 464) == (3840, 2142)
    assert upscale_size(1920, 1080) == (3840, 2160)
    assert upscale_size(1080, 1920) == (2160, 3840)
    assert upscale_size(640, 480) == (2880, 2160)
    for size in [(3840, 2160), (3840, 1600), (2160, 3840), (7680, 4320)]:
        assert upscale_size(*size) == size


def test_upscale_before_half_sbs(tmp_path):
    source = tmp_path / "small.mp4"
    write_synthetic_video(source, [np.zeros((90, 160, 3), dtype=np.uint8)], audio=False)
    for enabled, expected in [(False, (160, 90)), (True, (3840, 2160))]:
        path, = convert(Job(inputs=(source,), output_dir=tmp_path, backend="mock",
                            layout="half_sbs", upscale_4k=enabled))
        assert ("_4K" in path.name) == enabled
        with av.open(str(path)) as video:
            frame = next(video.decode(video=0))
            assert (frame.width, frame.height) == expected
