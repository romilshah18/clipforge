from pathlib import Path

from clipforge.reframe import CropTrack, crop_filter, ema
from clipforge.render import ffmpeg_cmd


def test_ema_smooths():
    out = ema([0.0, 1.0, 1.0], alpha=0.5)
    assert out == [0.0, 0.5, 0.75]


def test_crop_filter_stays_in_frame():
    track = CropTrack(times=[0, 1, 2], centers=[0.0, 0.5, 1.0], src_w=1920, src_h=1080)
    vf = crop_filter(track, 1080, 1920)
    assert vf.startswith("crop=608:1080:")
    assert "scale=1080:1920" in vf
    assert "-" not in vf.split("'")[1].split(",")[0]  # first x is clamped to 0, not negative


def test_ffmpeg_cmd_includes_subtitles_and_seek():
    cmd = ffmpeg_cmd(
        Path("in.mp4"), Path("out.mp4"), 5, 35, "crop=1:1:0:0", Path("a.ass"), crf=20, preset="fast"
    )
    assert cmd[cmd.index("-ss") + 1] == "5.000"
    assert "subtitles='a.ass'" in cmd[cmd.index("-vf") + 1]
