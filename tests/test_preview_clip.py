from engine.preview_clip import ffmpeg_trim_args


def test_ffmpeg_trim_args_stream_copies_the_given_range():
    args = ffmpeg_trim_args("RECORDINGS/A.m4a", start=12.0, end=15.5, out_path="/tmp/preview.m4a")
    assert args[0] == "ffmpeg"
    assert "-ss" in args and "12.0" in args
    assert "-to" in args and "15.5" in args
    assert "-c" in args and "copy" in args
    assert args[-1] == "/tmp/preview.m4a"
