import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from video import (
    _WidthSpec,
    _compute_size,
    _list_image_paths,
    _load_frame_bgr,
    _parse_width,
    main as video_main,
    parse_args,
    write_gif,
    write_mp4,
)


def _frame(h: int = 100, w: int = 200) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


class _TmpDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _populate(self, n: int) -> None:
        for i in range(n):
            (self.dir / f"frame_{i:03d}.jpg").touch()


class TestWriteMp4(_TmpDirCase):
    @patch("video._verify_output_nonempty", return_value=True)
    @patch("cv2.imread")
    @patch("cv2.VideoWriter")
    def test_writes_all_frames_and_uses_correct_fps(self, mock_writer_cls, mock_imread, _verify):
        self._populate(3)
        mock_imread.return_value = _frame(100, 200)
        mock_writer = MagicMock()
        mock_writer_cls.return_value = mock_writer

        out = self.dir / "out.mp4"
        write_mp4(_list_image_paths(self.dir), out, duration=0.5, size=(100, 200))

        self.assertEqual(mock_writer.write.call_count, 3)
        ctor_args = mock_writer_cls.call_args.args
        self.assertEqual(ctor_args[0], str(out))
        self.assertAlmostEqual(ctor_args[2], 2.0)  # fps = 1 / 0.5
        self.assertEqual(ctor_args[3], (200, 100))  # (w, h)
        mock_writer.release.assert_called_once()

    @patch("video._verify_output_nonempty", return_value=False)
    @patch("cv2.imread", return_value=_frame())
    @patch("cv2.VideoWriter")
    def test_exits_when_output_missing(self, _writer_cls, _imread, _verify):
        self._populate(1)
        out = self.dir / "out.mp4"
        with self.assertRaises(SystemExit):
            write_mp4(_list_image_paths(self.dir), out, duration=1.0, size=(100, 200))

    @patch("video._verify_output_nonempty", return_value=True)
    @patch("cv2.imread", return_value=None)
    @patch("cv2.VideoWriter")
    def test_skips_unreadable_frames(self, mock_writer_cls, _imread, _verify):
        self._populate(2)
        mock_writer = MagicMock()
        mock_writer_cls.return_value = mock_writer
        write_mp4(_list_image_paths(self.dir), self.dir / "out.mp4", duration=1.0, size=(100, 200))
        mock_writer.write.assert_not_called()

    @patch("video._verify_output_nonempty", return_value=True)
    @patch("cv2.imread")
    @patch("cv2.VideoWriter")
    def test_end_hold_writes_extra_frames(self, mock_writer_cls, mock_imread, _verify):
        self._populate(3)
        mock_imread.return_value = _frame(100, 200)
        mock_writer = MagicMock()
        mock_writer_cls.return_value = mock_writer

        write_mp4(_list_image_paths(self.dir), self.dir / "out.mp4", duration=1.0, size=(100, 200), end_hold=2.0)

        # 3 normal frames + round(2.0/1.0)=2 extra = 5 total
        self.assertEqual(mock_writer.write.call_count, 5)

    @patch("video._verify_output_nonempty", return_value=True)
    @patch("cv2.imread")
    @patch("cv2.VideoWriter")
    def test_end_hold_zero_writes_no_extra_frames(self, mock_writer_cls, mock_imread, _verify):
        self._populate(2)
        mock_imread.return_value = _frame(100, 200)
        mock_writer = MagicMock()
        mock_writer_cls.return_value = mock_writer

        write_mp4(_list_image_paths(self.dir), self.dir / "out.mp4", duration=1.0, size=(100, 200), end_hold=0.0)

        self.assertEqual(mock_writer.write.call_count, 2)


class TestWriteGif(_TmpDirCase):
    @patch("imageio.v3.imwrite")
    @patch("cv2.imread")
    def test_writes_with_correct_duration_and_loop(self, mock_imread, mock_imwrite):
        self._populate(3)
        mock_imread.return_value = _frame(100, 200)
        out = self.dir / "out.gif"

        write_gif(_list_image_paths(self.dir), out, duration=0.5, size=(100, 200))

        mock_imwrite.assert_called_once()
        args, kwargs = mock_imwrite.call_args
        self.assertEqual(args[0], str(out))
        self.assertEqual(len(args[1]), 3)
        # Frames are RGB-converted (BGR zeros pass through unchanged but the call must happen).
        for frame in args[1]:
            self.assertEqual(frame.shape, (100, 200, 3))
        self.assertEqual(kwargs.get("duration"), [500, 500, 500])
        self.assertEqual(kwargs.get("loop"), 0)

    @patch("imageio.v3.imwrite")
    @patch("cv2.imread", return_value=None)
    def test_exits_when_no_frames_loaded(self, _imread, _imwrite):
        self._populate(2)
        with self.assertRaises(SystemExit):
            write_gif(_list_image_paths(self.dir), self.dir / "out.gif", duration=1.0, size=(100, 200))

    @patch("imageio.v3.imwrite")
    @patch("cv2.imread")
    def test_end_hold_extends_last_frame_duration(self, mock_imread, mock_imwrite):
        self._populate(3)
        mock_imread.return_value = _frame(100, 200)

        write_gif(_list_image_paths(self.dir), self.dir / "out.gif", duration=0.5, size=(100, 200), end_hold=2.0)

        _, kwargs = mock_imwrite.call_args
        durations = kwargs.get("duration")
        self.assertIsInstance(durations, list)
        self.assertEqual(len(durations), 3)
        self.assertEqual(durations[0], 500)    # 0.5s = 500ms
        self.assertEqual(durations[1], 500)
        self.assertEqual(durations[2], 2500)   # 0.5s + 2.0s = 2500ms

    @patch("imageio.v3.imwrite")
    @patch("cv2.imread")
    def test_end_hold_zero_leaves_durations_uniform(self, mock_imread, mock_imwrite):
        self._populate(2)
        mock_imread.return_value = _frame(100, 200)

        write_gif(_list_image_paths(self.dir), self.dir / "out.gif", duration=1.0, size=(100, 200), end_hold=0.0)

        _, kwargs = mock_imwrite.call_args
        durations = kwargs.get("duration")
        self.assertEqual(durations, [1000, 1000])


class TestLoadFrame(_TmpDirCase):
    @patch("cv2.resize")
    @patch("cv2.imread")
    def test_mismatched_size_triggers_resize(self, mock_imread, mock_resize):
        mock_imread.return_value = _frame(50, 50)
        mock_resize.return_value = _frame(100, 200)

        _load_frame_bgr(self.dir / "frame.jpg", size=(100, 200))

        mock_resize.assert_called_once()
        self.assertEqual(mock_resize.call_args.args[1], (200, 100))  # (w, h)

    @patch("cv2.resize")
    @patch("cv2.imread", return_value=_frame(100, 200))
    def test_matched_size_skips_resize(self, _imread, mock_resize):
        _load_frame_bgr(self.dir / "frame.jpg", size=(100, 200))
        mock_resize.assert_not_called()

    @patch("cv2.imread", return_value=None)
    def test_returns_none_when_imread_fails(self, _imread):
        self.assertIsNone(_load_frame_bgr(self.dir / "frame.jpg", size=(100, 200)))


class TestParseWidth(unittest.TestCase):
    def test_pixels(self):
        result = _parse_width("800")
        self.assertEqual(result, _WidthSpec("pixels", 800.0))

    def test_percent(self):
        result = _parse_width("50%")
        self.assertEqual(result, _WidthSpec("percent", 0.5))

    def test_fractional_percent(self):
        result = _parse_width("75.5%")
        self.assertAlmostEqual(result.value, 0.755)
        self.assertEqual(result.mode, "percent")

    def test_invalid_string_raises(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            _parse_width("abc")

    def test_zero_pixels_raises(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            _parse_width("0")

    def test_negative_pixels_raises(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            _parse_width("-100")

    def test_zero_percent_raises(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            _parse_width("0%")


class TestComputeSize(unittest.TestCase):
    def test_none_returns_original(self):
        self.assertEqual(_compute_size(100, 200, None), (100, 200))

    def test_pixels_preserves_aspect_ratio(self):
        # orig 100h x 200w; target width=400 => height=200
        h, w = _compute_size(100, 200, _WidthSpec("pixels", 400.0))
        self.assertEqual(w, 400)
        self.assertEqual(h, 200)

    def test_percent_scales_both_dims(self):
        h, w = _compute_size(100, 200, _WidthSpec("percent", 0.5))
        self.assertEqual(w, 100)
        self.assertEqual(h, 50)

    def test_output_dims_are_even(self):
        # Use a size that would produce an odd dimension without rounding.
        # orig 101h x 201w; 50% -> 100.5w, 50.5h -> both rounded and made even
        h, w = _compute_size(101, 201, _WidthSpec("percent", 0.5))
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)

    def test_even_input_unchanged_by_even_enforcement(self):
        h, w = _compute_size(100, 200, _WidthSpec("pixels", 400.0))
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)


class TestMain(_TmpDirCase):
    def test_empty_input_dir_exits(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", str(self.dir), "--output", "out.mp4", "--format", "mp4"],
        ):
            with self.assertRaises(SystemExit):
                video_main()


class TestParseArgs(unittest.TestCase):
    def test_valid_args(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "out.mp4", "--format", "mp4", "--duration", "0.5"],
        ):
            args = parse_args()
        self.assertEqual(args.input, Path("in/"))
        self.assertEqual(args.output, Path("out.mp4"))
        self.assertEqual(args.format, "mp4")
        self.assertEqual(args.duration, 0.5)

    def test_default_duration(self):
        with patch("sys.argv", ["video.py", "--input", "in/", "--output", "out.gif", "--format", "gif"]):
            args = parse_args()
        self.assertEqual(args.duration, 1.0)

    def test_invalid_format_exits(self):
        with patch("sys.argv", ["video.py", "--input", "in/", "--output", "o", "--format", "avi"]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_negative_duration_exits(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--duration", "-1"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_zero_duration_exits(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--duration", "0"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_end_hold_parsed(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--end-hold", "3.5"],
        ):
            args = parse_args()
        self.assertAlmostEqual(args.end_hold, 3.5)

    def test_end_hold_default_is_zero(self):
        with patch("sys.argv", ["video.py", "--input", "in/", "--output", "o", "--format", "mp4"]):
            args = parse_args()
        self.assertAlmostEqual(args.end_hold, 0.0)

    def test_negative_end_hold_exits(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--end-hold", "-1"],
        ):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_width_pixels_parsed(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--width", "800"],
        ):
            args = parse_args()
        self.assertEqual(args.width, _WidthSpec("pixels", 800.0))

    def test_width_percent_parsed(self):
        with patch(
            "sys.argv",
            ["video.py", "--input", "in/", "--output", "o", "--format", "mp4", "--width", "50%"],
        ):
            args = parse_args()
        self.assertEqual(args.width, _WidthSpec("percent", 0.5))

    def test_width_default_is_none(self):
        with patch("sys.argv", ["video.py", "--input", "in/", "--output", "o", "--format", "mp4"]):
            args = parse_args()
        self.assertIsNone(args.width)


if __name__ == "__main__":
    unittest.main()
