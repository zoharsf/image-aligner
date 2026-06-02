import unittest
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np

from main import align_images, parse_args, white_balance

_N = 15  # must exceed MIN_MATCH_COUNT=10


def _make_keypoints(n: int) -> list:
    return [MagicMock(pt=(float(i * 5), float(i * 5))) for i in range(n)]


def _make_match_pairs(n: int) -> list:
    pairs = []
    for i in range(n):
        m = MagicMock(distance=0.4, queryIdx=i, trainIdx=i)
        nn = MagicMock(distance=1.0)
        pairs.append((m, nn))
    return pairs


def _make_descriptors(n: int) -> np.ndarray:
    return np.random.rand(n, 128).astype(np.float32)


def _blank_images():
    return np.zeros((100, 100, 3), dtype=np.uint8), np.zeros((100, 100, 3), dtype=np.uint8)


class TestAlignImages(unittest.TestCase):
    @patch("cv2.warpPerspective")
    @patch("cv2.findHomography")
    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.SIFT_create")
    def test_success(self, mock_sift_cls, mock_flann_cls, mock_homography, mock_warp):
        keypoints = _make_keypoints(_N)
        mock_sift_cls.return_value.detectAndCompute.return_value = (keypoints, _make_descriptors(_N))
        mock_flann_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (np.eye(3), np.ones(_N, dtype=np.uint8))
        expected = np.ones((100, 100, 3), dtype=np.uint8) * 128
        mock_warp.return_value = expected

        result = align_images(*_blank_images())

        mock_homography.assert_called_once()
        mock_warp.assert_called_once()
        np.testing.assert_array_equal(result, expected)

    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.SIFT_create")
    def test_insufficient_matches_returns_none(self, mock_sift_cls, mock_flann_cls):
        mock_sift_cls.return_value.detectAndCompute.return_value = (_make_keypoints(2), _make_descriptors(2))
        mock_flann_cls.return_value.knnMatch.return_value = []

        ref, target = _blank_images()
        self.assertIsNone(align_images(ref, target))

    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.findHomography")
    @patch("cv2.SIFT_create")
    def test_ransac_failure_returns_none(self, mock_sift_cls, mock_homography, mock_flann_cls):
        keypoints = _make_keypoints(_N)
        mock_sift_cls.return_value.detectAndCompute.return_value = (keypoints, _make_descriptors(_N))
        mock_flann_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (None, None)

        ref, target = _blank_images()
        self.assertIsNone(align_images(ref, target))

    @patch("cv2.SIFT_create")
    def test_no_keypoints_returns_none(self, mock_sift_cls):
        mock_sift_cls.return_value.detectAndCompute.return_value = ([], None)

        ref, target = _blank_images()
        self.assertIsNone(align_images(ref, target))


class TestAlignImagesDetectScale(unittest.TestCase):
    @patch("cv2.warpPerspective")
    @patch("cv2.findHomography")
    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.SIFT_create")
    @patch("cv2.resize")
    def test_detects_on_downscaled_image(self, mock_resize, mock_sift_cls, mock_flann_cls, mock_homography, mock_warp):
        scale = 0.5
        small_gray = np.zeros((50, 50), dtype=np.uint8)
        mock_resize.return_value = small_gray
        keypoints = _make_keypoints(_N)
        mock_sift_cls.return_value.detectAndCompute.return_value = (keypoints, _make_descriptors(_N))
        mock_flann_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (np.eye(3), np.ones(_N, dtype=np.uint8))
        mock_warp.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

        align_images(*_blank_images(), detect_scale=scale)

        # Two resize calls for detection (ref and target), both with the right scale.
        detection_calls = [c for c in mock_resize.call_args_list if c.kwargs.get("fx") == scale]
        self.assertEqual(len(detection_calls), 2)

    @patch("cv2.warpPerspective")
    @patch("cv2.findHomography")
    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.SIFT_create")
    @patch("cv2.resize")
    def test_points_scaled_back_before_homography(self, mock_resize, mock_sift_cls, mock_flann_cls, mock_homography, mock_warp):
        scale = 0.5
        mock_resize.return_value = np.zeros((50, 50), dtype=np.uint8)
        keypoints = _make_keypoints(_N)  # pt[i] = (i*5, i*5)
        mock_sift_cls.return_value.detectAndCompute.return_value = (keypoints, _make_descriptors(_N))
        mock_flann_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (np.eye(3), np.ones(_N, dtype=np.uint8))
        mock_warp.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

        align_images(*_blank_images(), detect_scale=scale)

        src_pts = mock_homography.call_args.args[0]  # shape (N, 1, 2)
        # keypoint 1 has pt=(5, 5); scaled back by 1/0.5=2 => (10, 10)
        self.assertAlmostEqual(src_pts[1][0][0], 10.0)
        self.assertAlmostEqual(src_pts[1][0][1], 10.0)

    @patch("cv2.warpPerspective")
    @patch("cv2.findHomography")
    @patch("cv2.FlannBasedMatcher")
    @patch("cv2.SIFT_create")
    @patch("cv2.resize")
    def test_scale_one_skips_resize(self, mock_resize, mock_sift_cls, mock_flann_cls, mock_homography, mock_warp):
        keypoints = _make_keypoints(_N)
        mock_sift_cls.return_value.detectAndCompute.return_value = (keypoints, _make_descriptors(_N))
        mock_flann_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (np.eye(3), np.ones(_N, dtype=np.uint8))
        mock_warp.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

        align_images(*_blank_images(), detect_scale=1.0)

        detection_calls = [c for c in mock_resize.call_args_list if "fx" in c.kwargs]
        self.assertEqual(len(detection_calls), 0)


class TestAlignImagesORB(unittest.TestCase):
    @patch("cv2.warpPerspective")
    @patch("cv2.findHomography")
    @patch("cv2.BFMatcher")
    @patch("cv2.ORB_create")
    def test_orb_uses_bfmatcher_norm_hamming(self, mock_orb_cls, mock_bf_cls, mock_homography, mock_warp):
        keypoints = _make_keypoints(_N)
        mock_orb_cls.return_value.detectAndCompute.return_value = (
            keypoints,
            np.random.randint(0, 256, (_N, 32), dtype=np.uint8),
        )
        mock_bf_cls.return_value.knnMatch.return_value = _make_match_pairs(_N)
        mock_homography.return_value = (np.eye(3), np.ones(_N, dtype=np.uint8))
        mock_warp.return_value = np.zeros((100, 100, 3), dtype=np.uint8)

        align_images(*_blank_images(), features="orb")

        mock_orb_cls.assert_called_once()
        mock_bf_cls.assert_called_once_with(cv2.NORM_HAMMING)

    @patch("cv2.BFMatcher")
    @patch("cv2.ORB_create")
    def test_orb_insufficient_matches_returns_none(self, mock_orb_cls, mock_bf_cls):
        mock_orb_cls.return_value.detectAndCompute.return_value = (
            _make_keypoints(2),
            np.random.randint(0, 256, (2, 32), dtype=np.uint8),
        )
        mock_bf_cls.return_value.knnMatch.return_value = []

        ref, target = _blank_images()
        self.assertIsNone(align_images(ref, target, features="orb"))


class TestWhiteBalance(unittest.TestCase):
    def test_ab_channels_match_reference_stats(self):
        rng = np.random.default_rng(42)
        ref = rng.integers(50, 200, (64, 64, 3), dtype=np.uint8)
        target = rng.integers(0, 80, (64, 64, 3), dtype=np.uint8)

        result = white_balance(ref, target)

        ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
        tgt_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
        res_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)

        # A and B channels should now match reference mean
        for ch in range(1, 3):
            ref_mean = ref_lab[:, :, ch].mean()
            res_mean = res_lab[:, :, ch].mean()
            self.assertAlmostEqual(res_mean, ref_mean, delta=5.0)

        # L channel must NOT be shifted toward the reference.
        # (Gamut clipping during LAB↔BGR makes an exact equality check unreliable, so
        # we verify that result L is closer to target L than to reference L.)
        res_l = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.float32)[:, :, 0].mean()
        tgt_l = tgt_lab[:, :, 0].mean()
        ref_l = ref_lab[:, :, 0].mean()
        self.assertLess(abs(res_l - tgt_l), abs(res_l - ref_l))

    def test_zero_std_channel_does_not_divide_by_zero(self):
        ref = np.full((10, 10, 3), 128, dtype=np.uint8)
        target = np.zeros((10, 10, 3), dtype=np.uint8)
        # Should not raise even though target std in some channels may be zero.
        result = white_balance(ref, target)
        self.assertEqual(result.shape, target.shape)

    def test_output_shape_matches_input(self):
        ref = np.random.randint(0, 255, (50, 80, 3), dtype=np.uint8)
        target = np.random.randint(0, 255, (50, 80, 3), dtype=np.uint8)
        result = white_balance(ref, target)
        self.assertEqual(result.shape, target.shape)
        self.assertEqual(result.dtype, np.uint8)


class TestParseArgs(unittest.TestCase):
    def test_all_required_args(self):
        with patch("sys.argv", ["main.py", "--reference", "ref.jpg", "--input", "in/", "--output", "out/"]):
            args = parse_args()
        self.assertEqual(args.reference, "ref.jpg")
        self.assertEqual(args.input, "in/")
        self.assertEqual(args.output, "out/")

    def test_missing_required_args_exits(self):
        with patch("sys.argv", ["main.py"]):
            with self.assertRaises(SystemExit):
                parse_args()

    def test_white_balance_flag(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o", "--white-balance"]):
            args = parse_args()
        self.assertTrue(args.white_balance)

    def test_white_balance_default_is_false(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o"]):
            args = parse_args()
        self.assertFalse(args.white_balance)

    def test_detect_scale_parsed(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o", "--detect-scale", "0.3"]):
            args = parse_args()
        self.assertAlmostEqual(args.detect_scale, 0.3)

    def test_detect_scale_default(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o"]):
            args = parse_args()
        self.assertAlmostEqual(args.detect_scale, 0.5)

    def test_features_orb(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o", "--features", "orb"]):
            args = parse_args()
        self.assertEqual(args.features, "orb")

    def test_features_default_is_sift(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o"]):
            args = parse_args()
        self.assertEqual(args.features, "sift")

    def test_invalid_features_exits(self):
        with patch("sys.argv", ["main.py", "--reference", "r", "--input", "i", "--output", "o", "--features", "surf"]):
            with self.assertRaises(SystemExit):
                parse_args()


if __name__ == "__main__":
    unittest.main()
