"""Feature front ends: each returns matched pixel coordinates between two grayscale frames.

* ``orb``: ORB keypoints, brute-force Hamming matching, Lowe ratio test.
* ``sift``: SIFT keypoints, brute-force L2 matching, Lowe ratio test.
* ``klt``: Shi-Tomasi corners tracked with pyramidal Lucas-Kanade optical flow and a
  forward-backward consistency check.
"""

from __future__ import annotations

import cv2
import numpy as np


class FrontEnd:
    name = "base"

    def match(self, img0: np.ndarray, img1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return two (N, 2) float32 arrays of corresponding pixels in img0 and img1."""
        raise NotImplementedError


class _DescriptorFrontEnd(FrontEnd):
    def __init__(self, detector, norm: int, ratio: float):
        self.detector = detector
        self.matcher = cv2.BFMatcher(norm)
        self.ratio = ratio
        self._cached_img: np.ndarray | None = None
        self._cached: tuple | None = None

    def _detect(self, img: np.ndarray):
        # Consecutive calls share a frame (img1 of one step is img0 of the next), so the last
        # frame's features are cached. Holding a reference to the array makes the identity
        # check safe.
        if self._cached_img is img and self._cached is not None:
            return self._cached
        kps, desc = self.detector.detectAndCompute(img, None)
        self._cached_img, self._cached = img, (kps, desc)
        return kps, desc

    def match(self, img0, img1):
        k0, d0 = self._detect(img0)
        k1, d1 = self._detect(img1)
        if d0 is None or d1 is None or len(k0) < 2 or len(k1) < 2:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        p0, p1 = [], []
        for pair in self.matcher.knnMatch(d0, d1, k=2):
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                p0.append(k0[pair[0].queryIdx].pt)
                p1.append(k1[pair[0].trainIdx].pt)
        return np.float32(p0).reshape(-1, 2), np.float32(p1).reshape(-1, 2)


class ORBFrontEnd(_DescriptorFrontEnd):
    name = "orb"

    def __init__(self, n_features: int = 2000, ratio: float = 0.75):
        super().__init__(cv2.ORB_create(nfeatures=n_features, fastThreshold=10), cv2.NORM_HAMMING, ratio)


class SIFTFrontEnd(_DescriptorFrontEnd):
    name = "sift"

    def __init__(self, n_features: int = 2000, ratio: float = 0.75):
        super().__init__(cv2.SIFT_create(nfeatures=n_features), cv2.NORM_L2, ratio)


class KLTFrontEnd(FrontEnd):
    name = "klt"

    def __init__(self, max_corners: int = 1500, fb_threshold: float = 1.0):
        self.max_corners = max_corners
        self.fb_threshold = fb_threshold
        self.lk = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def match(self, img0, img1):
        p0 = cv2.goodFeaturesToTrack(img0, self.max_corners, qualityLevel=0.01, minDistance=8, blockSize=7)
        if p0 is None:
            return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(img0, img1, p0, None, **self.lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(img1, img0, p1, None, **self.lk)
        fb = np.linalg.norm(p0 - p0r, axis=2).ravel()
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_threshold)
        return p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]


FRONTENDS = {"orb": ORBFrontEnd, "sift": SIFTFrontEnd, "klt": KLTFrontEnd}


def build(name: str, **kwargs) -> FrontEnd:
    if name not in FRONTENDS:
        raise ValueError(f"unknown front end {name!r}; choose from {sorted(FRONTENDS)}")
    return FRONTENDS[name](**kwargs)
