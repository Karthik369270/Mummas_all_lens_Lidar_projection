"""MUMMAS LiDAR 1 (Velodyne VLP-16) <-> Insta360 Pro 2 (six fisheye lenses) calibration and projection.

Two command-line tools:
  mummas-calibrate   board captures of one lens -> LiDAR 1 to lens extrinsic (+ scaled lens file)
  mummas-project     LiDAR on a lens video (`lens`), on a stitched 360 video (`stitched`),
                     plus the per-run timing helpers `lag` and `sync`
"""
__version__ = "1.0.0"
