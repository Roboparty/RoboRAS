# RoboRAS

Geometric calibration, uncertainty quantification (two-level Godambe sandwich covariance), and sim-to-real (S2R) parameter folding codebase for dual-arm, wheeled-arm, and humanoid platforms.

## Repository Structure

```text
.
├── core/               # Core unified calibration, covariance, PnP, and tag visibility
│   ├── r2s_common.py   # Common data/model loader (ROBORAS_DATA_DIR)
│   ├── nh.py           # Unified calibration solver & two-level noise sandwich covariance
│   ├── s2lib.py        # Stage-2 uncertainty evaluation & holdout scoring
│   ├── pnp_planar.py   # Planar PnP (IPPE + inlier refinement)
│   └── ftvis.py        # Fingertip-tag visibility & self-occlusion filtering
├── piper/              # Dual-arm Piper platform
│   ├── calib/          # Real-robot data collection, dataset prep, calibration & validation
│   └── simbench/       # Synthetic benchmark & fingertip-tag evaluation
├── rpw1/               # Wheeled-arm (RPW1) 213-parameter unified calibration
│   ├── model_p.py      # 213-parameter kinematic/camera/board model
│   ├── fit_p.py        # Weighted MAP & held-out evaluation
│   ├── cov_rpw.py      # Two-level sandwich covariance for RPW1
│   ├── estimators_213/ # Estimator comparison on the 213-parameter model
│   └── s2r_fold/       # Rule-1 nu-marginalised S2R orthogonal equivalent projection
├── rp1/                # Humanoid (RP1) fingertip-tag calibration & S2R folding
│   ├── rp1_ft2.py      # Fingertip-tag visibility filtering & joint calibration
│   └── s2r_fold_rp1_v3.py
├── daily_check/        # Daily accuracy check, UI, and deployment scripts
└── dr_collect/         # Posterior-guided domain randomization sampler (c2_dr.py)
```

## License

Copyright (c) 2026 Zengxiang Huang (黄增祥).  
This repository is released for **non-commercial academic and research use only**. See [`LICENSE`](LICENSE) for details.
