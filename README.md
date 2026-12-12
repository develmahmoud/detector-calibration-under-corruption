# Stable Aggregate Calibration Error, Changing Mechanisms

**Object detectors under synthetic corruption and real adverse weather**

Code, results and paper for a course project in *Artificial Intelligence and Cognitive Systems* by Mahmoud Muhammad Sani (2026).

Object detectors attach a confidence score to every box, and downstream systems act on it. This project studies how that confidence behaves when images are degraded, for three COCO-pretrained detectors with different designs: **YOLO11l**, **RT-DETR-L** and **Faster R-CNN (ResNet-50 FPN)**. The study is inference-only: no detector is trained or fine-tuned.

## Key findings

- **Each detector has a stable direction of miscalibration.** At a score threshold of 0.3, YOLO11l is under-confident, RT-DETR-L mildly over-confident and Faster R-CNN strongly over-confident, already on clean images. Six synthetic corruptions at three severities do not flip these directions, and neither do real fog, night, rain and snow.
- **A flat calibration error can hide two opposing changes.** The confidence gap splits exactly into an over-confidence term and an under-confidence term. Under corruption, correct boxes lose confidence (significant in 17 of 18 detector–corruption pairs) while class-confusion errors become more frequent (16 of 18). On COCO the two largely cancel, so D-ECE stays nearly flat. On real weather (ACDC) they no longer cancel for YOLO11l, whose under-confidence grows.
- **Clean-fitted calibrators transfer, but degrade.** Platt scaling and isotonic regression fitted on clean images remove most of the error on corrupted and real-weather images; their residual error grows by a factor of about 2 to 4.5 at the highest severity.
- **Corruption-mixed calibration helps little.** Fitting calibrators on other corruptions helps RT-DETR-L on unseen synthetic corruptions, but brings no significant gain on real weather.
- **The cost of degradation is mostly missed objects.** At a decision threshold set for 90% precision on clean images, precision stays at 85–94%, but the person miss rate rises sharply (for example 43% → 72% for YOLO11l at severity 5, and 56–87% on ACDC).
- **The conclusions do not depend on the binning.** The signed calibration error is bin-independent by construction; D-ECE changes by at most 0.005 across 5–20 equal-width bins and equal-count bins.

| Detector | Clean mAP | rPC | Clean D-ECE | Clean signed error [95% CI] | ACDC signed error (4 conditions) |
|---|---|---|---|---|---|
| YOLO11l | 53.5 | 65.4% | 0.110 | −0.110 [−0.122, −0.098] | −0.174 to −0.184 |
| RT-DETR-L | 55.0 | 73.3% | 0.094 | +0.060 [+0.051, +0.069] | +0.048 to +0.071 |
| Faster R-CNN | 38.2 | 53.5% | 0.286 | +0.286 [+0.277, +0.296] | +0.243 to +0.321 |

D-ECE and signed error at score threshold 0.3, 10 equal-width bins, IoU 0.5. Intervals: 500 bootstrap resamples of test images.

## Repository structure

```
notebooks/
  full_pipeline.ipynb     Complete study: data, corruptions, detection, all analyses (Sections 1–15)
  acdc_cpu_run.ipynb      Same notebook, preset to run only the ACDC part on a CPU runtime
results/
  metrics/                All result tables (CSV) used in the paper
  preliminary_300_images/ Results of the earlier 300-image pilot run (superseded)
figures/                  All figures (PDF and PNG)
paper/                    LaTeX source of the paper (IEEE conference format) and its figures
```

## Reproducing the results

The notebooks are written for **Google Colab** and store their outputs on Google Drive under `MyDrive/AICS_Project/`.

1. Open `notebooks/full_pipeline.ipynb` in Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Click **Runtime → Run all** and allow access to Google Drive when asked.
   - COCO val2017 is downloaded automatically.
   - Every step saves its output and is skipped on a re-run, so after a disconnect just run all again.
3. For the real-weather part (ACDC):
   - download the detection labels `gt_detection_trainval.zip` (4 MB) from the [ACDC website](https://acdc.vision.ee.ethz.ch) and upload it to `MyDrive/AICS_Project/`;
   - the image archive is downloaded automatically by Section 12.0;
   - on a CPU-only runtime, use `notebooks/acdc_cpu_run.ipynb`, which sets `ACDC_ONLY = True` (reuses the saved COCO results) and `ACDC_SPLITS = ['val']`.
4. Section 14 prints a summary of all key numbers; Section 15 runs the binning sensitivity check.

Approximate run times on free Colab: detection on COCO about 3 hours (T4), analyses about 1–2 hours (CPU), ACDC validation split about 2–3 hours on CPU.

**Main settings:** 1,000 calibration and 1,000 test images from COCO val2017 (seed 42); corruptions `gaussian_noise`, `motion_blur`, `defocus_blur`, `fog`, `contrast`, `jpeg_compression` at severities 1, 3 and 5 (`imagecorruptions` library); boxes kept down to score 0.001; D-ECE at thresholds 0.3 and 0.5 with 10 bins; 500 bootstrap resamples.

## Data

This repository contains **no images or annotations**. COCO val2017 is downloaded from the official COCO site, and ACDC must be obtained from its official website under its own terms of use. Please cite both datasets if you use them.

## Citation

If you use this code or these results, please cite the paper (see `CITATION.cff`):

> M. M. Sani, "Stable Aggregate Calibration Error, Changing Mechanisms: Object Detectors Under Synthetic Corruption and Real Adverse Weather," course project report, Artificial Intelligence and Cognitive Systems, 2026.

## License

Code: MIT License (see `LICENSE`). The datasets, pretrained models and libraries used here keep their own licenses.
