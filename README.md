# Bee Tracking Project: detection and tracking of bees in infrared hive videos

**Course:** UE Vision, IMT Mines Alès, academic year 2026–2027 (Professor Baptiste Magnier, PhD student Sebora Memolla)

**Group:** Anderson Stick Barrera Tovar · Juan David Parra Patiño · Sebastián Sánchez Mesa

**Objective.** Build and evaluate a computer-vision pipeline that tracks individual bees in infrared hive videos, in three stages: image preprocessing, object detection and multi-object tracking. Each stage is evaluated to measure its contribution to the final result.

The whole pipeline is in one notebook, [`notebooks/Vision_Project.ipynb`](notebooks/Vision_Project.ipynb), saved with all its outputs. It was run on Google Colab, with the data on Google Drive.

**Report:** [VISION_Project.pdf](report/VISION_Project_Sanchez_Barrera_Patiño.pdf)

---

## Pipeline and decisions

```text
Infrared images (1,290 annotated)  ──►  1. Preprocessing  ──►  2. Detection  ──►  3. Tracking  ──►  MOT files, videos, metrics
                                         21 YOLOv8n runs        YOLOv8n vs          DeepSORT vs
                                         → original images      Faster R-CNN        ByteTrack
                                                                 → Faster R-CNN      → ByteTrack
```

Dataset: `bee_dataset_tiled` (985 tiles, YOLO boxes) and `continuous_bee_dataset` (305 consecutive frames, four-point boxes converted to their enclosing box). One random split (seed 42) is used by every experiment: **902 / 194 / 194** images (train / validation / test). The validation set is used for every choice; the test set only for the final evaluation of the selected detector.

### 1. Preprocessing → original images (no filter)

The same detector (YOLOv8n, COCO weights, 10 epochs, 640 px) was trained on the original images, on 19 filtered versions of the dataset and once with intensive data augmentation: **21 runs** in total.

- mAP@50–95 ranges from 0.2433 (Canny edges) to 0.5582 (thermal colour map); the original images reach **0.5442** (rank 7 of 21).
- The **seven best runs lie within 0.014** of each other, which is within the run-to-run variability of a single 10-epoch training: no filter gives a consistent improvement.
- Aggressive filters clearly degrade detection (Canny, Otsu binarisation, morphological gradient, FFT high-pass); the augmentation run scored 0.5030.

**Decision:** keep the original images (same performance as the best filters, no preprocessing cost).

### 2. Detection → Faster R-CNN

YOLOv8n vs Faster R-CNN ResNet-50 FPN (both COCO pre-trained, 10 epochs, original images), evaluated with the **same split, the same ground truth and the same evaluation code** (COCO mAP; precision / recall / F1 at score ≥ 0.25, IoU ≥ 0.5).

| Validation set (194 images, 6,233 bees) | YOLOv8n | Faster R-CNN |
|---|---|---|
| mAP@50 | 0.9248 | **0.9294** |
| mAP@50–95 | 0.5395 | **0.6276** |
| Precision | 0.9100 | **0.9108** |
| Recall | 0.8829 | **0.9219** |
| F1 | 0.8963 | **0.9163** |
| Missed bees (FN) | 730 | **487** |

- Faster R-CNN is better on every accuracy metric, with the largest gap in mAP@50–95 (localisation quality) and in recall, which matters most for tracking.
- **Test set** (selected detector only, 194 images, 6,040 bees): mAP@50 0.929, **mAP@50–95 0.6277**, precision 0.9166, **recall 0.9205**, F1 0.9186, practically identical to validation.
- Cost: YOLOv8n is about 5 times faster on a T4 GPU (≈ 20 vs ≈ 104 ms per image, as stated in the notebook for the run of 22/11).

**Decision:** Faster R-CNN, for its higher recall and better localisation.

### 3. Tracking → ByteTrack

DeepSORT (`deep-sort-realtime`) vs ByteTrack (Ultralytics `BYTETracker`), fed with **the same Faster R-CNN detections**, on `best_video.mp4` (1,788 frames, 30 FPS, 1920 × 1200 px, about 180 bees per frame). Both are exported in MOT format and drawn as output videos with boxes, IDs and trails.

No ground truth exists for this video: the notebook shows that none of the 305 annotated continuous images is a frame of it (best same-frame score 0.10, control frame found with score 1.00). A ground truth with identities was therefore **built on a 560 × 560 crop of the annotated continuous sequence (305 images, 56 identities, 4,253 boxes)** and both trackers were evaluated on it, with Faster R-CNN detections and with the annotated boxes as perfect ("oracle") detections.

| Crop ground truth, Faster R-CNN detections | DeepSORT | ByteTrack |
|---|---|---|
| HOTA | 0.6530 | **0.6838** |
| AssA | 0.6032 | **0.6518** |
| IDF1 | 0.7913 | **0.8407** |
| MOTA | 0.8429 | **0.8641** |
| ID switches | 48 | **32** |
| HOTA with annotated boxes as detections | 0.8639 | **0.9079** |
| Tracker time per image (Tesla T4, crop) | 176.3 ms | **4.5 ms** |

- ByteTrack is better on every metric with both inputs, so the gap comes from the association, not from the detector.
- On the full video (no ground truth), DeepSORT creates fewer identities (1,074 vs 1,510) and longer tracks (median 97 vs 38 frames), but the crop ground truth shows this comes partly from wrong associations: its ImageNet appearance features do not distinguish bees.
- Three failure cases are illustrated: occlusion, fast motion and crowded scene (`results/figures/failure_*.png`).

**Decision:** ByteTrack, for more correct identities and a negligible cost compared with the detector.

---

## Repository structure

```text
├── README.md
├── requirements.txt              library versions printed by Section 6 of the notebook
├── notebooks/
│   └── Vision_Project.ipynb      complete pipeline, executed, with all outputs
├── configs/                      experiment settings (values taken from the notebook code)
│   ├── dataset_yolo.yaml         Ultralytics dataset file + split settings
│   ├── filters.yaml              parameters of the 19 filters and the augmentation run
│   ├── yolov8n_train.yaml        YOLOv8n training settings
│   ├── faster_rcnn_train.yaml    Faster R-CNN training settings
│   ├── detection_eval.yaml       unified detector evaluation protocol
│   ├── tracking_common.yaml      thresholds and memory shared by both trackers
│   ├── deepsort.yaml             DeepSORT parameters
│   ├── bytetrack.yaml            ByteTrack parameters (bytetrack.yaml values used)
│   └── ground_truth_crop.yaml    construction of the crop ground truth
├── results/
│   ├── tables/                   one CSV per results table of the notebook
│   └── figures/                  PNG figures extracted from the notebook outputs
└── report/                       technical report (PDF)
```

The configs document the settings; the notebook itself does not read them (all values are defined in its cells).

---

## Installation

The notebook was run on **Google Colab** (Python 3.13, Tesla T4 GPU).

**On Colab (recommended).**
1. Upload `notebooks/Vision_Project.ipynb` to Colab and select *Runtime → Change runtime type → T4 GPU*.
2. Put the data on Google Drive with the layout below and adjust the two paths at the top of Section 0 (`dataset_base_path`, `base`) if your folders differ.
3. *Runtime → Run all*. The first cell mounts Drive and installs the extra libraries (`ultralytics deep-sort-realtime torchmetrics pycocotools motmetrics "lap>=0.5.12"`).

**Locally.**
```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install -r requirements.txt
```
`requirements.txt` pins the exact versions of the Colab session; the `+cu130` PyTorch builds need a CUDA 13.0 driver (otherwise install the CPU build of the same `torch` / `torchvision` versions). The notebook imports `google.colab` to mount Drive: outside Colab, remove the two `drive` lines of Section 0 and point `dataset_base_path` and `base` to local folders.

---

## Data

The data, the trained weights and the output videos are **not in this repository** (size). The notebook expects this layout on Google Drive (`/content/drive/MyDrive/Estudios/IMT/S7/Vision/`):

```text
Vision/
├── Dataset/                          raw data (read only)
│   ├── bee_dataset_tiled/            images/ + labels/  (985 tiles, YOLO boxes)
│   ├── continuous_bee_dataset/       images/ + labels/  (305 consecutive frames, four-point boxes)
│   └── Videos/
│       └── best_video.mp4            tracking video
└── Output/                           everything written by the notebook (split, runs, weights, tracking, figures)
```

Output videos and model weights: [<Google Drive link>](https://drive.google.com/drive/folders/11B749OrdyrDf8ijTOMgpTmCzY6DVUJ1A?usp=sharing)

---

## Execution of each pipeline stage

| Notebook section | Stage | What it does |
|---|---|---|
| 0. Setup | – | Mounts Drive, installs libraries, defines paths and flags, loads the two trained detectors |
| 1. Dataset | Data | Image inventory, annotation formats, train / val / test split (seed 42) |
| 2. Image preprocessing | Preprocessing | Filter examples, filtered datasets, 21 YOLOv8n runs, comparison table, decision |
| 3. Object detection | Detection | YOLOv8n curves, Faster R-CNN training, unified evaluation, confusion matrix, qualitative comparison, selection, test set |
| 4. Multi-object tracking | Tracking | Detections on the video, DeepSORT, ByteTrack, MOT export, output videos, indicators without ground truth, ground-truth check, crop ground truth and metrics, failure cases, choice |
| 5. Conclusion | – | Summary and limitations |
| 6. Reproducibility | – | Writes the library versions to `Output/requirements.txt` |

**Default run.** Every heavy step saves its results on Drive. With **all flags at `False`**, *Run all* reloads every result from Drive and regenerates every table and figure in a few minutes, even without a GPU. Section 4 can be run on its own after Section 0.

**Recomputing a stage.** Set the corresponding flag to `True`:

| Flag | Section | Recomputes | Time reported in the notebook |
|---|---|---|---|
| `REBUILD_DATASETS` | 0 | Train / val / test split and the filtered datasets (overwrites the Drive folders; may give a different split, see Section 1.3) | not timed |
| `RETRAIN` | 0 | The 21 YOLOv8n preprocessing runs | several hours |
| `RETRAIN_FRCNN` | 0 | Faster R-CNN training (overwrites `faster_rcnn_bee_original.pth`) | not timed |
| `RECOMPUTE_EVAL` | 0 | Evaluation of both detectors on val and of Faster R-CNN on test | ≈ 3 min on a T4 (≈ 45 min on CPU) |
| `RECOMPUTE_DETECTIONS` | 4.1 | Faster R-CNN on the 1,788 video frames | ≈ 4.4 h on CPU; on a T4 expect minutes (≈ 0.1 s per image in Section 3) |
| `RERUN_TRACKERS` | 4.1 | DeepSORT and ByteTrack on the video | DeepSORT ≈ 4.8 h on CPU, ByteTrack < 1 min |
| `REDRAW_VIDEOS` | 4.1 | The two output videos | not timed |
| `RECHECK_GT` | 4.1 | Comparison of the annotated continuous images with every video frame | not timed |
| `RERUN_CROP_EVAL` | 4.1 | Faster R-CNN and both trackers on the continuous sequence (crop ground truth) | tracker time per image on a T4: 176.3 ms (DeepSORT), 4.5 ms (ByteTrack) |

`MAX_FRAMES` (Section 4.1) limits the number of video frames for a quick test (e.g. `300`). A flag that recomputes a step also forces the steps that depend on it (e.g. new detections → trackers and videos are run again).

> Note: the detection tables and the video tracking times saved in the notebook outputs come from a CPU-only run (25/11, column *Device*); the crop evaluation of Section 4.7.3 was run on a Tesla T4.

---

## Location of the results

### In this repository

| Folder | Content |
|---|---|
| [`results/tables/`](results/tables/) | `filters_comparison.csv` (21 runs), `detection_val.csv`, `detection_val_subsets.csv`, `detection_test.csv`, `detection_test_subsets.csv`, `tracking_video_indicators.csv`, `tracking_metrics_crop.csv`, `gt_check_continuous_vs_video.csv`, `gt_crop_summary.csv`, `dataset_split_annotations.csv` |
| [`results/figures/`](results/figures/) | Preprocessing: `filters_examples.png`, `filters_clahe_clip_limit.png`, `filters_gaussian_parameters.png`, `filters_best_worst.png` · Detection: `yolo_training_curves.png`, `frcnn_training_loss.png`, `confusion_matrices_val.png`, `qualitative_comparison_val.png` · Tracking: `tracking_snapshot_trajectories.png`, `tracking_counts_lengths.png`, `continuous_vs_best_video.png`, `continuous_crop_gt.png`, `continuous_crop_events.png`, `failure_occlusion.png`, `failure_fast_motion.png`, `failure_crowded_scene.png` · Dataset: `dataset_image_counts.png`, `dataset_samples.png` |

The tables were rebuilt from the notebook outputs and the figures extracted from them; the notebook remains the reference.

### On Google Drive (written by the notebook, under `Output/`)

| Path | Content |
|---|---|
| `split/`, `split_<filter>/` | Train / val / test split and the filtered datasets |
| `YOLO_<Filter>/train_<filter>/` | YOLOv8n runs (`results.csv`, `results.png`, `weights/best.pt`) |
| `FasterRCNN_Original/` | `faster_rcnn_bee_original.pth`, `loss_history.csv` |
| `comparisons_master.csv` | Comparison of the 21 preprocessing runs |
| `detector_comparison_val*.csv`, `detector_test_faster_rcnn*.csv` | Detection tables (global and per subset) |
| `Tracking/detections_frcnn.csv` | Cached Faster R-CNN detections on the video |
| `Tracking/tracks_deepsort.csv`, `Tracking/tracks_bytetrack.csv` | Tracks of each tracker |
| `Tracking/MOT/deepsort.txt`, `Tracking/MOT/bytetrack.txt` | Tracking results in MOT format |
| `Tracking/deepsort_tracking.mp4`, `Tracking/bytetrack_tracking.mp4` | Output videos (boxes, IDs, trails) |
| `Tracking/tracking_comparison_no_gt.csv`, `Tracking/gt_check_continuous.csv` | Indicators without ground truth; ground-truth check |
| `Tracking/ContinuousCrop/` | Crop ground truth (`gt_crop.txt`, MOT format), verification video `crop_ground_truth.mp4`, `events_to_check.csv`, tracks and `tracking_metrics_crop.csv` |
| `figures/` | Figures saved by the notebook |
| `requirements.txt` | Library versions of the session |

---

## Main limitations

- No tracking ground truth exists for the video itself; the tracking metrics come from one crop of about 14 bees whose identities were built semi-automatically (not fully checked by hand), on images partly used to train the detector (206 of the 305), so absolute scores are optimistic. The identity linking is motion-based, close to ByteTrack's logic, which may slightly favour it.
- A single tracking video, and the tracking times on the full video were measured on CPU.
- A single training run per configuration (10 epochs, models not fully converged), so differences between filters are within the training variability.
- A random image-level split places consecutive continuous frames in different sets (optimistic validation and test scores on that subset).
- Trackers used with their default parameters; DeepSORT's appearance model is not trained on bees.

See Section 5 of the notebook and the [report](report/) for the full discussion.
