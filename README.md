# Small Object Detection Using YOLOv8: Baseline vs Fine Tuned

AI 375 Computer Vision, Assignment 2
Author: Hasnain Fareed, BS Artificial Intelligence, University of Management and Technology, Lahore

This project compares the pretrained YOLOv8n model (baseline) with a version fine tuned on the VisDrone2019 DET dataset. The goal is to see whether fine tuning improves detection of small objects in drone images.

## Results

Both models use yolov8n at image size 640 and were evaluated on the same 1,610 test images (confidence 0.25, NMS IoU 0.5).

| Metric | Baseline | Fine tuned | Change |
| --- | --- | --- | --- |
| Precision | 0.0815 | 0.5044 | +0.4229 |
| Recall | 0.0075 | 0.2307 | +0.2232 |
| mAP@0.5 | 0.0049 | 0.1834 | +0.1785 |
| mAP@0.5:0.95 | 0.0030 | 0.1102 | +0.1072 |
| Inference time (ms) | 0.9352 | 1.1671 | +0.2319 |
| FPS | 1069.32 | 856.86 | -212.46 |

Inference time is the model forward pass per image on an NVIDIA L4 GPU during batch evaluation. FPS is 1000 divided by that time.

![Metric comparison](outputs_yolov8/comparison_bar.png)

![Loss curves](outputs_yolov8/loss_curves.png)

![Five test images: ground truth, baseline, fine tuned](outputs_yolov8/five_image_comparison.png)

### Important note about the baseline

The baseline predicts 80 COCO classes, but the test labels use 10 VisDrone classes. The notebook compared them by class index with no remapping, so only class 0 (person and pedestrian) lines up. The baseline scores are therefore much lower than its real ability, and the gain from fine tuning is overstated. A remapped baseline has not been run yet.

## Dataset

VisDrone2019 DET, full dataset, no subset.

| Split | Images |
| --- | --- |
| Train | 6,471 |
| Validation | 548 |
| Test (test dev) | 1,610 |

The test split has 75,102 labeled objects. The test images were never used for training or model selection.

Classes (10): pedestrian, people, bicycle, car, van, truck, tricycle, awning tricycle, bus, motor.

Download from either source:

- Kaggle: https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data
- GitHub: https://github.com/VisDrone/VisDrone-Dataset

The dataset is not included in this repository.

## Training settings

| Setting | Value |
| --- | --- |
| Architecture | yolov8n.pt |
| Epochs | 25 |
| Batch size | 16 |
| Image size | 640 |
| Learning rate | lr0 set to 0.01, replaced by 0.000714 because optimizer is auto |
| Optimizer | AdamW (chosen by auto), weight decay 0.0005 |
| Random seed | 42 |
| Augmentation | Ultralytics defaults |
| Model selection | Best epoch on the validation set, saved as best.pt |
| Training time | 0.35 hours on one NVIDIA L4 GPU |

## Preprocessing

1. The Kaggle copy already has YOLO label files. The notebook reads them, keeps class IDs 0 to 9 and boxes with positive width and height, clips values to the range 0 to 1 and writes them back.
2. The notebook can also convert the original VisDrone text annotations (ignored regions and categories 0 and 11 are dropped). This path was not used in the reported run.
3. Images are linked, not copied. Ultralytics resizes them to 640 when loading.
4. `visdrone.yaml` points to the train, val and test folders and lists the class names.

## Environment

- Google Colab, Python 3.13.18
- PyTorch 2.14.1 with CUDA
- Ultralytics 8.4.250
- OpenCV, NumPy, pandas, Matplotlib
- GPU: NVIDIA L4

Install the main library with:

```bash
pip install ultralytics
```

## How to reproduce

1. Download VisDrone2019 DET and place the train, val and test dev folders under `VisDrone_Dataset` (the notebook expects `/content/drive/MyDrive/YOLO Object detection/VisDrone_Dataset` on Google Drive. Change `RAW_ROOT` if you use another path).
2. Open `Computer_vision_assignment_Object_Detection_YOLO_v8.ipynb` in Colab and run the cells from top to bottom. In order, they:
   - set the random seed (42) and the paths,
   - convert the labels and write `visdrone.yaml`,
   - evaluate the baseline on the test split,
   - fine tune the model and save `best.pt`,
   - evaluate the fine tuned model and save `metrics_comparison.csv`,
   - draw the loss curves, the bar chart and the five image comparison with `confidence_comparison.csv`.
3. To record the demo, run `record_realtime_demo` locally (not in Colab) with a webcam or video file:

```python
record_realtime_demo("outputs_yolov8/runs/finetuned_train/weights/best.pt", source=0, out_path="demo_18s.mp4", duration_sec=18, imgsz=640)
```

The video shows boxes, class labels, confidence scores and live FPS.

## Repository layout

The repository root is the `YOLO v8 object detection` folder. The image links above only work if the files sit in these places with the same names (GitHub file names are case sensitive):

```text
YOLO v8 object detection/
├── README.md
├── README.txt
├── Computer_vision_assignment_Object_Detection_YOLO_v8.ipynb
├── demo_18s.mp4
├── report.pdf
└── outputs_yolov8/
    ├── visdrone.yaml
    ├── metrics_comparison.csv
    ├── confidence_comparison.csv
    ├── comparison_bar.png
    ├── loss_curves.png
    ├── five_image_comparison.png
    └── runs/
        └── finetuned_train/
            ├── results.csv
            └── weights/
                └── best.pt
```

Do not upload the VisDrone images. The `baseline_test` and `finetuned_test` folders in `runs` hold large `predictions.json` files, so leave them out unless you check that each file is under 100 MB.

## Files

| File | Purpose |
| --- | --- |
| `Computer_vision_assignment_Object_Detection_YOLO_v8.ipynb` | Full code with outputs |
| `outputs_yolov8/runs/finetuned_train/weights/best.pt` | Fine tuned model weights (6.5 MB) |
| `outputs_yolov8/runs/finetuned_train/results.csv` | Loss and metric values for each epoch |
| `outputs_yolov8/visdrone.yaml` | Dataset config |
| `outputs_yolov8/metrics_comparison.csv` | Baseline vs fine tuned metrics |
| `outputs_yolov8/confidence_comparison.csv` | Detection counts and mean confidence on five images |
| `outputs_yolov8/comparison_bar.png`, `loss_curves.png`, `five_image_comparison.png` | Charts and sample images |
| `demo_18s.mp4` | Real time detection demo |
| `README.txt` | Short reproduction notes for submission |
| `report.pdf` | Technical report |

## Limitations

- The baseline was scored without class remapping (see the note above).
- YOLOv8n is the smallest model and training ran for only 25 epochs. The losses were still falling.
- Images are resized to 640, which makes tiny objects smaller.
- The test run used confidence 0.25, which gives lower mAP and recall than a very low threshold.
- One run with one seed. No spread between runs was measured.
- Small object AP is still low (0.037), and recall is 0.231.
