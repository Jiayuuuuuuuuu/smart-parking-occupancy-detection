# Smart Parking Occupancy Detection

A computer vision pipeline that classifies parking spaces as **Empty** or **Occupied** from surveillance camera images, using the [PKLot dataset](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset). Built as a final year project, this repo benchmarks four model architectures head-to-head, then fine-tunes the best performer to **98.49% test accuracy**.

## Problem Statement

Manual monitoring of parking occupancy doesn't scale, and mislabeling an occupied space as empty ("critical error" — sends a driver to a space that's already taken) has real operational cost. This project builds and evaluates a lightweight classifier that can reliably distinguish empty from occupied spaces across varying weather, lighting, and camera angles, on hardware realistic for a student budget: a free-tier Colab T4 GPU and a local GTX 1650 (4GB VRAM).

## Pipeline

```
PKLot Dataset (COCO annotations)
        │
        ▼
Preprocessing (crop → resize → normalize)
        │
        ▼
Baseline Benchmark (4 architectures, 1 epoch, 20% subset)
        │
        ▼
Model Selection (best: YOLOv8n-cls)
        │
        ▼
Fine-Tuning (ImageNet weights, full dataset, 15 epochs, early stopping)
        │
        ▼
Evaluation
```

## Dataset

- **Source:** PKLot (De Almeida et al., 2015), 12,417 full-scene images from 3 parking lots in Curitiba, Brazil, captured across varying weather and lighting conditions.
- **After cropping individual parking spots:** ~712,000 images, split into:

| Split | Empty | Occupied | Total |
|---|---|---|---|
| Train | 265,908 | 231,948 | 497,856 |
| Validation | 73,629 | 69,687 | 143,316 |
| Test | 36,584 | 34,100 | 70,684 |

Images were cropped from COCO-format bounding box annotations, resized to a fixed resolution, and normalized with ImageNet mean/std.

## Phase 1: Baseline Model Benchmark

Four architectures were trained under identical, fair conditions (1 epoch, no pretrained weights, same subset size) to screen for the most promising candidate before investing in full fine-tuning:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
|---|---|---|---|---|---|---|
| **YOLOv8n-cls** | **97.29%** | 94.96% | 99.68% | **97.26%** | 0.9903 | 0.0896 |
| SimpleCNN | 96.87% | 94.45% | 99.36% | 96.84% | **0.9938** | **0.0840** |
| HOG+SVM | 92.86% | 92.99% | 90.91% | 92.52% | 0.9747 | 0.2127 |
| ViT-B/16 | 74.92% | 66.88% | 95.10% | 78.53% | 0.8646 | 0.4653 |

**Why YOLOv8n-cls was selected:** best overall accuracy and F1-score, highest recall on the Occupied class (fewest missed occupied spots — the costliest error type), and only 2.7M parameters (vs. ViT-B/16's 86M), making it far more practical for resource-constrained deployment.

*Note: ViT-B/16's weak result reflects the constraints of the baseline setup (random init, 1 epoch, 20% data) rather than a fundamental limitation — transformers are known to need large-scale pretraining or extended training to perform well.*

## Phase 2: Fine-Tuning

The selected YOLOv8n-cls was fine-tuned with several key changes from the baseline:

| Parameter | Baseline | Fine-Tuned |
|---|---|---|
| Pretrained weights | None (random init) | ImageNet (`yolov8n-cls.pt`) |
| Training data | 20% subset (~99,571 imgs) | Full dataset (497,856 imgs) |
| Epochs | 1 | Up to 15 (early stopping, patience 5) |
| Batch size | 16 | 32 |
| Hardware | Tesla T4 (Colab) | GTX 1650 (local) |

Training ran the full 15 epochs without triggering early stopping — validation loss decreased consistently throughout (0.0742 → 0.0499), with no signs of overfitting.

### Final Results

| Metric | Baseline YOLOv8n | Fine-Tuned YOLOv8n | Change |
|---|---|---|---|
| Accuracy | 97.29% | **98.49%** | +1.20% |
| F1-Score | 97.26% | **98.49%** | +1.23% |
| ROC-AUC | 0.9903 | **0.9986** | +0.0083 |
| False Positives (Empty→Occupied) | 1,806 | 824 | −54.4% |
| False Negatives (Occupied→Empty) | 108 | 245 | +137 |

Fine-tuning cut false alarms (empty spaces wrongly flagged as occupied) by more than half, at the cost of a small increase in missed occupied detections (still only 0.72% false negative rate on the Occupied class). This trade-off was judged acceptable since false alarms cause more disruptive downstream behavior (directing drivers to a space that then reads as blocked) than the reverse.

## Repo Structure

```
smart-parking-occupancy-detection/
├── README.md
└── notebooks/
    ├── 01_baseline_benchmark.ipynb
    └── 02_finetuning_yolov8n.ipynb
```

Trained model weights (`trained_model/`) are hosted externally due to file size (largest single file is ~335MB, well over GitHub's 100MB limit):

**📁 [Trained Models — Google Drive](https://drive.google.com/drive/folders/1tRFQAQGJwMWQ68PSWfHc9ExJJfNvXWj_?usp=sharing)** 

Includes:
- `cnn_model.pth`, `vit_model.pth`, `hog_svm.pkl` — baseline model weights (+ their `*_history.pth` training logs)
- `yolo_history.pth` — YOLOv8n baseline training history
- `YOLO_Classification/` — YOLOv8n baseline run (Ultralytics output: weights, confusion matrices, results curves, batch visualizations)
- `YOLO_Final_Model/` — YOLOv8n fine-tuned run, the final model used for all reported fine-tuned results (same Ultralytics output structure)


## Tech Stack

Python, PyTorch, Ultralytics YOLOv8, OpenCV, scikit-learn (HOG+SVM baseline), Google Colab (T4 GPU), local training on NVIDIA GTX 1650.

## Limitations

- Baseline comparison used only 1 epoch and a 20% subset (5% for HOG+SVM) for fair, efficient screening — this may understate the ceiling of models like ViT-B/16.
- All data comes from 3 fixed-camera parking lots in Curitiba, Brazil; generalization to other camera angles, indoor lots, or other regions is untested.
- The fine-tuned model trades a small increase in false negatives for a large reduction in false positives; this trade-off wasn't explicitly threshold-tuned.
- Hardware constraints (T4 / GTX 1650) ruled out extensive hyperparameter search or testing larger model variants (YOLOv8s/m, larger ViT).

## Future Work

- Hyperparameter tuning on the fine-tuned model (learning rate, batch size, resolution)
- Re-evaluate ViT-B/16 with ImageNet pretrained weights for a fairer comparison
- Test generalization on other datasets (e.g., CNRPark) or newly collected footage
- Threshold tuning / cost-sensitive learning to reduce false negatives further
- Real-time deployment and edge-device inference testing
- Model ensembling (SimpleCNN + YOLOv8n)

## References

- De Almeida, P. R., Oliveira, L. S., Britto Jr, A. S., Silva Jr, E. J., & Koerich, A. L. (2015). PKLot – A robust dataset for parking lot classification. *Expert Systems with Applications, 42*(11), 4937-4949.
- Dosovitskiy, A., et al. (2020). An image is worth 16x16 words: Transformers for image recognition at scale. *arXiv:2010.11929*.
- Terven, J., Córdova-Esparza, D. M., & Romero-González, J. A. (2023). A comprehensive review of YOLO architectures in computer vision. *Machine Learning and Knowledge Extraction, 5*(4), 1680-1716.
