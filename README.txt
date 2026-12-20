AI 375 Computer Vision - Assignment 2
Model Architecture: yolov8n.pt
Image Size: 640
Epochs: 25
Batch Size: 16
Initial LR: 0.01
Optimizer: auto
Random Seed: 42

Reproducibility:
1. Place VisDrone2019-DET train/val/test-dev folders under /content/drive/MyDrive/YOLO Object detection/VisDrone_Dataset.
2. Run Cells 1-4 to convert annotations to YOLO format and write visdrone.yaml.
3. Run Cell 5 for baseline evaluation, Cell 6 for fine-tuning, and Cell 7-9 for metrics & plots.
4. Run Cell 10 locally to record the 15-20s real-time detection demo video.
