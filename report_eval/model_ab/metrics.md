# Model A vs Model B: metrics

Dataset: Kaggle Dental Radiography, valid + test splits, 194 panoramic X-rays (never used for training by either model). Confidence 0.4, CPU. Image-level = does the model say the finding is present (TP/FP/FN/TN per image). Box-level = IoU>=0.5 matching. AP50 uses all detections down to conf 0.05.

- **A** = dental-radiography-yolo26 (the model in the app). **B** = dental-radiography-rt-detr (runner-up).


## Model A: dental-radiography-yolo26 (184.3 ms/image on CPU)

| Class | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy | Specificity | Box P | Box R | Box F1 | AP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fillings | 144 | 11 | 10 | 29 | 0.93 | 0.94 | 0.93 | 0.89 | 0.72 | 0.00 | 0.00 | 0.00 | 0.00 |
| Implant | 22 | 2 | 68 | 102 | 0.92 | 0.24 | 0.39 | 0.64 | 0.98 | 0.31 | 0.09 | 0.14 | 0.04 |
| Cavity | 22 | 21 | 13 | 138 | 0.51 | 0.63 | 0.56 | 0.82 | 0.87 | 0.00 | 0.00 | 0.00 | 0.00 |
| Impacted Tooth | 20 | 18 | 22 | 134 | 0.53 | 0.48 | 0.50 | 0.79 | 0.88 | 0.34 | 0.30 | 0.32 | 0.26 |
| **Mean** | | | | | 0.72 | 0.57 | 0.60 | 0.79 | | 0.16 | 0.10 | 0.12 | 0.07 |

## Model B: dental-radiography-rt-detr (571.2 ms/image on CPU)

| Class | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy | Specificity | Box P | Box R | Box F1 | AP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fillings | 148 | 18 | 6 | 22 | 0.89 | 0.96 | 0.92 | 0.88 | 0.55 | 0.00 | 0.00 | 0.00 | 0.00 |
| Implant | 22 | 6 | 68 | 98 | 0.79 | 0.24 | 0.37 | 0.62 | 0.94 | 0.27 | 0.10 | 0.14 | 0.08 |
| Cavity | 25 | 47 | 10 | 112 | 0.35 | 0.71 | 0.47 | 0.71 | 0.70 | 0.00 | 0.00 | 0.00 | 0.00 |
| Impacted Tooth | 27 | 19 | 15 | 133 | 0.59 | 0.64 | 0.61 | 0.82 | 0.88 | 0.33 | 0.39 | 0.36 | 0.28 |
| **Mean** | | | | | 0.65 | 0.64 | 0.59 | 0.76 | | 0.15 | 0.12 | 0.13 | 0.09 |

## Side by side (F1 / AP50)

| Class | A F1 | B F1 | A AP50 | B AP50 |
|---|---|---|---|---|
| Fillings | 0.93 | 0.92 | 0.00 | 0.00 |
| Implant | 0.39 | 0.37 | 0.04 | 0.08 |
| Cavity | 0.56 | 0.47 | 0.00 | 0.00 |
| Impacted Tooth | 0.50 | 0.61 | 0.26 | 0.28 |
| **Mean** | 0.60 | 0.59 | 0.07 | 0.09 |
