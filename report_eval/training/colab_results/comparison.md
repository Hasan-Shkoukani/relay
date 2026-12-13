# Relay trained model comparison

All three models evaluated on the same 73 test images at confidence 0.4, image size 640, CPU.

Relay uses YOLO26m trained from random initialization on train only. With the close-to-pretrained stop enabled, validation image-level mean F1 selects the checkpoint. Otherwise Ultralytics validation fitness selects it. Test is used only after training. The validation target does not guarantee equivalent test performance.

Three zero-height training boxes were excluded during CSV conversion. Source files were preserved. Split checks cover exact image duplicates and shared source filename prefixes, but patient identities are unavailable.

Pretrained authors' exposure to these splits is unverified. Tooth-level dataset boxes differ from the pretrained models' lesion boxes, so this comparison reports image-level presence metrics only. Latency excludes loading and image decoding and includes prediction preprocessing/postprocessing after one warmup.

| Model | Mean F1 | ms/image |
|---|---:|---:|
| Scratch-trained YOLO26m (scratch) | 0.5931 | 509.7 |
| A pretrained YOLO26 | 0.6201 | 464.3 |
| B pretrained RT-DETR | 0.5962 | 1345.7 |

## Scratch-trained YOLO26m (scratch)

| Class | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fillings | 36 | 0 | 21 | 16 | 1.0000 | 0.6316 | 0.7742 |
| Implant | 27 | 4 | 4 | 38 | 0.8710 | 0.8710 | 0.8710 |
| Cavity | 0 | 0 | 12 | 61 | 0.0000 | 0.0000 | 0.0000 |
| Impacted Tooth | 12 | 4 | 5 | 52 | 0.7500 | 0.7059 | 0.7273 |

## A pretrained YOLO26

| Class | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fillings | 55 | 5 | 2 | 11 | 0.9167 | 0.9649 | 0.9402 |
| Implant | 9 | 2 | 22 | 40 | 0.8182 | 0.2903 | 0.4286 |
| Cavity | 7 | 6 | 5 | 55 | 0.5385 | 0.5833 | 0.5600 |
| Impacted Tooth | 8 | 4 | 9 | 52 | 0.6667 | 0.4706 | 0.5517 |

## B pretrained RT-DETR

| Class | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fillings | 55 | 7 | 2 | 9 | 0.8871 | 0.9649 | 0.9244 |
| Implant | 10 | 3 | 21 | 39 | 0.7692 | 0.3226 | 0.4545 |
| Cavity | 7 | 20 | 5 | 41 | 0.2593 | 0.5833 | 0.3590 |
| Impacted Tooth | 11 | 6 | 6 | 50 | 0.6471 | 0.6471 | 0.6471 |
