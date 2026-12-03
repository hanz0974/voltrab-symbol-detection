# VoltRAB symbol detection — model, evaluation code, and results

Supplementary repository for the article **"Detecting Switch, Socket-Outlet, and Lighting Symbols in Electrical Installation Floor Plans Using YOLOv8"** (M. F. Hanai, R. D. R. Dako, L. M. K. Amali; Universitas Negeri Gorontalo).

The detector finds four cost-determining symbols on electrical installation floor plans:

| Class id | Label in the model | Meaning |
|---|---|---|
| 0 | `saklar ganda` | double switch |
| 1 | `saklar tunggal` | single switch |
| 2 | `stop kontak` | socket outlet |
| 3 | `titik lampu` | lighting point |

## Contents

```
model/voltrab_yolov8s_4cls_1024.onnx      reported (deployed) model, YOLOv8s, input 1024x1024
src/voltrab_eval.py                       pre-processing, offline augmentation, and operating-point evaluation
notebooks/01_ablation_study.ipynb         three-seed ablation study (Table 4 of the article)
notebooks/02_independent_test_finetune.ipynb  independent test and leave-one-project-out fine-tuning (Table 5)
data/splits/original_split.csv            train / valid / test partition (89 / 25 / 13 images, file names only)
data/independent_test/                    YOLO labels and source list of the independent test set (no images)
results/ablation/                         per-run and per-configuration ablation results
results/independent_test/                 zero-shot, control, and fine-tuning results
```

SHA-256 of the model file: `b9c2aad3ac966430e67ebb19675e4fa8019a984c5ee3885a81c9eb6053a1eeae`

## Operating point used in all evaluations

The evaluation reproduces the deployed web service exactly:

1. Letterbox the image to 1024 × 1024 pixels with grey (114) padding.
2. Keep predictions with confidence ≥ 0.50.
3. Apply class-wise non-maximum suppression at IoU 0.40.
4. Match predictions to reference boxes greedily in order of confidence at IoU ≥ 0.5.

Use `eval_operating_point(onnx_path, test_dir)` in `src/voltrab_eval.py`. `test_dir` needs `images/` and `labels/` (YOLO format). It returns the 5 × 5 confusion matrix (rows: predicted class or "missed", columns: reference class or "background"), per-class and pooled precision and recall, and per-image counts.

```bash
pip install onnxruntime opencv-python numpy
python -c "import sys; sys.path.insert(0,'src'); import voltrab_eval as V; r=V.eval_operating_point('model/voltrab_yolov8s_4cls_1024.onnx','path/to/test'); print(r['correct'], r['n_ref'], r['P_micro'], r['R_micro'])"
```

## Main results

**Original test set** (13 images, 112 symbols, same design consultant as the training data): 96 of 112 symbols detected with the correct class at the operating point. Ablation results are in `results/ablation/`.

**Independent test set** (26 images, 286 symbols, six other building projects):

| Scenario | Correct (of 286) | Micro precision | Micro recall (95% CI) |
|---|---|---|---|
| Reported model, no retraining | 23 | 0.622 | 0.080 (0.054–0.118) |
| Control: fine-tuned on the original data only | 42 | 0.677 | 0.147 (0.111–0.193) |
| Leave-one-project-out fine-tuning (+ other five projects) | 141 | 0.887 | 0.493 (0.436–0.551) |

After fine-tuning, the models still detected 94–99 of the 112 original test symbols (95 for the re-exported reported model). Switches stayed almost undetected on the independent set (recall 0.053 double, 0.038 single). See `results/independent_test/`.

## Data availability

- **Training and original test plans** belong to a design consultant and cannot be redistributed. Only their file names and partition are listed in `data/splits/`.
- **Independent test set**: the images come from third-party documents and are not redistributed. `data/independent_test/sources.csv` lists the projects and the type of each source document (the original download links were not recorded when the documents were collected), and `labels/` holds the YOLO annotations (normalised to the 1280 × 1280 canvas produced by Roboflow "auto-orient" and "fit (white edges) in 1280 × 1280"). Pages of three projects (19 images) were only available as low-resolution slide previews and had been enlarged 2× with FSRCNN super-resolution when the documents were compiled. The labels were drawn from scratch by the first author without model assistance and were not verified by experts.

## Reproducing the experiments

Both notebooks run on Google Colab with a T4 GPU and Ultralytics 8.4.182. They read their input files from a Google Drive folder `VoltRAB_ablation` and skip runs whose result file already exists, so they can be restarted after a disconnect. The training data are not public, so the notebooks document the procedure rather than being runnable without the data.

## Citation

If you use this repository, please cite the article (citation details will be added after publication).

## License

Code: MIT (see `LICENSE`). The model weights are released for research use with the same terms.
