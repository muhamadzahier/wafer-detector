# Model V2 Result Images

These plots are the original outputs from `code/waferdetectormodelv2code.ipynb`.
They document V2, which was trained and evaluated on the real MixedWM38 wafer dataset
(52x52 maps padded to 64x64), not on the synthetic data used by the web demo.

| File | Description |
| :--- | :--- |
| `01_training_curves.png` | Training loss and validation exact-match / macro-F1 over 12 epochs. |
| `02_anomaly_detection.png` | Feature-distance scores for known defects vs unseen Near-full wafers, with the alert threshold. |
| `03_attention_maps.png` | Four real mixed-defect wafers with predictions and self-attention heatmaps. |
| `04_v1_vs_v2_benchmark.png` | V1 (synthetic, INT8) vs V2 (real data, FP32/INT8) classification metrics and model sizes. |
| `05_real_wafer_evaluations.png` | Ten real wafer predictions, including two flagged unseen Near-full anomalies, with die yields. |

Note: V2 outputs seven classes in this order:
`Center, Donut, Edge-Loc, Edge-Ring, Loc, Scratch, Random`.
The root `index.html` now uses the seven V2 labels and loads real MixedWM38 validation samples from `real_samples.js` when V2 is selected.
