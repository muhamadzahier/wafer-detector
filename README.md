# Wafer Defect Detector

![Wafer Defect Detector demo](assets/demo.gif)

Short demo: draw a wafer and run the presets.

A browser based semiconductor wafer defect detector. It runs two ONNX models locally in the browser with no backend server. The model is called WaferMoEFormer.

Live Demo: https://muhamadzahier.github.io/wafer-detector/

## Model 1: V1 Synthetic

- V1 is the synthetic demo model
- It detects 5 defects
- It was trained on generated 64x64 wafer maps
- The preset buttons draw a new random synthetic wafer on each click
- Classes: Center, Donut, Edge Ring, Scratch, Random

## Model 2: V2 Real Data

- V2 is the real data model
- It detects 7 defects
- It was trained on the MixedWM38 wafer dataset
- The preset buttons load a random real validation wafer from real_samples.js
- Classes: Center, Donut, Edge Loc, Edge Ring, Loc, Scratch, Random
- The real sample pool has 72 validation wafers, 6 for each class and mixed pattern

## Demo Features

- Live defect detection in the browser
- Live attention map from the last transformer block
- Zonal die yield for Center, Mid, and Edge
- Factory root cause suggestions based on detected defects
- Resizable pen from 1 to 15
- Image upload with automatic conversion to background, pass, and fail levels
- Random real wafer on each V2 preset click
- Random wafer button for any class
- V2 anomaly score panel
- Shows true label, prediction, confidence, and result for real samples

## Model Comparison

| Item | V1 | V2 |
| :--- | :--- | :--- |
| Training data | Synthetic 64x64 wafers | Real MixedWM38 wafers |
| Classes | 5 | 7 |
| INT8 model size | 1.20 MB | 1.85 MB |
| Attention model | wafer_moe_int8_attn.onnx | wafer_moe_v2_int8_attn.onnx |
| Demo input | Synthetic preset drawings | Random real validation wafers |
| Main use | Fast synthetic demo | Real data demo |

## Model Architecture

- The CNN stem converts a 64x64 wafer map into 64 spatial tokens from an 8x8 grid
- Two Vision Transformer blocks use multi-head self attention
- Sparse Mixture of Experts routes each token to the top 2 of 4 SwiGLU experts
- V1 has 1,022,149 parameters and 5 output classes
- V2 has 7 output classes and an extra decoder branch
- The decoder rebuilds the wafer map
- The reconstruction error is exported as the anomaly score

## Attention Map

- The browser shows a live attention map from the last transformer block
- It is averaged across heads and query tokens
- It is reshaped to an 8x8 grid and blended over the wafer map
- The page loads wafer_moe_int8_attn.onnx and wafer_moe_v2_int8_attn.onnx
- The original models are still included for normal inference

![V2 attention maps](assets/model_v2/03_attention_maps.png)

## Results

| Model | Exact Match | Macro F1 | INT8 Size | Notes |
| :--- | :--- | :--- | :--- | :--- |
| V1 | 98.75% | 100% | 1.20 MB | Synthetic test set |
| V2 | 97.60% | 99.47% | 1.85 MB | Real MixedWM38 validation |

V1 benchmark:

| Model Format | File Size | CPU Latency | Speed | Macro F1 |
| :--- | :--- | :--- | :--- | :--- |
| V1 FP32 | 4.13 MB | 3.02 ms | 331 wafers/sec | 1.0000 |
| V1 INT8 | 1.20 MB | 4.84 ms | 207 wafers/sec | 1.0000 |

V2 benchmark:

| Model Format | File Size | CPU Latency | Speed | Exact Match | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| V2 INT8 | 1.85 MB | 8.66 ms | 115 wafers/sec | 97.60% | 99.47% |

The V2 FP32 ONNX file is not included in the repository, so its latency is not listed.

![V1 and V2 benchmark](assets/model_v2/04_v1_vs_v2_benchmark.png)

![V2 training curves](assets/model_v2/01_training_curves.png)

![V2 anomaly detection](assets/model_v2/02_anomaly_detection.png)

![V2 real wafer evaluations](assets/model_v2/05_real_wafer_evaluations.png)

## Repository Files

| File | Purpose |
| :--- | :--- |
| index.html | Web interface |
| real_samples.js | 72 real MixedWM38 validation wafers |
| model/wafer_moe_int8.onnx | V1 INT8 model |
| model/wafer_moe_int8_attn.onnx | V1 model with attention output |
| model/wafer_moe_v2_int8.onnx | V2 INT8 model |
| model/wafer_moe_v2_int8_attn.onnx | V2 model with attention output |
| code/waferdetectormodelcode.ipynb | V1 notebook |
| code/waferdetectormodelv2code.ipynb | V2 notebook |
| assets/model_v2/ | V2 result images |
| assets/demo.gif | Short demo GIF |
| assets/ui_screenshot.png | Web app screenshot |
| attention_maps.png | V1 attention sample |
| LICENSE | Project license |

## Run Locally

Serve the project folder with the included Node.js static server:

```bash
npm start
```

Open http://localhost:3000

Or use Python's built-in static server:

```bash
python -m http.server 8000
```

Open http://localhost:8000

Do not open index.html as a local file because the browser will block the model request.

## Data Source

- The real samples come from the MixedWM38 dataset
- https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets
- MixedWM38 was published by the Institute of Intelligent Manufacturing, Donghua University
- https://github.com/Junliangwangdhu/WaferMap

## Future Improvements

- Test V2 on more real fab data
- Add an anomaly alert panel for the V2 reconstruction score
- Add more validation wafers for each class

## License

See LICENSE.
