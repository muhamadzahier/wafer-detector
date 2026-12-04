# Wafer Defect Detector

A browser based semiconductor wafer defect detector. It runs two ONNX models locally in the browser with no backend server. The model is called WaferMoEFormer.

Live Demo: https://muhamadzahier.github.io/wafer-detector/

## Two Models

V1 is the synthetic demo model. It detects 5 defects and was trained on generated 64x64 wafer maps. The preset buttons draw a new random synthetic wafer on each click.

V2 is the real data model. It detects 7 defects and was trained on the MixedWM38 wafer dataset. The preset buttons load a random real validation wafer from real_samples.js.

V1 classes are Center, Donut, Edge Ring, Scratch, Random.

V2 classes are Center, Donut, Edge Loc, Edge Ring, Loc, Scratch, Random.

## What It Does

Detects wafer defects and shows the live model output.

Shows an attention map beside the wafer.

Shows zonal die yield for Center, Mid, and Edge.

Suggests factory root cause checks.

Supports drawing with a resizable pen.

Supports image upload. The image is resized and converted to background, pass, and fail levels before inference.

Uses 72 real validation wafers, 6 for each class and mixed pattern.

Picks a random real wafer on each preset click, so the result is not fixed. The Random wafer button picks a random class and wafer.

Shows the V2 anomaly score when V2 is selected.

## Model Architecture

The model combines a small CNN stem with two Vision Transformer blocks and sparse Mixture of Experts layers.

The CNN stem turns a 64x64 wafer map into 64 spatial tokens from an 8x8 grid.

Each transformer block uses multi head self attention and a sparse MoE layer that routes each token to the top 2 of 4 SwiGLU experts.

V1 has 1,022,149 parameters and 5 output classes.

V2 has 7 output classes and an extra decoder branch. The decoder rebuilds the wafer map and the reconstruction error is exported as the anomaly score.

## Attention Map

The browser shows a live attention map from the last transformer block. It is averaged across heads and query tokens, reshaped to an 8x8 grid, and blended over the wafer map.

The page loads wafer_moe_int8_attn.onnx and wafer_moe_v2_int8_attn.onnx for this. The original models are still included for normal inference.

![V2 attention maps](assets/model_v2/03_attention_maps.png)

## V2 Results

V2 was trained and tested on real MixedWM38 data. The V2 notebook reports about 97.6 percent exact match and 99.3 percent macro F1 for the INT8 model. The INT8 model is 1.85 MB. The demo uses held out validation wafers from the same split.

![V1 and V2 benchmark](assets/model_v2/04_v1_vs_v2_benchmark.png)

![Real wafer evaluations](assets/model_v2/05_real_wafer_evaluations.png)

## V1 Benchmark

V1 was trained on 2400 synthetic mixed type wafers and tested on 600 validation wafers.

The FP32 ONNX model is 4.13 MB and runs at 3.02 ms per wafer. The INT8 ONNX model is 1.20 MB and runs at 4.84 ms per wafer. Both models reach a macro F1 of 1.0000 on the synthetic test set.

## Repository Files

index.html is the web interface.

real_samples.js holds 72 real MixedWM38 validation wafers.

model/wafer_moe_int8.onnx is the V1 INT8 model.

model/wafer_moe_int8_attn.onnx is the V1 model with attention output.

model/wafer_moe_v2_int8.onnx is the V2 INT8 model.

model/wafer_moe_v2_int8_attn.onnx is the V2 model with attention output.

code/waferdetectormodelcode.ipynb is the full V1 notebook.

code/waferdetectormodelv2code.ipynb is the full V2 notebook.

assets/model_v2 holds the V2 result images.

attention_maps.png is the V1 attention sample.

LICENSE is the project license.

## Run Locally

The page is a static site. Serve the project folder with any static web server so the browser can load the ONNX files. Do not open index.html as a local file because the browser will block the model request.

## Data Source

The real samples come from the MixedWM38 dataset.

https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets

MixedWM38 was published by the Institute of Intelligent Manufacturing, Donghua University.

https://github.com/Junliangwangdhu/WaferMap

## Future Improvements

Test V2 on more real fab data.

Add an anomaly alert panel for the V2 reconstruction score.

Add more validation wafers for each class.

## License

See LICENSE.
