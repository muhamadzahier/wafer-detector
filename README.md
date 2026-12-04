# Wafer Defect Detector (WaferMoEFormer)

A browser-based semiconductor wafer defect detector. It uses a hybrid CNN and Vision Transformer with Sparse Mixture of Experts (MoE), quantized to INT8 ONNX so it runs locally in your browser with no backend server.

**Live Demo:** [https://muhamadzahier.github.io/wafer-detector/](https://muhamadzahier.github.io/wafer-detector/)

## What It Does

* Detects 5 common semiconductor wafer defects: Center, Donut, Edge-Ring, Scratch, and Random.
* Handles mixed-type wafers with two overlapping defects at the same time.
* Calculates 3nm GAA zonal die yield across the Center, Mid, and Edge zones.
* Suggests factory root-cause checks based on the detected defect pattern.
* Lets you click presets or draw custom defects directly on the wafer in the web demo.

## Model Architecture

Instead of using a basic CNN, this model combines a lightweight CNN stem with modern open-source LLM building blocks:

* **CNN Stem:** Shrinks the 64x64 wafer map into 64 spatial tokens (8x8) to capture local die failures.
* **Vision Transformer:** Uses multi-head self-attention to spot global shapes across the whole wafer.
* **Sparse Mixture of Experts (MoE):** Routes each wafer patch to the top 2 out of 4 SwiGLU expert networks, using RMSNorm for stable training.
* **Total Parameters:** 1,022,149

## Attention Maps

The model outputs self-attention heatmaps to show which parts of the wafer triggered the prediction. Below are 4 mixed-type validation wafers showing the model locking onto overlapping Scratch, Edge-Ring, and Random patterns.

![Attention Maps](attention_maps.png)

## Benchmark Results (Synthetic Dataset)

Trained on 2,400 synthetic 64x64 mixed-type wafers and tested on 600 validation wafers. Quantizing the exported ONNX model from FP32 to INT8 cut the file size by 70.8% with zero drop in accuracy.

| Model Format | File Size | CPU Latency | Speed | Macro F1 |
| :--- | :--- | :--- | :--- | :--- |
| FP32 ONNX | 4.13 MB | 3.02 ms | 331 wafers/sec | 1.0000 |
| INT8 ONNX | 1.20 MB | 4.84 ms | 207 wafers/sec | 1.0000 |

## Repository Files

* `index.html`: Plain web interface that loads the INT8 model using ONNX Runtime Web.
* `wafer_moe_int8.onnx`: Quantized 1.20 MB model ready for browser or edge inference.
* `wafer.ipynb`: Full Google Colab notebook covering dataset generation, training, attention maps, ONNX export, and 3nm yield analysis.
* `attention_maps.png`: Sample multi-label predictions and attention heatmaps.

## Future Improvements

* Benchmark and fine-tune the model on real fab data such as the MixedWM38 dataset.
* Add an anomaly detection branch to flag unknown defect patterns that the model has not seen before.
