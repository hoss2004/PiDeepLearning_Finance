# Academic Model Benchmark Summary Table (Chen & Tsai Cropped Formulation)
## Bourse de Tunis (BVMT) Smart Investment Challenge

| Model Architecture | Parameters (M) | Model Size (MB) | Training Time (s) | Inference Latency (GPU) | Throughput (FPS) | Test Accuracy | Macro F1 | Weighted F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Custom Baseline CNN** | 0.91M | 3.5 MB | 515.4s | **0.93 ms** | **1,074.2 img/s** | 97.20% | 97.41% | 97.15% |
| **MobileNet-V3 Small** | 1.53M | 6.0 MB | 503.2s | 6.93 ms | 144.2 img/s | 97.70% | 97.87% | 97.65% |
| **ResNet-18 (Champion)** | 11.18M | 42.7 MB | 517.1s | 4.30 ms | 232.7 img/s | **98.26%** | **98.39%** | **98.23%** |
