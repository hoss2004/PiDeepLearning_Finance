# Computer Vision Paradigms for Financial Chart Analysis

                          Research Paradigm                               Reference Paper                    Models Evaluated                               Input Format                           Primary Metric                   Operational Mode
Paradigm 1: Isolated Pattern Classification      Chen & Tsai (Financial Innovation, 2020) Custom CNN, MobileNet-V3, ResNet-18 128x128 Cropped Bounding Box (1-3 Candles)          Test Accuracy / Macro F1 (>88%) Sliding-Window Verification Engine
    Paradigm 2: Full-Scene Object Detection Aswar (IEEE, 2024) / YOLOFin (Springer, 2025)                  YOLOv8s / YOLOv11s  640x640 Full Multi-Week Candlestick Chart mAP@50 (>85%) / Real-time Bounding Boxes       Direct Visual Chart Scanning