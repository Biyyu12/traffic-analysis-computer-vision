# Edge-Friendly Computer Vision Pipeline

This project targets traffic analytics on constrained edge devices while being developed locally on a laptop GPU. We decided to use a nano-sized YOLO detector (`yolo11n`) paired with ByteTrack, configurable inference resolution (`imgsz`) and frame skipping per **Camera**, and an abstracted inference backend so we can develop with PyTorch (`.pt`) and export to ONNX Runtime for edge deployment.

## Considered Options

- **Larger detectors (`yolo11m`/`l`) or two-stage pipelines**: rejected for MVP because compute and memory budgets on edge hardware make real-time multi-camera throughput impractical without expensive GPUs.
- **Hard-coded PyTorch inference at full camera FPS**: rejected because frame queues back up on weaker CPUs and locking directly to PyTorch prevents smooth export to ONNX Runtime, OpenVINO, or TensorRT later.
