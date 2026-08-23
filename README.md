# Decentralized Federated Learning (DFL) Benchmarking

## Overview
This repository contains the codebase for benchmarking various neural network architectures in a Decentralized Federated Learning (DFL) setup. Unlike traditional centralized federated learning, this approach utilizes a peer-to-peer decentralized architecture where nodes directly communicate and average their model weights with each other. 

## Key Features
- **Decentralized Architecture**: Model training happens locally on nodes and weights are shared directly with peer nodes using socket programming.
- **Model Averaging**: Received models are queued and averaged with the local model's state dictionary to converge towards a global model.
- **Benchmarking**: The project tracks communication times, training times per round, and bandwidth usage to evaluate performance in a decentralized setting.
- **CIFAR-10 Dataset**: Models are trained and evaluated on the standard CIFAR-10 image classification dataset.

## Supported Models
The benchmarking suite evaluates the following lightweight and standard architectures:
- **ResNet-18** (`benchmark_resnet18.py`, `standalone_resnet.py`, `resnet_model.py`)
- **EfficientNet Lite0** (`benchmark_efficientnet_lite0.py`, `efficientnet_benchm.py`)
- **MobileNetV3** (`benchmark_mobilenetv3.py`)
- **ShuffleNet** (`benchmark_shufflenet.py`)

## Implementation Details
- **Framework**: PyTorch
- **Communication**: Python `socket` library with `gzip` compression for transmitting model states.
- **Threading**: Multi-threaded approach separating the training loop (`computing_thread`) and the model receiving server (`connectivity_thread`).

## Usage
*Note: Ensure you configure the `node_ips` list in the respective scripts to include the IPs of the peer nodes in your decentralized network.*

```bash
# Run the benchmark for a specific model (e.g., ResNet18)
python benchmark_resnet18.py
```
