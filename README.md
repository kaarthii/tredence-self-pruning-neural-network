# Self-Pruning Neural Network on CIFAR-10

## Overview
This project implements a self-pruning feed-forward neural network trained on the CIFAR-10 dataset. It utilizes a custom learnable metric called "gate parameters" associated tightly with network weights. By subjecting these continuous gating dimensions to an L1 sparsity penalty alongside classical CrossEntropy losses, the network discovers and deletes unused parameter pathways directly during single-pass training.

## Requirements
Ensure you are operating in an environment conforming to the standard ML packages:
- `torch`
- `torchvision`
- `matplotlib`
- `numpy`

```bash
pip install -r requirements.txt
```

## How to Run
Execute the standalone pipeline script.
```bash
python solution.py
```
This script handles its own dataset downloading, sets up CUDA support if available autonomously, conducts three distinct 60-epoch experiments, generates empirical graphs, and exports a final analysis Markdown report.

## Expected Outputs
Upon successful inference, the pipeline structurally populates the working directory with:
- `gate_distribution.png`: Bimodal histogram depicting how parameters settle actively onto 0.0 or 1.0 limits.
- `sparsity_vs_accuracy.png`: Line chart mapping structural failure vs constraint aggression (lambda annotations).
- `report.md`: Dynamic generation of final analysis covering theoretical L1 intuitions combined with empirical conclusions.
