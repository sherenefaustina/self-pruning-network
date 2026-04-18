# Self-Pruning Neural Network

## Overview
This project implements a neural network that learns to prune itself during training using learnable gates.

## Key Idea
Each weight is multiplied by a learnable gate:
Final Weight = Weight × Sigmoid(Gate Score)
This allows the network to dynamically suppress unimportant weights during training, effectively performing structured pruning.

## Why L1 Encourages Sparsity
L1 regularization penalizes the sum of gate values. Since gate values lie between 0 and 1, minimizing L1 pushes many gates toward zero, effectively pruning weights.

## Experiment Setup

- Dataset: CIFAR-10
- Model: Feed-forward neural network with custom PrunableLinear layers
- Optimizer: Adam
- Learning Rate: 0.001
- Epochs: 10
- Batch Size: 64
- Regularization: L1 penalty on sigmoid gates

## Project Structure

- model.py → PrunableLinear layer and network definition  
- train.py → Training loop and experiments  
- utils.py → Loss functions and evaluation  
- README.md → Project documentation  

## Results

| Lambda | Test Accuracy (%) | Sparsity (%) |
|--------|------------------|-------------|
| 0.1    | 45.82            | 11.27       |
| 1.0    | 45.07            | 60.99       |
| 5.0    | 45.00            | 71.18       |

## Analysis

As the value of λ increases, the sparsity of the network increases significantly, while the accuracy remains relatively stable.

At λ = 0.1, only a small percentage of weights are pruned. As λ increases to 1.0 and 5.0, the model aggressively pushes gate values toward zero, resulting in a highly sparse network.

Interestingly, the accuracy does not degrade significantly, indicating that many of the pruned weights were not critical to the model's performance. This demonstrates the effectiveness of the self-pruning mechanism in identifying and removing redundant connections while preserving predictive capability.

## Note on Results

Due to the stochastic nature of training (random initialization and data shuffling), results may vary slightly across runs. However, the overall sparsity-accuracy trend remains consistent.

## Conclusion

The self-pruning neural network successfully learns to remove unnecessary weights during training using a gating mechanism and L1 regularization. The results demonstrate a clear sparsity-accuracy trade-off, validating the effectiveness of the approach.

## Gate Distribution
![Gate Distribution](gate_distribution.png)

## Sparsity vs Lambda
![Sparsity vs Lambda](sparsity_vs_lambda.png)

## Requirements

- Python 3.x
- PyTorch
- torchvision
- matplotlib

## How to Run

```bash
pip install -r requirements.txt
python train.py