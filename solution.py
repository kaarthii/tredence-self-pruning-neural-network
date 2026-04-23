"""
solution.py
Self-Pruning Neural Network on CIFAR-10.
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List

# Hyperparameters and Constants
BATCH_SIZE = 128
NUM_WORKERS = 2
EPOCHS = 60
LEARNING_RATE = 5e-4
LAMBDAS = [1e-3, 5e-3, 1e-2]
SPARSITY_THRESHOLD = 1e-2

# Part 1: Custom PrunableLinear Layer
class PrunableLinear(nn.Module):
    """
    A custom prunable linear layer that learns to prune itself during training.
    """
    def __init__(self, in_features: int, out_features: int):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # weights and bias (standard params)
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty(out_features))
        
        # learnable gate parameter (same shape as weights)
        self.gate_scores = nn.Parameter(torch.empty((out_features, in_features)))
        
        self.reset_parameters()
        
    def reset_parameters(self):
        """
        Initializes weights, biases, and gate parameters.
        """
        # Initialize weight mirroring PyTorch's nn.Linear kaiming_uniform_
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        
        # Initialize bias mirroring PyTorch's nn.Linear uniform_
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate_scores to Normal(mean=-2, std=0.01)
        nn.init.normal_(self.gate_scores, mean=-2.0, std=0.01)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass applying gates to weights dynamically.
        """
        # Apply sigmoid to gate_scores (differentiable threshold block)
        gates = torch.sigmoid(self.gate_scores)
        
        # Compute pruned weights
        pruned_weights = self.weight * gates
        
        # Compute output using F.linear
        output = F.linear(x, pruned_weights, self.bias)
        
        return output

# Part 2: Neural Network Architecture
class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        # CNN Feature Extractor (standard layers, not prunable)
        # These extract spatial features from 32x32 images
        self.features = nn.Sequential(
            # Block 1: 3 -> 64 channels
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),        # 32x32 -> 16x16
            nn.Dropout2d(0.1),
            
            # Block 2: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),        # 16x16 -> 8x8
            nn.Dropout2d(0.1),
            
            # Block 3: 128 -> 256 channels
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2))  # 8x8 -> 2x2
        )
        # Output of features: 256 * 2 * 2 = 1024 features
        
        # Prunable Classifier Head (self-pruning mechanism)
        self.fc1 = PrunableLinear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.4)
        self.fc3 = PrunableLinear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = PrunableLinear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, 3, 32, 32) - DO NOT flatten before this
        x = self.features(x)           # CNN feature extraction
        x = x.view(x.size(0), -1)      # Flatten to (batch_size, 1024)
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x
        
    def get_all_gates(self) -> torch.Tensor:
        """
        Aggregates output from all linear gates in network for the global sparsity loss calculation.
        """
        gates_list = []
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).flatten()
                gates_list.append(gates)
        return torch.cat(gates_list)

# Part 4: Data Loading
def load_data() -> Tuple[DataLoader, DataLoader]:
    """
    Configures CIFAR-10 data loaders.
    """
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010)
        )
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010))
    ])
    
    # Download dataset directly implicitly via PyTorch helper
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=test_transform)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    return train_loader, test_loader

def mixup_data(x, y, alpha=0.2, device='cpu'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# Part 5: Training Loop
def train_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                lambda_sparsity: float, device: torch.device,
                epochs: int = EPOCHS, lr: float = LEARNING_RATE) -> Tuple[List[float], List[float]]:
    """
    Trains the SelfPruningNet with combined L1+CE targets.
    """
    # Adam optimizer covering ALL model parameters
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=5)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=55, eta_min=1e-5)
    scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[5])
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    history_train_loss = []
    history_test_acc = []
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            
            data, target_a, target_b, lam = mixup_data(
                data, target, alpha=0.2, device=device
            )
            outputs = model(data)
            ce_loss = mixup_criterion(
                criterion, outputs, target_a, target_b, lam
            )
            
            # Compute sparsity objective via L1
            sparsity_loss = torch.sum(model.get_all_gates())
            
            # Combine
            loss = ce_loss + lambda_sparsity * sparsity_loss
            
            # Retroactively apply optimization
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item() * data.size(0)
            
        scheduler.step()
        
        avg_train_loss = total_loss / len(train_loader.dataset)
        history_train_loss.append(avg_train_loss)
        
        # Test Evaluation phase
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        test_acc = 100.0 * correct / total
        history_test_acc.append(test_acc)
        
        print(f"Epoch [{epoch}/{epochs}] - Train Loss: {avg_train_loss:.4f} - Test Accuracy: {test_acc:.2f}%")
        
    return history_train_loss, history_test_acc

# Part 6: Evaluation & Sparsity Calculation
def evaluate_sparsity(model: nn.Module, threshold: float = SPARSITY_THRESHOLD) -> float:
    """
    Assesses global sparsity limits inside the network.
    """
    model.eval()
    with torch.no_grad():
        all_gates = model.get_all_gates()
        total_count = all_gates.numel()
        pruned_count = (all_gates < threshold).sum().item()
        
        sparsity_pct = (pruned_count / total_count) * 100.0
        
        print(f"Total Weights: {total_count}")
        print(f"Pruned Weights (gate < {threshold}): {pruned_count}")
        print(f"Global Sparsity Level: {sparsity_pct:.2f}%")
        
    return sparsity_pct

# Part 8: Plotting
def plot_gate_distribution(gate_values: np.ndarray, filename: str = "gate_distribution.png"):
    """
    Creates a histogram showing the active/pruned divergence of gates inside the network.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(gate_values, bins=100, range=(0, 1), color='blue', alpha=0.7)
    plt.title("Gate Value Distribution (λ=1e-3)")
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_sparsity_tradeoff(lambdas: List[float], sparsities: List[float], accuracies: List[float], filename: str = "sparsity_vs_accuracy.png"):
    """
    Plots the relationship identifying how aggressive pruning damages raw predictive power.
    """
    plt.figure(figsize=(8, 6))
    plt.plot(sparsities, accuracies, marker='o', linestyle='-', color='r', linewidth=2)
    
    # Annotate markers mapping to Lambda values
    for i, lam in enumerate(lambdas):
        plt.annotate(f"λ={lam:.0e}", (sparsities[i], accuracies[i]), textcoords="offset points", xytext=(0,10), ha='center')
        
    plt.title("Sparsity vs Accuracy Trade-off")
    plt.xlabel("Sparsity Level (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Main Block
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading data...")
    train_loader, test_loader = load_data()
    
    results = [] # Store tuple of (sparsity, accuracy, gates)
    
    for lam in LAMBDAS:
        print("="*60)
        print(f"Starting Experiment | Lambda: {lam}")
        print("="*60)
        
        # Fresh model setup for each run
        model = SelfPruningNet().to(device)
        
        # Train Network
        train_model(model, train_loader, test_loader, lam, device)
        
        # Evaluation parameters
        print("\nEvaluating network limits...")
        sparsity_pct = evaluate_sparsity(model)
        
        # Perform final test accurate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
                
        final_accuracy = 100.0 * correct / total
        
        # Collect gate arrays exactly
        with torch.no_grad():
            final_gates = model.get_all_gates().cpu().numpy()
            
        results.append((sparsity_pct, final_accuracy, final_gates))
    
    # Extract structural results for plotting logic
    sparsities = [r[0] for r in results]
    accuracies = [r[1] for r in results]
    
    # Save the results dictionary to results.json
    results_dict = {}
    for lam, r in zip(LAMBDAS, results):
        results_dict[str(lam)] = {
            "sparsity": float(r[0]),
            "accuracy": float(r[1]),
            "gates": r[2].tolist()
        }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    print("results.json successfully generated and saved.")
    
    # Gate Distribution generation - strict reliance on Lambda=1e-3 (index 1)
    plot_gate_distribution(results[1][2], "gate_distribution.png")
    print("gate_distribution.png saved.")
    
    # Trade-off curve generation
    plot_sparsity_tradeoff(LAMBDAS, sparsities, accuracies, "sparsity_vs_accuracy.png")
    print("sparsity_vs_accuracy.png saved.")

    print("\nAll experiments successfully concluded. Project complete.")
