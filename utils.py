import torch
from model import PrunableLinear

def sparsity_loss(model):
    loss = 0
    count = 0
    
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            loss += torch.sum(gates)
            count += gates.numel()
    
    return loss / count


def calculate_sparsity(model, threshold=1e-2):
    total = 0
    pruned = 0
    
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            
            total += gates.numel()
            pruned += (gates < threshold).sum().item()
    
    return (pruned / total) * 100


def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return 100 * correct / total