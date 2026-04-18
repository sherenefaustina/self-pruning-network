import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from model import PrunableNet
from utils import sparsity_loss, calculate_sparsity, evaluate

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
transform = transforms.Compose([
    transforms.ToTensor()
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

# Training function
def train_model(lambda_val):
    print(f"\nTraining with lambda = {lambda_val}\n")
    
    model = PrunableNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10

    for epoch in range(epochs):
        model.train()
        
        running_loss = 0
        
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            ce_loss = criterion(outputs, labels)
            sp_loss = sparsity_loss(model)
            
            loss = ce_loss + lambda_val * sp_loss
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss:.4f}")

    accuracy = evaluate(model, testloader, device)
    sparsity = calculate_sparsity(model)

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Sparsity: {sparsity:.2f}%")

    return model, accuracy, sparsity


# Run experiments
lambdas = [0.1, 1.0, 5.0]

results = []

for lam in lambdas:
    model, acc, sp = train_model(lam)
    results.append((lam, acc, sp))

# Plot gate distribution (for last model)
all_gates = []

for module in model.modules():
    if hasattr(module, "gate_scores"):
        gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy()
        all_gates.extend(gates.flatten())

plt.hist(all_gates, bins=50)
plt.title("Gate Value Distribution")
plt.xlabel("Gate Value")
plt.ylabel("Frequency")
plt.savefig("gate_distribution.png")
plt.show()

# Print results table
print("\nFinal Results:")
print("Lambda | Accuracy | Sparsity")
for r in results:
    print(f"{r[0]} | {r[1]:.2f}% | {r[2]:.2f}%")

# Plot Sparsity vs Lambda
lambdas_plot = [r[0] for r in results]
sparsities_plot = [r[2] for r in results]

plt.figure()    
plt.plot(lambdas_plot, sparsities_plot, marker='o')
plt.xlabel("Lambda")
plt.ylabel("Sparsity (%)")
plt.title("Sparsity vs Lambda")
plt.savefig("sparsity_vs_lambda.png")
plt.show()  # optional