import torch
import torch.nn as nn
import torch.optim as optim

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("CUDA not available, using CPU")
print()

# Set random seed for reproducibility
torch.manual_seed(42)

# Generate synthetic data
# Let's say we have n_samples and n_features
n_samples = 100
n_features = 5

# True parameter vector 'a' that we want to learn
a_true = torch.randn(n_features, 1).to(device)
print("True vector a:")
print(a_true.squeeze())

# Generate random input matrix X
X = torch.randn(n_samples, n_features).to(device)

# Generate target y = X @ a
y = X @ a_true

# Create a linear layer without bias to learn 'a'
# Linear layer: y = Wx where W is the weight matrix
# In our case, we want to learn 'a' such that y = X @ a
# So our linear layer takes n_features inputs and outputs 1 value
model = nn.Linear(n_features, 1, bias=False).to(device)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
n_epochs = 1000
for epoch in range(n_epochs):
    # Forward pass
    y_pred = model(X)

    # Compute loss
    loss = criterion(y_pred, y)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Print progress
    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.6f}')

# Get the learned parameter 'a'
# Note: Linear layer stores weights as (out_features, in_features)
# So we need to transpose to get 'a'
a_learned = model.weight.T.detach()

print("\nTrue vector a:")
print(a_true.squeeze())
print("\nLearned vector a:")
print(a_learned.squeeze())
print("\nDifference:")
print((a_true - a_learned).squeeze())
print(f"\nMean Squared Error: {torch.mean((a_true - a_learned)**2).item():.8f}")
