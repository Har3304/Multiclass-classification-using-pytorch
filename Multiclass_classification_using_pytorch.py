#8. Putting it all together with a multiclass classification problem
#8.1 Creating a toy multiclass data

#Import dependencies
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

#1. Create data
N_SAMPLES=1000
RANDOM_SEED=42
NUM_FEATURES=2
NUM_CLASSES=4

X_blobs, y_blobs=make_blobs(n_samples=N_SAMPLES, n_features=NUM_FEATURES, centers=NUM_CLASSES, cluster_std=1.5, random_state=RANDOM_SEED)

#2. Turn data into tensors
X_blobs=torch.from_numpy(X_blobs).type(torch.float)
y_blobs=torch.from_numpy(y_blobs).type(torch.float)

#3. Split data into training and test sets
X_train, X_test, y_train, y_test=train_test_split(X_blobs, y_blobs, test_size=0.2, random_state=RANDOM_SEED)

#4. Visualize (plot data)
plt.figure(figsize=(10,7))
plt.scatter(X_blobs[:,0], X_blobs[:,1], c=y_blobs, cmap=plt.cm.RdYlBu)

## 8.2 Building a multi-class classification model in pytorch
class BlobModel(nn.Module):
  def __init__(self, input_features, output_features, hidden_units=8):
    super().__init__()
    self.linear_layer_stack=nn.Sequential(
        nn.Linear(in_features=input_features, out_features=hidden_units),
        nn.ReLU(),
        nn.Linear(in_features=hidden_units, out_features=hidden_units),
        nn.ReLU(),
        nn.Linear(in_features=hidden_units, out_features=hidden_units))
  def forward(self, x):
    return self.linear_layer_stack(x)


##Creating plot decision boundary function
import numpy as np
import matplotlib.pyplot as plt
import torch

def plot_decision_boundary(model, X, y, device="cpu"):
    # Make numpy arrays (in case X, y are tensors)
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    # Set min and max values + some padding
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    # Step size in the mesh
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Make predictions across the mesh grid
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_tensor = torch.from_numpy(grid).float().to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(grid_tensor)
        preds = torch.softmax(logits, dim=1).argmax(dim=1)

    Z = preds.cpu().numpy().reshape(xx.shape)

    # Plot contour and training examples
    plt.contourf(xx, yy, Z, alpha=0.6, cmap=plt.cm.RdYlBu)
    plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap=plt.cm.RdYlBu, edgecolors="k")
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())


#Create an instance of the model and sent it to the target device
model_4=BlobModel(input_features=NUM_FEATURES, output_features=NUM_CLASSES).to(device)
##8.3 Create a loss function and an optimizer

loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(params=model_4.parameters(), lr=0.01)
epochs=1000

##8.4 Build a trainig loop
#Fit the multiclass model to the data
torch.manual_seed(42)
torch.cuda.manual_seed(42)

#set number of epochs
epochs=1000

#Put the data to the target device
X_train, y_train = X_train.float().to(device), y_train.long().to(device).squeeze()
X_test, y_test = X_test.float().to(device), y_test.long().to(device).squeeze()

#Loop through the data
for e in range(epochs):
  ##Training
  model_4.train()

  #1. Forward pass
  y_logits=model_4(X_train)
  
  
  y_pred=torch.softmax(y_logits.type(torch.float), dim=1).argmax(dim=1)
  #2. Calculate the loss
  loss=loss_fn(y_logits, y_train)
  acc=accuracy_fn(y_true=y_train, y_pred=y_pred)

  optimizer.zero_grad()

  loss.backward()

  optimizer.step()

  ##Testing
  model_4.eval()
  with torch.inference_mode():
    test_logits=model_4(X_test)
    test_pred=torch.softmax(test_logits, dim=1).argmax(dim=1)
    test_loss=loss_fn(test_logits, y_test)
    test_acc=accuracy_fn(y_true=y_test, y_pred=test_pred)
  #Print out what's happening
  if e%100==0:
    print(f'Epoch: {e} | Loss: {loss:.5f} | Acc: {acc:.5f} | Test Loss: {test_loss:.5f} | Test Acc: {test_acc:.5f}')

##Making predictions
model_4.eval()
with torch.inference_mode():
  y_logits=model_4(X_test)
  y_pred=torch.softmax(y_logits, dim=1).argmax(dim=1)
y_pred

plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.title('Train')
plot_decision_boundary(model_4, X_train, y_train) 
plt.subplot(1,2,2)
plt.title('Test')
plot_decision_boundary(model_4, X_test, y_test) 
