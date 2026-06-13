import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
transform=transforms.ToTensor()
train_dataset=datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset=datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)
print("Training Samples:", len(train_dataset))
print("Testing Samples:", len(test_dataset))

image,label=train_dataset[0]
print("Image Shape:", image.shape)
print("Label:", label)
#to divide into batches
train_loader=DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)
images, labels = next(iter(train_loader))

print(images.shape)
print(labels.shape)

#build Neural Network
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(784,128)
        self.fc2=nn.Linear(128,64)
        self.fc3=nn.Linear(64,10)
    def forward(self,x):
        x=x.view(-1,784)
        x=torch.relu(self.fc1(x))
        x=torch.relu(self.fc2(x))
        x=self.fc3(x)
        return x
model=MNISTNet()
print(model)
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(
    model.parameters(),
    lr=0.001

)
#training loop
epochs=5
for epoch in range(epochs):
    running_loss=0
    for images,labels in train_loader:
        optimizer.zero_grad()
        outputs=model(images)
        loss=criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        running_loss+=loss.item()
    print(f"Epoch[{epoch+1}/{epochs}] Loss:{running_loss/len(train_loader):.4f}")
#Accuracy
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Accuracy: {accuracy:.2f}%")