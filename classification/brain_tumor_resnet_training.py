# 📦 Basic Imports
import os
import zipfile
import random
import shutil
import torch
import torchvision

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import transforms, datasets, models
from torch import nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ⚙️ Device Setup and Reproducibility
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

# 📂 Unzip Dataset
zip_path = "/content/brain-mri-images-for-brain-tumor-detection.zip"
data_path = "/content/BrainTumorData"

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(data_path)

# 🖼️ Image Transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# 📁 Load Dataset and Split into Train/Test
dataset = datasets.ImageFolder(os.path.join(data_path, "brain_tumor_dataset"), transform=transform)
class_to_idx = dataset.class_to_idx
idx_to_class = {v: k for k, v in class_to_idx.items()}

train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 🧠 Load Pretrained Model (ResNet18)
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
model = model.to(device)

# 🎯 Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 🏋️ Training Loop
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)

    model.eval()
    test_preds, test_labels_out = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            test_preds.extend(preds)
            test_labels_out.extend(labels.numpy())

    acc = accuracy_score(test_labels_out, test_preds)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {avg_loss:.4f} - Test Acc: {acc:.4f}")

# ✅ Final Evaluation
model.eval()
correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = 100 * correct / total
print(f"Final Test Accuracy: {test_acc:.2f}%")

# 📊 Classification Report and Confusion Matrix
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=idx_to_class.values()))

cm = confusion_matrix(all_labels, all_preds)
labels = [idx_to_class[i] for i in range(len(idx_to_class))]

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# 💾 Save Model
accuracy = 92.16
model_path = f"/content/model_resnet_acc_{accuracy:.2f}.pth"
torch.save(model.state_dict(), model_path)
print(f"Model saved at {model_path}")
