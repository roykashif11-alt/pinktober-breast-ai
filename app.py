import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

# --- 1. SETUP ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
data_dir = "./thermal_training"

# --- 2. IMPROVED TRANSFORMS (Stronger Augmentation) ---
thermal_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # Zoom in and out slightly
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Simulate different thermal cameras
        transforms.ToTensor(),
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]),
}

# --- 3. LOAD DATA ---
image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), thermal_transforms[x]) 
                  for x in ['train', 'val']}
dataloaders = {x: DataLoader(image_datasets[x], batch_size=16, shuffle=True, num_workers=0) 
               for x in ['train', 'val']}
class_names = image_datasets['train'].classes 
print(f"Classes: {class_names}")

# --- 4. MODEL SETUP (Fine-Tuning) ---
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2) # V2 is slightly better than V1

# Freeze early layers, but UNFREEZE the last block (layer4)
for name, param in model.named_parameters():
    if "layer4" not in name and "fc" not in name:
        param.requires_grad = False

# Replace the final layer
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
model = model.to(device)

# --- 5. LOSS & OPTIMIZER ---
criterion = nn.CrossEntropyLoss()
# Include both layer4 and fc parameters in the optimizer
optimizer = optim.AdamW([
    {'params': model.layer4.parameters(), 'lr': 1e-5}, # Smaller LR for pre-trained layers
    {'params': model.fc.parameters(), 'lr': 1e-4}      # Larger LR for the new classifier
])

# Learning Rate Scheduler: Reduce LR if val loss doesn't improve for 3 epochs
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

# --- 6. TRAINING LOOP ---
num_epochs = 25 # Increased epochs
best_acc = 0.0
patience_counter = 0
early_stop_patience = 7 # Stop training if no improvement for 7 epochs

for epoch in range(num_epochs):
    print(f'\nEpoch {epoch+1}/{num_epochs}')
    print('-' * 10)

    for phase in ['train', 'val']:
        if phase == 'train':
            model.train()
        else:
            model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == 'train'):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(image_datasets[phase])
        epoch_acc = running_corrects.double() / len(image_datasets[phase])

        print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        # Save the best model and update scheduler during validation
        if phase == 'val':
            scheduler.step(epoch_loss) # Adjust learning rate based on val loss
            
            if epoch_acc > best_acc:
                best_acc = epoch_acc
                torch.save(model.state_dict(), 'thermal_model_resnet.pth')
                print("=> Saved best model")
                patience_counter = 0
            else:
                patience_counter += 1

    # Early stopping check
    if patience_counter >= early_stop_patience:
        print(f"\nEarly stopping triggered after {epoch+1} epochs. No improvement in validation accuracy.")
        break

print(f'\nTraining Complete! Best val Acc: {best_acc:.4f}')
