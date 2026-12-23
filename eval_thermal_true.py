import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

device = torch.device("cpu")

# Load the trained thermal ResNet50 model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("thermal_model_resnet.pth", map_location=device))
model.to(device).eval()

# Same validation preprocessing used in training
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

eval_dir = "./thermal_training/val"
dataset = datasets.ImageFolder(eval_dir, eval_tf)
loader = DataLoader(dataset, batch_size=16, shuffle=False)

print(f"Evaluating on : {eval_dir}")
print(f"Classes       : {dataset.classes} (0=normal, 1=sick)")
print(f"Total images  : {len(dataset)}")

y_true, y_pred, y_prob_sick = [], [], []

with torch.no_grad():
    for inputs, labels in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)

        preds = torch.argmax(probs, dim=1).cpu().numpy()
        probs_np = probs.cpu().numpy()

        y_pred.extend(preds)
        y_true.extend(labels.numpy())
        y_prob_sick.extend(probs_np[:, 1])  # probability of class 1 (sick)

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob_sick = np.array(y_prob_sick)

# Confusion matrix elements (class 1 = sick/positive)
tp = int(np.sum((y_true == 1) & (y_pred == 1)))
tn = int(np.sum((y_true == 0) & (y_pred == 0)))
fp = int(np.sum((y_true == 0) & (y_pred == 1)))
fn = int(np.sum((y_true == 1) & (y_pred == 0)))

total = tp + tn + fp + fn
acc = (tp + tn) / total * 100 if total else 0.0
prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
spec = tn / (tn + fp) * 100 if (tn + fp) else 0.0
f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

# ROC-AUC via rank statistic (Mann-Whitney U)
pos_scores = y_prob_sick[y_true == 1]
neg_scores = y_prob_sick[y_true == 0]
if len(pos_scores) and len(neg_scores):
    comparisons = pos_scores[:, None] > neg_scores[None, :]
    ties = pos_scores[:, None] == neg_scores[None, :]
    auc = (np.sum(comparisons) + 0.5 * np.sum(ties)) / (len(pos_scores) * len(neg_scores)) * 100
else:
    auc = 0.0

print("\n================ TRUE THERMAL EVALUATION ================")
print(f"Accuracy    : {acc:.2f}%")
print(f"Precision   : {prec:.2f}%")
print(f"Recall      : {rec:.2f}%")
print(f"Specificity : {spec:.2f}%")
print(f"F1-Score    : {f1:.2f}%")
print(f"ROC-AUC     : {auc:.2f}%")
print("\nConfusion Matrix:")
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print("[[TN FP]\n [FN TP]] =")
print(np.array([[tn, fp], [fn, tp]]))
print("=========================================================\n")

metrics = {
    "thermal_accuracy": round(acc, 2),
    "thermal_precision": round(prec, 2),
    "thermal_recall": round(rec, 2),
    "thermal_specificity": round(spec, 2),
    "thermal_f1": round(f1, 2),
    "thermal_roc_auc": round(auc, 2),
    "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    "num_eval_images": total
}

with open("thermal_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Saved real evaluation metrics to thermal_metrics.json")