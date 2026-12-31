import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    classification_report,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    f1_score,
    brier_score_loss,
    precision_score
)

def compute_score(metrics):
    """
    Higher is better
    """
    pos = metrics["pos_sim"]
    neg = metrics["neg_sim"]
    std = metrics["std"]

    # Penalize collapse and poor separation
    score = pos - neg

    # Strong penalty if variance collapses
    if std < 0.5:
        score -= 1.0

    return score
    
def compute_ssl_metrics(z1, z2):
    with torch.no_grad():
        # Normalize (safety)
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Positive similarity
        pos_sim = (z1 * z2).sum(dim=1).mean()

        # Negative similarity (shuffle)
        z2_shuffled = z2[torch.randperm(z2.size(0))]
        neg_sim = (z1 * z2_shuffled).sum(dim=1).mean()

        # Alignment
        alignment = (z1 - z2).norm(dim=1).mean()

        # Uniformity (approx)
        sq_pdist = torch.pdist(z1, p=2).pow(2)
        uniformity = torch.exp(-sq_pdist).mean()

        # Embedding std
        std = z1.std(dim=0).mean()

    return {
        "pos_sim": pos_sim.item(),
        "neg_sim": neg_sim.item(),
        "align": alignment.item(),
        "uniform": uniformity.item(),
        "std": std.item()
    }
# ---------------------------------------------------
# Threshold Search
# ---------------------------------------------------
def find_best_threshold(y_true, y_prob):
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 100):
        y_pred = (y_prob > t).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


# ---------------------------------------------------
# Validation
# ---------------------------------------------------
def validate_murmur_model(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    y_true, y_prob = [], []

    with torch.no_grad():
        for wav, y in loader:
            B, W, T = wav.shape
            wav = wav.view(B * W, T)
            y = y.unsqueeze(1).repeat(1, W).view(-1)
            wav = wav.to(device)   
            y = y.to(device)
            logits = model(wav)
            loss = loss_fn(logits, y)
            total_loss += loss.item()

            prob = torch.softmax(logits, dim=1)[:, 1]
            y_true.extend(y.cpu().numpy())
            y_prob.extend(prob.cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    best_t = find_best_threshold(y_true, y_prob)
    y_pred = (y_prob > best_t).astype(int)

    avg_loss = total_loss / len(loader)
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    print(
        f"Val Loss: {avg_loss:.4f} | "
        f"Balanced Acc: {bal_acc:.4f} | "
        f"Best T: {best_t:.2f}"
    )

    return avg_loss, bal_acc


# ---------------------------------------------------
# Sensitivity @ Specificity
# ---------------------------------------------------
def sensitivity_at_specificity(y_true, y_prob, target_spec=0.85):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1 - fpr

    idx = np.where(specificity >= target_spec)[0]

    if len(idx) == 0:
        return None, None

    best_idx = idx[-1]
    return tpr[best_idx], thresholds[best_idx]


# ---------------------------------------------------
# Calibration Plot
# ---------------------------------------------------
def plot_calibration(y_true, y_prob, n_bins=10):
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )

    brier = brier_score_loss(y_true, y_prob)

    plt.figure()
    plt.plot(prob_pred, prob_true, marker="o", label="Model")
    plt.plot([0, 1], [0, 1], "--", label="Perfect calibration")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title(f"Calibration Curve (Brier={brier:.4f})")
    plt.legend()
    plt.grid(True)
    plt.show()

    print("Brier score:", round(brier, 4))


# ---------------------------------------------------
# Full Evaluation
# ---------------------------------------------------
def evaluate_murmur_model(model, loader, device, target_spec=0.85):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for wav, y in loader:
            wav = wav.to(device)
            logits = model(wav)
            prob = torch.softmax(logits, dim=1)[:, 1]
            wav = wav.to(device)   
            y_true.extend(y.numpy())
            y_prob.extend(prob.cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    best_f1_t = find_best_threshold(y_true, y_prob)
    y_pred_f1 = (y_prob > best_f1_t).astype(int)

    print("\n===== F1-OPTIMAL THRESHOLD EVALUATION =====")
    print(f"Optimal threshold (F1): {best_f1_t:.3f}")
    print(classification_report(y_true, y_pred_f1, digits=4))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred_f1))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))

    print("\n===== CALIBRATION =====")
    plot_calibration(y_true, y_prob)

    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1 - fpr

    valid = np.where(specificity >= target_spec)[0]

    if len(valid) == 0:
        print(f"\nSensitivity @ {int(target_spec*100)}% specificity: NOT ACHIEVABLE")
        return

    idx = valid[-1]
    clinical_t = thresholds[idx]
    sens = tpr[idx]

    y_pred_clinical = (y_prob > clinical_t).astype(int)

    print("\n===== CLINICAL OPERATING POINT =====")
    print(f"Target specificity: {int(target_spec*100)}%")
    print(f"Operating threshold: {clinical_t:.3f}")
    print(f"Sensitivity @ {int(target_spec*100)}% spec: {sens:.3f}")
    print(
        "Precision @ clinical point:",
        precision_score(y_true, y_pred_clinical)
    )

    cm = confusion_matrix(y_true, y_pred_clinical)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix @ {int(target_spec*100)}% Specificity")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar()

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.show()

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall Curve")
    plt.show()

#---------------------------------------------------
# EVALUATION FUNCTION
# ---------------------------------------------------   
def evaluate_model(model, loader, device, threshold=0.5):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for wav, y in loader:
            wav = wav.to(device)

            logits = model(wav)
            prob = torch.softmax(logits, dim=1)[:, 1]

            y_true.extend(y.numpy())
            y_prob.extend(prob.detach().cpu().numpy())

    y_true = np.array(y_true)
    y_prob = np.array(y_prob)

    y_pred = (y_prob > threshold).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # ROC curve data
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_prob)

    # Calibration (Brier score)
    brier = brier_score_loss(y_true, y_prob)

    # Find optimal threshold (F1-optimal)
    best_f1, best_t = 0.0, 0.5
    for t in np.linspace(0.05, 0.95, 100):
        pred_t = (y_prob > t).astype(int)
        f1 = f1_score(y_true, pred_t)
        if f1 > best_f1:
            best_f1, best_t = f1, t

    # Sensitivity at target specificity (e.g., 85%)
    sens_85, thresh_85, spec_85 = sensitivity_at_specificity(y_true, y_prob, target_spec=0.85)
    sens_90, thresh_90, spec_90 = sensitivity_at_specificity(y_true, y_prob, target_spec=0.90)

    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc,
        "f1_score": f1_score(y_true, y_pred),
        "confusion_matrix": cm,
        "brier_score": brier,
        "optimal_threshold": best_t,
        "optimal_f1": best_f1,
        "sensitivity_85": sens_85,
        "threshold_85": thresh_85,
        "specificity_85": spec_85,
        "sensitivity_90": sens_90,
        "threshold_90": thresh_90,
        "specificity_90": spec_90,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": roc_thresholds.tolist()},
        "pr_curve": {"precision": precision.tolist(), "recall": recall.tolist(), "thresholds": pr_thresholds.tolist()},
        "classification_report": classification_report(y_true, y_pred, digits=4)
    }

