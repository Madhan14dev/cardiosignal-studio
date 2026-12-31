import torch


# =====================================================
# SAFE DIVISION
# =====================================================

def safe_div(numerator, denominator):
    return numerator / (denominator + 1e-8)


# =====================================================
# CONFUSION MATRIX
# =====================================================

def compute_confusion_matrix(pred, target, num_classes):

    pred = pred.view(-1)
    target = target.view(-1)

    mask = (target >= 0) & (target < num_classes)

    pred = pred[mask]
    target = target[mask]

    cm = torch.zeros((num_classes, num_classes), device=pred.device)

    for t, p in zip(target, pred):
        cm[t.long(), p.long()] += 1

    return cm


# =====================================================
# IoU (PER CLASS + MEAN)
# =====================================================

def compute_iou(pred, target, num_classes):

    cm = compute_confusion_matrix(pred, target, num_classes)

    intersection = torch.diag(cm)
    union = cm.sum(1) + cm.sum(0) - intersection

    iou = safe_div(intersection, union)

    mean_iou = iou.mean()

    return iou, mean_iou


# =====================================================
# PRECISION / RECALL / F1 (PER CLASS)
# =====================================================

def compute_prf(pred, target, num_classes):

    cm = compute_confusion_matrix(pred, target, num_classes)

    tp = torch.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    return precision, recall, f1


# =====================================================
# QRS F1 (CRITICAL METRIC)
# =====================================================

def compute_qrs_f1(pred, target, qrs_class):

    pred = (pred == qrs_class)
    target = (target == qrs_class)

    tp = (pred & target).sum().float()
    fp = (pred & ~target).sum().float()
    fn = (~pred & target).sum().float()

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)

    f1 = safe_div(2 * precision * recall, precision + recall)

    return precision, recall, f1


# =====================================================
# BOUNDARY ERROR (ADVANCED — OPTIONAL BUT IMPORTANT)
# =====================================================

def compute_boundary_error(pred, target):

    pred_edges = torch.diff(pred.float(), dim=1).abs()
    target_edges = torch.diff(target.float(), dim=1).abs()

    pred_idx = pred_edges.nonzero(as_tuple=True)[1]
    target_idx = target_edges.nonzero(as_tuple=True)[1]

    if len(pred_idx) == 0 or len(target_idx) == 0:
        return torch.tensor(0.0, device=pred.device)

    dist = torch.abs(pred_idx.unsqueeze(1) - target_idx.unsqueeze(0))

    return dist.min(dim=1)[0].float().mean()


# =====================================================
# METRIC AGGREGATOR (FOR VALIDATION LOOP)
# =====================================================

class SegmentationMetrics:

    def __init__(self, num_classes, qrs_class):
        self.num_classes = num_classes
        self.qrs_class = qrs_class

        self.reset()

    def reset(self):
        self.total_cm = None
        self.total_boundary = 0
        self.count = 0

    def update(self, pred, target):

        cm = compute_confusion_matrix(pred, target, self.num_classes)

        if self.total_cm is None:
            self.total_cm = cm
        else:
            self.total_cm += cm

        # boundary (optional cost)
        self.total_boundary += compute_boundary_error(pred, target)
        self.count += 1

    def compute(self):

        cm = self.total_cm

        tp = torch.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        intersection = tp
        union = cm.sum(1) + cm.sum(0) - tp
        iou = safe_div(intersection, union)

        mean_iou = iou.mean()
        qrs_f1 = f1[self.qrs_class]

        boundary = self.total_boundary / max(self.count, 1)

        return {
            "iou_per_class": iou.cpu(),
            "mean_iou": mean_iou.item(),
            "precision": precision.cpu(),
            "recall": recall.cpu(),
            "f1_per_class": f1.cpu(),
            "qrs_f1": qrs_f1.item(),
            "boundary_error": boundary.item()
        }