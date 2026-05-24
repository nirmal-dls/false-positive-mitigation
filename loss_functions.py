

import torch
import torch.nn as nn


# ---------------- Base IoU -----------------
def bbox_iou(box1, box2, eps=1e-7):
 """Standard IoU for boxes in [x1, y1, x2, y2] format"""
 (x1, y1, x2, y2), (x1g, y1g, x2g, y2g) = box1.t(), box2.t()
 inter = (torch.min(x2, x2g) - torch.max(x1, x1g)).clamp(0) * \
 (torch.min(y2, y2g) - torch.max(y1, y1g)).clamp(0)
 union = (x2 - x1) * (y2 - y1) + (x2g - x1g) * (y2g - y1g) - inter + eps
 iou = inter / union
 return iou.clamp(0, 1)


# ---------------- GIoU -----------------
def giou_loss(pred, target, eps=1e-7):
 iou = bbox_iou(pred, target)
 x1, y1 = torch.min(pred[:, 0], target[:, 0]), torch.min(pred[:, 1], target[:, 1])
 x2, y2 = torch.max(pred[:, 2], target[:, 2]), torch.max(pred[:, 3], target[:, 3])
 area_c = (x2 - x1) * (y2 - y1) + eps
 union = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]) + \
 (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1]) - iou * area_c
 giou = iou - (area_c - union) / area_c
 return 1 - giou.mean()


# ---------------- DIoU -----------------
def diou_loss(pred, target, eps=1e-7)
 iou = bbox_iou(pred, target)
 px = ((pred[:, 0] + pred[:, 2]) / 2 - (target[:, 0] + target[:, 2]) / 2) ** 2
 py = ((pred[:, 1] + pred[:, 3]) / 2 - (target[:, 1] + target[:, 3]) / 2) ** 2
 cw = torch.max(pred[:, 2], target[:, 2]) - torch.min(pred[:, 0], target[:, 0])
 ch = torch.max(pred[:, 3], target[:, 3]) - torch.min(pred[:, 1], target[:, 1])
 c2 = cw ** 2 + ch ** 2 + eps
 return 1 - (iou - (px + py) / c2).mean()


# ---------------- CIoU -----------------
def ciou_loss(pred, target, eps=1e-7):
 iou = bbox_iou(pred, target)
 w1, h1 = pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1]
 w2, h2 = target[:, 2] - target[:, 0], target[:, 3] - target[:, 1]
 v = (4 / (torch.pi ** 2)) * torch.pow(torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps)), 2)
 with torch.no_grad():
 alpha = v / (1 - iou + v + eps)
 diou = diou_loss(pred, target, eps)
 return 1 - (iou - (px + py) / c2 - alpha * v).mean()


# ---------------- EIoU -----------------
def eiou_loss(pred, target, eps=1e-7):
 iou = bbox_iou(pred, target)
 cw = torch.max(pred[:, 2], target[:, 2]) - torch.min(pred[:, 0], target[:, 0])
 ch = torch.max(pred[:, 3], target[:, 3]) - torch.min(pred[:, 1], target[:, 1])
 w_diff = ((pred[:, 2] - pred[:, 0]) - (target[:, 2] - target[:, 0])) ** 2
 h_diff = ((pred[:, 3] - pred[:, 1]) - (target[:, 3] - target[:, 1])) ** 2
 return 1 - iou + (w_diff / (cw ** 2 + eps)) + (h_diff / (ch ** 2 + eps))


# ---------------- SIoU -----------------
def siou_loss(pred, target, eps=1e-7):
 iou = bbox_iou(pre
 px = ((pred[:, 0] + pred[:, 2]) / 2 - (target[:, 0] + target[:, 2]) / 2)
 py = ((pred[:, 1] + pred[:, 3]) / 2 - (target[:, 1] + target[:, 3]) / 2)
 sigma = torch.sqrt(px ** 2 + py ** 2)
 return 1 - iou + sigma.mean() / (iou + eps)



Evaluate Model with Each Loss function defined above
This code compares the five losses on the YOLOv8+SC3T model.
import torch
from ultralytics import YOLO
from ultralytics.yolo.utils import ops
from ultralytics.yolo.utils.bbr_losses import giou_loss, diou_loss, ciou_loss, eiou_loss, siou_loss
import matplotlib.pyplot as plt
import cv2

# Load model
model = YOLO("yolov8_sc3t.pt ") # yolov8 transformer model yolov8_sc3t.pt
# inference on test image
img_path = "test_image.jpg"
img = cv2.imread(img_path)
results = model.predict(img_path, imgsz=640, conf=0.25, device=0, verbose=False)
preds = results[0].boxes.xyxy.cpu()
gts = torch.tensor([[x1, y1, x2, y2] for _, _, x1, y1, x2, y2 in results[0].orig_shape]) # replace with your GT loader

loss_funcs = {
 "GIoU": giou_loss(preds, gts),
 "DIoU": diou_loss(preds, gts),
 "CIoU": ciou_loss(preds, gts),
 "EIoU": eiou_loss(preds, gts),
 "SIoU": siou_loss(preds, gts),
}


# Draw predicted vs GT boxes
img_disp = img.copy()
for (x1, y1, x2, y2) in preds:
 cv2.rectangle(img_disp, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
for (x1, y1, x2, y2) in gts:
 cv2.rectangle(img_disp, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)


# Display loss results
y_offset = 20
for k, v in loss_funcs.items():
 cv2.putText(img_disp, f"{k}: {v:.4f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
 y_offset += 25
cv2.imshow("Comparison", img_disp)
cv2.waitKey(0)
cv2.destroyAllWindows()
