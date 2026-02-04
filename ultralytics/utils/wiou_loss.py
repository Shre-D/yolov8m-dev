import torch
import torch.nn as nn


class WIoUv3Loss(nn.Module):
    """
    Wise-IoU v3 Loss - Best performing version
    
    Features:
    - Dynamic non-monotonic focusing mechanism
    - Focuses on medium-quality anchor boxes
    - Reduces harmful gradients from outliers
    - Better performance on low-quality datasets (like road anomalies!)
    
    Args:
        monotonous: If False (default), uses dynamic non-monotonic focusing
                   If True, uses monotonic focusing (not recommended)
    """
    
    def __init__(self, monotonous=False):
        super().__init__()
        self.monotonous = monotonous
        self.iou_mean = 1.0  # Running mean for dynamic focusing
        self.momentum = 0.9   # EMA momentum
        
    def forward(self, pred_bboxes, target_bboxes):
        """
        Calculate WIoU loss
        
        Args:
            pred_bboxes: Predicted boxes [N, 4] (x1, y1, x2, y2)
            target_bboxes: Target boxes [N, 4] (x1, y1, x2, y2)
            
        Returns:
            loss: Scalar tensor
        """
        # Ensure inputs are valid
        if pred_bboxes.shape[0] == 0:
            return torch.tensor(0.0, device=pred_bboxes.device)
        
        # Calculate IoU
        iou = self._calculate_iou(pred_bboxes, target_bboxes)
        
        # Calculate DIoU (Distance IoU)
        diou = self._calculate_diou(pred_bboxes, target_bboxes, iou)
        
        # Apply dynamic focusing mechanism
        loss = self._apply_focusing(iou, diou)
        
        # Update running mean (for next batch)
        with torch.no_grad():
            batch_mean = iou.detach().mean().clamp(min=0.01)
            self.iou_mean = self.momentum * self.iou_mean + (1 - self.momentum) * batch_mean
        
        return loss.mean()
    
    def _calculate_iou(self, box1, box2):
        """Calculate IoU between boxes"""
        # Box coordinates
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, dim=-1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, dim=-1)
        
        # Intersection
        inter_x1 = torch.max(b1_x1, b2_x1)
        inter_y1 = torch.max(b1_y1, b2_y1)
        inter_x2 = torch.min(b1_x2, b2_x2)
        inter_y2 = torch.min(b1_y2, b2_y2)
        
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        
        # Union
        b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
        b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
        union_area = b1_area + b2_area - inter_area + 1e-7
        
        iou = inter_area.squeeze(-1) / union_area.squeeze(-1)
        return iou.clamp(min=0, max=1)
    
    def _calculate_diou(self, box1, box2, iou):
        """Calculate Distance IoU"""
        # Box coordinates
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, dim=-1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, dim=-1)
        
        # Center points
        b1_cx = (b1_x1 + b1_x2) / 2
        b1_cy = (b1_y1 + b1_y2) / 2
        b2_cx = (b2_x1 + b2_x2) / 2
        b2_cy = (b2_y1 + b2_y2) / 2
        
        # Center distance squared
        center_dist_sq = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2
        
        # Enclosing box diagonal squared
        enclose_x1 = torch.min(b1_x1, b2_x1)
        enclose_y1 = torch.min(b1_y1, b2_y1)
        enclose_x2 = torch.max(b1_x2, b2_x2)
        enclose_y2 = torch.max(b1_y2, b2_y2)
        
        enclose_diag_sq = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + 1e-7
        
        # DIoU = IoU - (center_distance^2 / diagonal^2)
        diou = iou - (center_dist_sq.squeeze(-1) / enclose_diag_sq.squeeze(-1))
        
        return diou
    
    def _apply_focusing(self, iou, diou):
        """
        Apply WIoU v3 dynamic non-monotonic focusing mechanism
        
        Key idea: 
        - High IoU boxes (iou > mean): reduce gradient (already good)
        - Low IoU boxes (iou < mean): reduce gradient (likely outliers)
        - Medium IoU boxes (iou ≈ mean): increase gradient (need attention)
        """
        if self.monotonous:
            # Monotonic: just focus on low IoU (like Focal Loss)
            focal_weight = (iou.detach() ** 2)
        else:
            # Non-monotonic: focus on medium IoU (WIoU v3)
            # Beta = current_iou / running_mean_iou
            beta = (iou.detach() / self.iou_mean).clamp(min=0.01, max=100)
            
            # Alpha = (beta - 1)^2
            # This is parabolic: peaks when beta=1 (iou ≈ mean)
            # Lower when beta >> 1 (high quality) or beta << 1 (outliers)
            alpha = torch.abs(beta - 1.0) ** 2
            
            focal_weight = alpha
        
        # Final loss
        loss = (1.0 - diou) * focal_weight
        
        return loss

