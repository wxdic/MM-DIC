import torch
import torch.nn.functional as F


def sequence_loss(flow_preds, flow_gt, valid, gamma=0.9, strain_weight=10):
    """
    Sequence loss for multi-scale displacement predictions.

    Supports predictions at mixed resolutions and adds a gradient (strain)
    term to the standard masked endpoint error.

    Args:
        flow_preds: list of displacement predictions, possibly at different
            resolutions (e.g. a 1/2-resolution stage followed by a
            full-resolution stage).
        flow_gt: ground-truth displacement field [B, 2, H, W].
        valid: valid-pixel mask [B, H, W] (1 = valid, 0 = border/padding).
        gamma: weight decay for later predictions in the sequence.
        strain_weight: weight of the gradient consistency term.
    """
    n_predictions = len(flow_preds)
    flow_loss = 0.0

    # Normalize the validity mask to [B, 1, H, W] float.
    if valid.dim() == 3:
        valid = valid.unsqueeze(1)
    valid = valid.float()
    
    # Number of valid pixels (epsilon avoids division by zero).
    num_valid = valid.sum() + 1e-6

    # Ground-truth shape.
    B, C, H, W = flow_gt.shape
    
    # Fixed Sobel operators for the displacement gradients.
    sobel_x = torch.tensor([[-1, 0, 1],
                            [-2, 0, 2],
                            [-1, 0, 1]], dtype=torch.float32, device=flow_gt.device)
    sobel_x = sobel_x.view(1, 1, 3, 3)  # [1, 1, 3, 3]
    
    sobel_y = torch.tensor([[-1, -2, -1],
                            [0, 0, 0],
                            [1, 2, 1]], dtype=torch.float32, device=flow_gt.device)
    sobel_y = sobel_y.view(1, 1, 3, 3)  # [1, 1, 3, 3]
    
    def compute_gradients(flow):
        """Return (u_x, u_y, v_x, v_y) for a displacement field."""
        u = flow[:, 0:1, :, :]  # [B, 1, H, W]
        v = flow[:, 1:2, :, :]  # [B, 1, H, W]
        
        # 'same' padding in spatial terms.
        u_x = F.conv2d(u, sobel_x, padding=1)  # u在x方向的梯度
        u_y = F.conv2d(u, sobel_y, padding=1)  # u在y方向的梯度
        v_x = F.conv2d(v, sobel_x, padding=1)  # v在x方向的梯度
        v_y = F.conv2d(v, sobel_y, padding=1)  # v在y方向的梯度
        
        return u_x, u_y, v_x, v_y

    # Ground-truth gradients are computed once.
    gt_u_x, gt_u_y, gt_v_x, gt_v_y = compute_gradients(flow_gt)

    for i in range(n_predictions):
        i_flow = flow_preds[i]
        
        # Later predictions receive larger weights.
        i_weight = gamma**(n_predictions - i - 1)

        # Upsample lower-resolution predictions and scale displacement values
        # so that they remain in full-resolution pixel units.
        if i_flow.shape[-2:] != flow_gt.shape[-2:]:
            scale_h = H / i_flow.shape[2]
            scale_w = W / i_flow.shape[3]
            
            i_flow = F.interpolate(i_flow, size=(H, W), mode='bilinear', align_corners=True)
            
            # Rescale the displacement magnitude after interpolation.
            i_flow[:, 0, :, :] *= scale_w  # u分量乘以宽度缩放因子
            i_flow[:, 1, :, :] *= scale_h  # v分量乘以高度缩放因子

        # Masked L1 endpoint error.
        i_epe_loss = (i_flow - flow_gt).abs()
        epe_loss_masked = (i_epe_loss * valid).sum() / num_valid
        
        # Gradient consistency loss.
        pred_u_x, pred_u_y, pred_v_x, pred_v_y = compute_gradients(i_flow)
        
        grad_loss = (pred_u_x - gt_u_x).abs() + \
                   (pred_u_y - gt_u_y).abs() + \
                   (pred_v_x - gt_v_x).abs() + \
                   (pred_v_y - gt_v_y).abs()
        
        # Apply the validity mask and normalize.
        grad_loss_masked = (grad_loss * valid).sum() / num_valid
        
        # Total loss.
        i_total_loss = epe_loss_masked + strain_weight * grad_loss_masked
        
        # Apply the sequence weight.
        flow_loss += i_weight * i_total_loss

    # Metrics use the final prediction, already at target resolution.
    with torch.no_grad():
        epe = torch.sum((i_flow - flow_gt) ** 2, dim=1).sqrt()
        epe = epe.view(-1)[valid.view(-1) > 0.5]
        
        epe_mean = epe.mean().item() if len(epe) > 0 else 0.0
        metrics = {
            'AEE': epe_mean,
            'epe': epe_mean,
            '1px': (epe > 1).float().mean().item() if len(epe) > 0 else 0.0,
            '3px': (epe > 3).float().mean().item() if len(epe) > 0 else 0.0,
            '5px': (epe > 5).float().mean().item() if len(epe) > 0 else 0.0,
        }

    return flow_loss, metrics
