import torch
import torch.nn as nn

from utils.ExpConfigs import ExpConfigs


class Loss(nn.Module):
    def __init__(self, configs: ExpConfigs):
        super().__init__()
        self.future_weight = configs.ctflow_future_weight
        self.history_weight = configs.ctflow_history_weight
        self.direct_weight = configs.ctflow_direct_weight
        self.direct_loss_type = configs.ctflow_direct_loss
        self.flow_loss_type = configs.ctflow_flow_loss

    def _masked_mse(self, pred, true, mask):
        if pred is None or true is None or mask is None:
            return None

        residual = (pred - true) * mask
        denom = mask.sum()
        if float(denom.item()) <= 0:
            return residual.sum() * 0.0
        return (residual ** 2).sum() / denom

    def _masked_mae(self, pred, true, mask):
        if pred is None or true is None or mask is None:
            return None

        residual = (pred - true) * mask
        denom = mask.sum()
        if float(denom.item()) <= 0:
            return residual.sum() * 0.0
        return residual.abs().sum() / denom

    def _masked_smooth_l1(self, pred, true, mask):
        if pred is None or true is None or mask is None:
            return None

        loss = torch.nn.functional.smooth_l1_loss(pred, true, reduction="none")
        weighted = loss * mask
        denom = mask.sum()
        if float(denom.item()) <= 0:
            return weighted.sum() * 0.0
        return weighted.sum() / denom

    def _direct_loss(self, pred, true, mask):
        if self.direct_loss_type == "mse":
            return self._masked_mse(pred, true, mask)
        if self.direct_loss_type == "smooth_l1":
            return self._masked_smooth_l1(pred, true, mask)
        return self._masked_mae(pred, true, mask)

    def _flow_loss(self, pred, true, mask):
        if self.flow_loss_type == "mse":
            return self._masked_mse(pred, true, mask)
        if self.flow_loss_type == "smooth_l1":
            return self._masked_smooth_l1(pred, true, mask)
        return self._masked_mae(pred, true, mask)

    def forward(
        self,
        pred=None,
        true=None,
        mask=None,
        future_flow_pred=None,
        future_flow_target=None,
        future_flow_mask=None,
        history_flow_pred=None,
        history_flow_target=None,
        history_flow_mask=None,
        exp_stage=None,
        **kwargs
    ):
        if exp_stage == "val" and pred is not None and true is not None and mask is not None:
            val_loss = self._masked_mse(pred, true, mask)
            if val_loss is None:
                device = pred.device
                val_loss = torch.tensor(0.0, device=device)
            return {"loss": val_loss}

        device = None
        for tensor in [future_flow_pred, future_flow_target, future_flow_mask, history_flow_pred, history_flow_target, history_flow_mask, pred, true, mask]:
            if tensor is not None:
                device = tensor.device
                break

        if device is None:
            device = torch.device("cpu")

        total_loss = torch.tensor(0.0, device=device)

        direct_loss = self._direct_loss(pred, true, mask)
        if direct_loss is not None:
            total_loss = total_loss + self.direct_weight * direct_loss

        future_loss = self._flow_loss(future_flow_pred, future_flow_target, future_flow_mask)
        if future_loss is not None:
            total_loss = total_loss + self.future_weight * future_loss

        history_loss = self._flow_loss(history_flow_pred, history_flow_target, history_flow_mask)
        if history_loss is not None:
            total_loss = total_loss + self.history_weight * history_loss

        return {"loss": total_loss}
