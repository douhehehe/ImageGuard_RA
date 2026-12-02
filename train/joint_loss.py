"""ms-swift plugin implementing L = L_risk + 1.2 * L_explanation.

``prepare_joint_sft.py`` emits one risk answer and one explanation answer in
every sample.  Their message ``loss_scale`` values (1.0 and 2.0) are task
markers, not weights.  This plugin recomputes the unweighted token CE, averages
the two task losses separately, and then applies the paper's lambda.
"""

import torch

from swift.loss import BaseLoss, loss_map
from swift.trainers import per_token_loss_func


RISK_MARKER = 1.0
EXPLANATION_MARKER = 2.0
EXPLANATION_LAMBDA = 1.2


class RiskExplanationJointLoss(BaseLoss):
    """Task-normalized risk/explanation loss for paired mixed SFT samples."""

    def __call__(self, outputs, labels, *, num_items_in_batch=None, loss_scale=None, trainer=None, **kwargs):
        if trainer is not None and getattr(trainer.template, "sequence_parallel_size", 1) != 1:
            raise RuntimeError(
                "risk_explanation_joint requires sequence_parallel_size=1: "
                "its loss markers rely on ms-swift's standard causal shift"
            )
        token_loss = per_token_loss_func(outputs, labels)
        # ms-swift computes causal-LM CE against ``torch.roll(labels, -1)``
        # and returns one loss value for every original sequence position.
        # Use the same target layout for the masks below.  Slicing
        # ``labels[:, 1:]`` would instead produce B * (T - 1) entries and
        # cannot index the B * T per-token loss vector.
        shifted_labels = torch.roll(labels, shifts=-1, dims=-1)
        # ``roll`` wraps the first label to the final position.  That position
        # has no next-token target in causal LM training and must not enter
        # either task average.
        shifted_labels[:, -1] = -100
        active = shifted_labels.reshape(-1).ne(-100)

        # Validation is classification-only, so no task markers are present.
        if loss_scale is None:
            risk_loss = token_loss[active].mean()
            self._log(trainer, risk_loss, None)
            return risk_loss

        # In ms-swift's standard trainer path, loss_scale has already been
        # shifted with the causal targets and flattened before this callback.
        # Do not roll it again. Reject another layout rather than silently
        # assigning risk/explanation markers to the wrong next-token losses.
        if loss_scale.ndim != 1 or loss_scale.shape != token_loss.shape:
            raise RuntimeError(
                "joint loss requires an already shifted, flattened loss_scale "
                "with the same shape as token_loss; verify the ms-swift version"
            )
        markers = loss_scale.to(device=token_loss.device, dtype=token_loss.dtype)
        risk_mask = active & torch.isclose(markers, torch.as_tensor(RISK_MARKER, device=markers.device, dtype=markers.dtype))
        explanation_mask = active & torch.isclose(
            markers, torch.as_tensor(EXPLANATION_MARKER, device=markers.device, dtype=markers.dtype)
        )
        if not risk_mask.any():
            raise ValueError("joint training batch has no risk target tokens")
        risk_loss = token_loss[risk_mask].mean()

        # The held-out validation set is intentionally risk-only. Every training
        # sample, created by prepare_joint_sft.py, must contain both task terms.
        if not explanation_mask.any():
            if self.trainer.model.training:
                raise ValueError("joint training batch has no explanation target tokens")
            self._log(trainer, risk_loss, None)
            return risk_loss

        explanation_loss = token_loss[explanation_mask].mean()
        loss = risk_loss + EXPLANATION_LAMBDA * explanation_loss
        self._log(trainer, risk_loss, explanation_loss)
        return loss

    def _log(self, trainer, risk_loss, explanation_loss):
        if trainer is None or not hasattr(trainer, "custom_metrics"):
            return
        mode = "train" if trainer.model.training else "eval"
        metrics = trainer.custom_metrics[mode]
        metrics["risk_loss"].update(risk_loss.detach())
        if explanation_loss is not None:
            metrics["explanation_loss"].update(explanation_loss.detach())
            metrics["weighted_explanation_loss"].update(
                (EXPLANATION_LAMBDA * explanation_loss).detach()
            )


loss_map["risk_explanation_joint"] = RiskExplanationJointLoss
