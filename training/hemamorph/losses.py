from __future__ import annotations

import math

import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather
import torch.nn.functional as F


def cosine_scheduler(
    start: float,
    end: float,
    epochs: int,
    steps_per_epoch: int,
    warmup_epochs: int = 0,
    warmup_start: float = 0.0,
) -> list[float]:
    if epochs <= 0:
        raise ValueError("epochs must be > 0")
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be > 0")
    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be >= 0")
    if warmup_epochs > epochs:
        raise ValueError("warmup_epochs cannot exceed epochs")

    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch
    schedule: list[float] = []
    if warmup_steps > 0:
        if warmup_steps == 1:
            schedule.append(start)
        else:
            schedule.extend(
                warmup_start + i * (start - warmup_start) / (warmup_steps - 1)
                for i in range(warmup_steps)
            )
    remaining = total_steps - len(schedule)
    if remaining == 1:
        schedule.append(end)
    elif remaining > 1:
        for i in range(remaining):
            value = end + 0.5 * (start - end) * (1 + math.cos(math.pi * i / (remaining - 1)))
            schedule.append(value)
    return schedule


def _distributed_sum_and_count(
    local_sum: torch.Tensor,
    local_count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    global_sum = local_sum.clone()
    global_count = local_count.clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
    return global_sum, global_count


class DINOLoss(nn.Module):
    def __init__(
        self,
        out_dim: int,
        epochs: int,
        teacher_temp: float = 0.04,
        warmup_teacher_temp: float = 0.04,
        warmup_teacher_temp_epochs: int = 0,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

        warmup = [
            warmup_teacher_temp + i * (teacher_temp - warmup_teacher_temp) / max(1, warmup_teacher_temp_epochs)
            for i in range(warmup_teacher_temp_epochs)
        ]
        steady = [teacher_temp for _ in range(max(0, epochs - warmup_teacher_temp_epochs))]
        self.teacher_temp_schedule = warmup + steady

    def forward(
        self,
        student_output: list[torch.Tensor],
        teacher_output: list[torch.Tensor],
        epoch: int,
    ) -> torch.Tensor:
        student_out = [output / self.student_temp for output in student_output]
        temp = self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)]
        teacher_out = [F.softmax((output - self.center) / temp, dim=-1).detach() for output in teacher_output]

        total_loss = 0.0
        n_loss_terms = 0
        for teacher_index, teacher_view in enumerate(teacher_out):
            for student_index, student_view in enumerate(student_out):
                if teacher_index == student_index:
                    continue
                total_loss = total_loss + torch.sum(-teacher_view * F.log_softmax(student_view, dim=-1), dim=-1).mean()
                n_loss_terms += 1
        total_loss = total_loss / n_loss_terms
        self.update_center(teacher_output)
        return total_loss

    @torch.no_grad()
    def update_center(self, teacher_output: list[torch.Tensor]) -> None:
        if not teacher_output:
            raise ValueError("teacher_output must contain at least one view")
        local_sum = sum((output.float().sum(dim=0, keepdim=True) for output in teacher_output))
        local_count = local_sum.new_tensor(sum(output.shape[0] for output in teacher_output))
        global_sum, global_count = _distributed_sum_and_count(local_sum, local_count)
        if global_count.item() == 0:
            return
        batch_center = global_sum / global_count
        self.center.mul_(self.center_momentum).add_(
            batch_center.to(dtype=self.center.dtype),
            alpha=1 - self.center_momentum,
        )


class KoLeoLoss(nn.Module):
    """Kozachenko-Leonenko entropy regularizer used by DINOv3 on CLS features."""

    def __init__(self) -> None:
        super().__init__()
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    @staticmethod
    def pairwise_nearest_neighbors(x: torch.Tensor) -> torch.Tensor:
        dots = torch.mm(x, x.t())
        n = x.shape[0]
        dots.view(-1)[:: n + 1].fill_(-1)
        _, indices = torch.max(dots, dim=1)
        return indices

    def forward(self, student_output: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        if student_output.ndim != 2:
            raise ValueError("KoLeoLoss expects a [batch, features] tensor")
        if student_output.shape[0] < 2:
            return student_output.sum() * 0.0
        device_type = student_output.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            student_output = F.normalize(student_output.float(), eps=eps, p=2, dim=-1)
            indices = self.pairwise_nearest_neighbors(student_output)
            distances = self.pdist(student_output, student_output[indices])
            return -torch.log(distances + eps).mean()


class KoLeoLossDistributed(nn.Module):
    """Distributed KoLeo variant that searches nearest neighbors across all ranks."""

    def __init__(self, topk: int = 1) -> None:
        super().__init__()
        if topk < 1:
            raise ValueError("topk must be >= 1")
        self.topk = topk
        self.pdist = nn.PairwiseDistance(2, eps=1e-8)

    @staticmethod
    def _all_gather_with_grad(x: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return x
        gathered = all_gather(x)
        return torch.cat(gathered, dim=0)

    def forward(self, student_output: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        if student_output.ndim != 2:
            raise ValueError("KoLeoLossDistributed expects a [batch, features] tensor")
        device_type = student_output.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            student_output = F.normalize(student_output.float(), eps=eps, p=2, dim=-1)
            all_student_output = F.normalize(self._all_gather_with_grad(student_output).float(), eps=eps, p=2, dim=-1)

            global_batch = all_student_output.shape[0]
            available_neighbors = max(0, global_batch - 1)
            if global_batch <= 1:
                return student_output.sum() * 0.0
            if self.topk > available_neighbors:
                raise ValueError(
                    f"topk={self.topk} requested, but only {available_neighbors} neighbors "
                    f"are available in the global batch of {global_batch} samples"
                )

            dots = torch.mm(student_output, all_student_output.t())
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                local_batch = student_output.shape[0]
                world_size = dist.get_world_size()
                if global_batch != local_batch * world_size:
                    raise ValueError("Distributed KoLeo requires equal local batch sizes on every rank")
                self_indices = rank * local_batch + torch.arange(local_batch, device=dots.device)
            else:
                self_indices = torch.arange(student_output.shape[0], device=dots.device)

            self_mask = torch.zeros_like(dots, dtype=torch.bool)
            self_mask[torch.arange(student_output.shape[0], device=dots.device), self_indices] = True
            dots = dots.masked_fill(self_mask, float("-inf"))

            _, indices = torch.topk(dots, dim=1, k=self.topk)
            student_expanded = student_output.unsqueeze(1).expand(-1, self.topk, -1).reshape(-1, student_output.shape[-1])
            neighbor_features = all_student_output[indices].reshape(-1, all_student_output.shape[-1])
            distances = self.pdist(student_expanded, neighbor_features)
            return -torch.log(distances + eps).mean()


class iBOTPatchLoss(nn.Module):
    """Patch-level teacher-student loss for global crops without local crops."""

    def __init__(self, patch_out_dim: int, student_temp: float = 0.1, center_momentum: float = 0.9) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, 1, patch_out_dim))

    @torch.no_grad()
    def teacher_probs(self, teacher_patch_logits: torch.Tensor, teacher_temp: float) -> torch.Tensor:
        return F.softmax((teacher_patch_logits - self.center) / teacher_temp, dim=-1).detach()

    def forward(
        self,
        student_patch_logits: torch.Tensor,
        teacher_patch_probs: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_views(
            [student_patch_logits],
            [teacher_patch_probs],
            [patch_mask],
        )

    def forward_views(
        self,
        student_patch_logits: list[torch.Tensor],
        teacher_patch_probs: list[torch.Tensor],
        patch_masks: list[torch.Tensor],
    ) -> torch.Tensor:
        if not student_patch_logits:
            raise ValueError("student_patch_logits must contain at least one view")
        if not (
            len(student_patch_logits) == len(teacher_patch_probs) == len(patch_masks)
        ):
            raise ValueError("student logits, teacher probabilities, and masks must have the same number of views")

        numerator = student_patch_logits[0].sum() * 0.0
        local_count = numerator.detach().clone()
        for view_index, (student_logits, teacher_probs, patch_mask) in enumerate(
            zip(student_patch_logits, teacher_patch_probs, patch_masks)
        ):
            if student_logits.shape != teacher_probs.shape:
                raise ValueError(f"view {view_index}: student and teacher shapes must match")
            if patch_mask.shape != student_logits.shape[:-1]:
                raise ValueError(f"view {view_index}: mask shape must match the token dimensions")

            per_token_loss = torch.sum(
                -teacher_probs.detach().float()
                * F.log_softmax(student_logits.float() / self.student_temp, dim=-1),
                dim=-1,
            )
            mask = patch_mask.to(device=student_logits.device, dtype=per_token_loss.dtype)
            numerator = numerator + torch.sum(per_token_loss * mask)
            local_count = local_count + mask.sum()

        global_count = local_count.detach().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        if global_count.item() == 0:
            return numerator

        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        # DDP averages gradients across ranks. Scaling each local numerator by
        # world_size/global_count makes that average equal the global token mean.
        return numerator * world_size / global_count

    @torch.no_grad()
    def update_center(self, teacher_patch_logits: list[torch.Tensor]) -> None:
        if not teacher_patch_logits:
            raise ValueError("teacher_patch_logits must contain at least one view")
        local_sum = sum(
            (logits.float().reshape(-1, logits.shape[-1]).sum(dim=0, keepdim=True) for logits in teacher_patch_logits)
        )
        local_count = local_sum.new_tensor(
            sum(logits.numel() // logits.shape[-1] for logits in teacher_patch_logits)
        )
        global_sum, global_count = _distributed_sum_and_count(local_sum, local_count)
        if global_count.item() == 0:
            return
        batch_center = (global_sum / global_count).unsqueeze(0)
        self.center.mul_(self.center_momentum).add_(
            batch_center.to(dtype=self.center.dtype),
            alpha=1 - self.center_momentum,
        )


class GramLoss(nn.Module):
    """MSE between student and teacher patch-token Gram matrices."""

    def __init__(
        self,
        apply_norm: bool = True,
        remove_neg: bool = False,
        remove_only_teacher_neg: bool = False,
    ) -> None:
        super().__init__()
        if remove_neg and remove_only_teacher_neg:
            raise ValueError("remove_neg and remove_only_teacher_neg are mutually exclusive.")
        self.apply_norm = apply_norm
        self.remove_neg = remove_neg
        self.remove_only_teacher_neg = remove_only_teacher_neg
        self.mse_loss = nn.MSELoss()

    def forward(self, output_feats: torch.Tensor, target_feats: torch.Tensor, img_level: bool = True) -> torch.Tensor:
        if img_level and (output_feats.ndim != 3 or target_feats.ndim != 3):
            raise ValueError("img_level=True expects tensors shaped [B, N, D].")
        if output_feats.shape != target_feats.shape:
            raise ValueError("student and teacher feature shapes must match")

        # Casting to float32 is insufficient inside an outer autocast context:
        # eligible matmuls would still run in the autocast dtype. Keep the
        # relation objective, including signed similarities, entirely in FP32.
        with torch.autocast(device_type=output_feats.device.type, enabled=False):
            output_feats = output_feats.float()
            target_feats = target_feats.detach().float()
            if self.apply_norm:
                output_feats = F.normalize(output_feats, dim=-1)
                target_feats = F.normalize(target_feats, dim=-1)

            if not img_level and output_feats.ndim == 3:
                output_feats = output_feats.flatten(0, 1)
            if not img_level and target_feats.ndim == 3:
                target_feats = target_feats.flatten(0, 1)

            if output_feats.ndim not in (2, 3) or target_feats.ndim != output_feats.ndim:
                raise ValueError("GramLoss expects [N, D] or [B, N, D] feature tensors")

            token_count = output_feats.shape[-2]
            feature_dim = output_feats.shape[-1]
            if not self.remove_neg and not self.remove_only_teacher_neg and token_count > feature_dim:
                # ||SS^T-TT^T||_F^2 = ||S^TS||_F^2 + ||T^TT||_F^2
                #                          - 2||S^TT||_F^2.
                # This preserves the dense objective while allocating D x D matrices.
                student_cov = output_feats.transpose(-1, -2) @ output_feats
                teacher_cov = target_feats.transpose(-1, -2) @ target_feats
                cross_cov = output_feats.transpose(-1, -2) @ target_feats
                squared_frobenius = (
                    student_cov.square().sum(dim=(-2, -1))
                    + teacher_cov.square().sum(dim=(-2, -1))
                    - 2.0 * cross_cov.square().sum(dim=(-2, -1))
                )
                # The exact Frobenius square is non-negative. Round-off in the
                # trace identity can produce a tiny negative residue when the
                # two relations are nearly identical; clamp only that final
                # scalar, never the signed pairwise similarities.
                squared_frobenius = squared_frobenius.clamp_min(0.0)
                return (squared_frobenius / float(token_count * token_count)).mean()

            student_sim = torch.matmul(output_feats, output_feats.transpose(-1, -2))
            target_sim = torch.matmul(target_feats, target_feats.transpose(-1, -2))

            if self.remove_neg:
                student_sim = student_sim.clamp_min(0.0)
                target_sim = target_sim.clamp_min(0.0)
            elif self.remove_only_teacher_neg:
                target_negative = target_sim < 0
                target_sim = target_sim.clamp_min(0.0)
                student_sim = student_sim.masked_fill((student_sim < 0) & target_negative, 0.0)

            return self.mse_loss(student_sim, target_sim)
