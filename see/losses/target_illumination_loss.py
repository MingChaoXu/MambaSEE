"""Supervision for deployable target-illumination prediction."""

import torch
import torch.nn as nn
from torch.nn import functional as F

from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB


class TargetIlluminationGuidanceLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.prompt_weight = float(getattr(config, "prompt_weight", 1.0))
        self.map_weight = float(getattr(config, "map_weight", 0.5))
        self.smooth_weight = float(getattr(config, "smooth_weight", 0.1))
        self.low_pass_kernel = int(getattr(config, "low_pass_kernel", 15))
        if self.low_pass_kernel % 2 == 0:
            self.low_pass_kernel += 1
        self.eps = 1e-6

    @staticmethod
    def _luma(image):
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return (image[:, :3] * weights).sum(dim=1, keepdim=True)

    def _low_pass(self, image):
        padding = self.low_pass_kernel // 2
        image = F.pad(image, (padding, padding, padding, padding), mode="reflect")
        return F.avg_pool2d(image, self.low_pass_kernel, stride=1)

    @staticmethod
    def _smoothness(illumination):
        dx = torch.abs(illumination[:, :, :, 1:] - illumination[:, :, :, :-1]).mean()
        dy = torch.abs(illumination[:, :, 1:, :] - illumination[:, :, :-1, :]).mean()
        return dx + dy

    def forward(self, batch):
        target = batch[ELB.NL]
        predicted_prompt = batch["PRED_TARGET_PROMPT"]
        predicted_map = batch["PRED_TARGET_ILLUM_MAP"]

        target_prompt = target.mean(dim=(1, 2, 3), keepdim=True)
        target_map = self._low_pass(self._luma(target))
        if target_map.shape[-2:] != predicted_map.shape[-2:]:
            target_map = F.interpolate(
                target_map,
                size=predicted_map.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        prompt_loss = F.smooth_l1_loss(predicted_prompt, target_prompt)
        map_loss = torch.sqrt((predicted_map - target_map).pow(2) + self.eps).mean()
        smooth_loss = self._smoothness(predicted_map)
        return (
            self.prompt_weight * prompt_loss
            + self.map_weight * map_loss
            + self.smooth_weight * smooth_loss
        )


class TargetGlobalPromptGuidanceLoss(nn.Module):
    """Supervise the deployed prompt and both of its prediction branches."""

    def __init__(self, config):
        super().__init__()
        self.branch_weight = float(getattr(config, "branch_weight", 0.5))

    def forward(self, batch):
        target_prompt = batch[ELB.NL].mean(dim=(1, 2, 3), keepdim=True)
        global_loss = F.smooth_l1_loss(batch["PRED_TARGET_PROMPT"], target_prompt)
        map_loss = F.smooth_l1_loss(
            batch["PRED_TARGET_PROMPT_FROM_MAP"], target_prompt
        )
        feature_loss = F.smooth_l1_loss(
            batch["PRED_TARGET_PROMPT_FROM_FEATURE"], target_prompt
        )
        return global_loss + self.branch_weight * (map_loss + feature_loss)


class TargetPromptConsistencyGuidanceLoss(nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, batch):
        return F.l1_loss(
            batch["PRED_TARGET_PROMPT_FROM_MAP"],
            batch["PRED_TARGET_PROMPT_FROM_FEATURE"],
        )


class TargetIlluminationMapGuidanceLoss(nn.Module):
    """Match a smooth target intensity map whose mean equals the oracle prompt."""

    def __init__(self, config):
        super().__init__()
        self.low_pass_kernel = int(getattr(config, "low_pass_kernel", 15))
        if self.low_pass_kernel % 2 == 0:
            self.low_pass_kernel += 1
        self.smooth_weight = float(getattr(config, "smooth_weight", 0.1))
        self.eps = 1e-6

    def _low_pass(self, image):
        padding = self.low_pass_kernel // 2
        image = F.pad(image, (padding, padding, padding, padding), mode="reflect")
        return F.avg_pool2d(image, self.low_pass_kernel, stride=1)

    @staticmethod
    def _smoothness(illumination):
        dx = torch.abs(illumination[:, :, :, 1:] - illumination[:, :, :, :-1]).mean()
        dy = torch.abs(illumination[:, :, 1:, :] - illumination[:, :, :-1, :]).mean()
        return dx + dy

    def forward(self, batch):
        target_intensity = batch[ELB.NL].mean(dim=1, keepdim=True)
        target_map = self._low_pass(target_intensity)
        predicted_map = batch["PRED_TARGET_ILLUM_MAP"]
        if target_map.shape[-2:] != predicted_map.shape[-2:]:
            target_map = F.interpolate(
                target_map,
                size=predicted_map.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        map_loss = torch.sqrt((predicted_map - target_map).pow(2) + self.eps).mean()
        return map_loss + self.smooth_weight * self._smoothness(predicted_map)


class OutputMeanGuidanceLoss(nn.Module):
    """Directly penalize the absolute-brightness error exposed by normalized PSNR."""

    def __init__(self, config):
        super().__init__()

    def forward(self, batch):
        predicted_mean = batch[ELB.PRD].mean(dim=(1, 2, 3), keepdim=True)
        target_mean = batch[ELB.NL].mean(dim=(1, 2, 3), keepdim=True)
        return F.smooth_l1_loss(predicted_mean, target_mean)


class IlluminationFieldGuidanceLoss(nn.Module):
    """Supervise deployable source/target illumination and bidirectional gain."""

    def __init__(self, config):
        super().__init__()
        self.source_weight = float(getattr(config, "source_weight", 0.25))
        self.target_weight = float(getattr(config, "target_weight", 1.0))
        self.gain_weight = float(getattr(config, "gain_weight", 0.25))
        self.prompt_weight = float(getattr(config, "prompt_weight", 0.25))
        self.smooth_weight = float(getattr(config, "smooth_weight", 0.05))
        self.edge_lambda = float(getattr(config, "edge_lambda", 10.0))
        self.low_pass_kernel = int(getattr(config, "low_pass_kernel", 15))
        self.gain_max = float(getattr(config, "gain_max", 4.0))
        if self.low_pass_kernel % 2 == 0:
            self.low_pass_kernel += 1
        self.eps = 1e-6

    @staticmethod
    def _luma(image):
        batch, channels, height, width = image.shape
        if channels % 3 != 0:
            return image.mean(dim=1, keepdim=True)
        frames = image.reshape(batch, channels // 3, 3, height, width).mean(dim=1)
        weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        return (frames * weights).sum(dim=1, keepdim=True)

    def _low_pass(self, image):
        padding = self.low_pass_kernel // 2
        image = F.pad(image, (padding, padding, padding, padding), mode="reflect")
        return F.avg_pool2d(image, self.low_pass_kernel, stride=1)

    def _edge_aware_smoothness(self, gain, source_luma):
        gain_dx = torch.abs(gain[:, :, :, 1:] - gain[:, :, :, :-1])
        gain_dy = torch.abs(gain[:, :, 1:, :] - gain[:, :, :-1, :])
        image_dx = torch.abs(source_luma[:, :, :, 1:] - source_luma[:, :, :, :-1])
        image_dy = torch.abs(source_luma[:, :, 1:, :] - source_luma[:, :, :-1, :])
        return (
            (gain_dx * torch.exp(-self.edge_lambda * image_dx)).mean()
            + (gain_dy * torch.exp(-self.edge_lambda * image_dy)).mean()
        )

    def forward(self, batch):
        source_luma = self._low_pass(self._luma(batch[ELB.LL])).detach()
        target_luma = self._low_pass(self._luma(batch[ELB.NL])).detach()
        source_map = batch["SOURCE_ILLUM_MAP"]
        target_map = batch["PRED_TARGET_ILLUM_MAP"]
        gain = batch["PRED_GAIN_FIELD"]

        if source_luma.shape[-2:] != source_map.shape[-2:]:
            source_luma = F.interpolate(source_luma, source_map.shape[-2:], mode="bilinear", align_corners=False)
            target_luma = F.interpolate(target_luma, source_map.shape[-2:], mode="bilinear", align_corners=False)

        source_loss = torch.sqrt((source_map - source_luma).square() + self.eps).mean()
        target_loss = torch.sqrt((target_map - target_luma).square() + self.eps).mean()
        target_gain = (target_luma / source_luma.clamp_min(0.02)).clamp(
            1.0 / self.gain_max,
            self.gain_max,
        )
        gain_loss = F.smooth_l1_loss(
            torch.log(gain.clamp_min(self.eps)),
            torch.log(target_gain.clamp_min(self.eps)),
        )
        prompt_loss = F.smooth_l1_loss(
            batch["PRED_TARGET_PROMPT"],
            target_luma.mean(dim=(1, 2, 3), keepdim=True),
        )
        smooth_loss = self._edge_aware_smoothness(gain, source_luma)
        return (
            self.source_weight * source_loss
            + self.target_weight * target_loss
            + self.gain_weight * gain_loss
            + self.prompt_weight * prompt_loss
            + self.smooth_weight * smooth_loss
        )
