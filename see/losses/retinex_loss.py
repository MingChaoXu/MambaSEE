import torch
import torch.nn as nn
from torch.nn import functional as F

from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB


class RetinexDecompositionGuidanceLoss(nn.Module):
    """Weak physical supervision for source decomposition and target illumination."""

    def __init__(self, config):
        super().__init__()
        self.source_weight = float(getattr(config, "source_weight", 0.25))
        self.enhanced_weight = float(getattr(config, "enhanced_weight", 1.0))
        self.reconstruction_weight = float(getattr(config, "reconstruction_weight", 0.25))
        self.smooth_weight = float(getattr(config, "smooth_weight", 0.05))
        self.low_pass_kernel = int(getattr(config, "low_pass_kernel", 15))
        if self.low_pass_kernel % 2 == 0:
            self.low_pass_kernel += 1
        self.eps = 1e-6

    def _low_pass(self, image):
        padding = self.low_pass_kernel // 2
        mode = "reflect" if min(image.shape[-2:]) > padding else "replicate"
        image = F.pad(image, (padding, padding, padding, padding), mode=mode)
        return F.avg_pool2d(image, self.low_pass_kernel, stride=1)

    @staticmethod
    def _smoothness(illumination, guide):
        illumination_dx = torch.abs(illumination[:, :, :, 1:] - illumination[:, :, :, :-1])
        illumination_dy = torch.abs(illumination[:, :, 1:, :] - illumination[:, :, :-1, :])
        guide_dx = torch.abs(guide[:, :, :, 1:] - guide[:, :, :, :-1])
        guide_dy = torch.abs(guide[:, :, 1:, :] - guide[:, :, :-1, :])
        return (
            (illumination_dx * torch.exp(-10.0 * guide_dx)).mean()
            + (illumination_dy * torch.exp(-10.0 * guide_dy)).mean()
        )

    def _charbonnier(self, prediction, target):
        return torch.sqrt((prediction - target).square() + self.eps).mean()

    def forward(self, batch):
        source_rgb = batch[ELB.LL]
        source_illumination_target = torch.maximum(
            source_rgb,
            self._low_pass(source_rgb),
        ).detach()
        target_illumination = self._low_pass(batch[ELB.NL]).detach()
        source_illumination = batch["RETINEX_SOURCE_ILLUMINATION"]
        enhanced_illumination = batch["RETINEX_ENHANCED_ILLUMINATION"]
        reflectance = batch["RETINEX_REFLECTANCE"]
        illumination_rgb = batch["RETINEX_SOURCE_ILLUMINATION_RGB"]

        source_loss = self._charbonnier(source_illumination, source_illumination_target)
        enhanced_loss = self._charbonnier(enhanced_illumination, target_illumination)
        reconstruction_loss = self._charbonnier(reflectance * illumination_rgb, batch[ELB.LL])
        smooth_loss = self._smoothness(source_illumination, source_illumination_target)
        smooth_loss = smooth_loss + self._smoothness(enhanced_illumination, target_illumination)
        return (
            self.source_weight * source_loss
            + self.enhanced_weight * enhanced_loss
            + self.reconstruction_weight * reconstruction_loss
            + self.smooth_weight * smooth_loss
        )


class TargetIlluminationSelfSupervisedLoss(nn.Module):
    """Match enhanced source illumination to a detached target-SCI prediction."""

    def __init__(self, config):
        super().__init__()
        self.eps = 1e-6
        
    def _charbonnier(self, prediction, target):
        return torch.sqrt((prediction - target).square() + self.eps).mean()
    
    def forward(self, batch):
        enhanced_illumination = batch["RETINEX_ENHANCED_ILLUMINATION"]
        target_illumination = batch.get("RETINEX_TARGET_ILLUMINATION")
        if target_illumination is None:
            return enhanced_illumination.sum() * 0.0
        return self._charbonnier(enhanced_illumination, target_illumination.detach())
