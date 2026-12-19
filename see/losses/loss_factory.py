from absl.logging import info
from torch import nn
from torch.nn.modules.loss import _Loss

from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB
from see.losses.image_loss import (
    BaryIRContrastiveLoss,
    BaryIRMSELoss,
    BaryIROrthogonalityLoss,
    BaryIRPotentialLoss,
    ColorConstancyRegularization,
    ExposureControlRegularization,
    GradientLoss,
    IlluminationFrequencyRegularization,
    IlluminationSmoothnessRegularization,
    L1Loss,
    L1CharbonnierLoss,
    MSELoss,
    SEEMoreSampleConstraint,
    SpatialConsistencyLoss,
    SSIMLoss,
    TemporalDifferenceLoss,
)
from see.losses.target_illumination_loss import (
    IlluminationFieldGuidanceLoss,
    OutputMeanGuidanceLoss,
    TargetGlobalPromptGuidanceLoss,
    TargetIlluminationGuidanceLoss,
    TargetIlluminationMapGuidanceLoss,
    TargetPromptConsistencyGuidanceLoss,
)
from see.losses.retinex_loss import (
    RetinexDecompositionGuidanceLoss,
    TargetIlluminationSelfSupervisedLoss,
)


def get_single_loss(config):
    if config.NAME == "l1_loss":
        return L1Loss()
    elif config.NAME == "mse_loss":
        return MSELoss()
    elif config.NAME == "l1_charbonnier_loss":
        return L1CharbonnierLoss()
    elif config.NAME == "gradient_loss":
        return GradientLoss()
    elif config.NAME == "temporal_difference_loss":
        return TemporalDifferenceLoss(
            pred_key=getattr(config, "pred_key", "PRD_SEQUENCE"),
            target_key=getattr(config, "target_key", "NL_SEQUENCE"),
        )
    elif config.NAME == "ssim_loss":
        return SSIMLoss()
    elif config.NAME == "spatial_consistency_selfconstraints":
        return SpatialConsistencyLoss()
    elif config.NAME == "color_constancy_regularization":
        return ColorConstancyRegularization()
    elif config.NAME == "exposure_control_regularization":
        return ExposureControlRegularization(config.smoothing_kernal_size, config.expected_exposure_mean)
    elif config.NAME == "illumination_smoothness_regularization":
        return IlluminationSmoothnessRegularization()
    elif config.NAME == "illumination_frequency_regularization":
        return IlluminationFrequencyRegularization(config)
    elif config.NAME == "target_illumination_guidance":
        return TargetIlluminationGuidanceLoss(config)
    elif config.NAME == "illumination_field_guidance":
        return IlluminationFieldGuidanceLoss(config)
    elif config.NAME == "target_global_prompt_guidance":
        return TargetGlobalPromptGuidanceLoss(config)
    elif config.NAME == "target_prompt_consistency_guidance":
        return TargetPromptConsistencyGuidanceLoss(config)
    elif config.NAME == "target_illumination_map_guidance":
        return TargetIlluminationMapGuidanceLoss(config)
    elif config.NAME == "output_mean_guidance":
        return OutputMeanGuidanceLoss(config)
    elif config.NAME == "retinex_decomposition_guidance":
        return RetinexDecompositionGuidanceLoss(config)
    elif config.NAME == "target_illumination_self_supervised":
        return TargetIlluminationSelfSupervisedLoss(config)
    elif config.NAME == "see_net_more-sample-constraints":
        return SEEMoreSampleConstraint(config)
    elif config.NAME == "baryir_mse_loss":
        return BaryIRMSELoss()
    elif config.NAME == "baryir_orthogonality_loss":
        return BaryIROrthogonalityLoss()
    elif config.NAME == "baryir_contrastive_loss":
        return BaryIRContrastiveLoss(getattr(config, "temperature", 0.07))
    elif config.NAME == "baryir_potential_loss":
        return BaryIRPotentialLoss()
    else:
        raise ValueError(f"Unknown loss: {config.NAME}")


class EventLowLightBatchLoss(_Loss):
    def __init__(self, configs):
        super(EventLowLightBatchLoss, self).__init__()
        self.loss_or_regularization = configs.NAME.lower().split("_")[-1]
        self.loss = get_single_loss(configs)

    def forward(self, batch):
        if self.loss.__class__.__name__ == "TemporalDifferenceLoss":
            return self.loss(batch)
        if self.loss_or_regularization == "loss":
            return self.loss(batch[ELB.NL], batch[ELB.PRD])
        elif self.loss_or_regularization == "selfconstraints":
            return self.loss(batch[ELB.LL], batch[ELB.PRD])
        elif self.loss_or_regularization == "regularization":
            if self.loss.__class__.__name__ == "IlluminationFrequencyRegularization":
                return self.loss(batch)
            return self.loss(batch[ELB.PRD])
        elif self.loss_or_regularization == "more-sample-constraints":
            return self.loss(batch[ELB.NL], batch[ELB.SSR], batch[ELB.LL], batch[ELB.NLR], batch[ELB.NLR_EP])
        elif self.loss_or_regularization in ["mse", "orthogonality", "contrastive", "potential"]:
            # BaryIR losses operate on the full batch (latent features stored in batch)
            return self.loss(batch)
        else:
            return self.loss(batch)


class MixedLoss(_Loss):
    def __init__(self, configs):
        super(MixedLoss, self).__init__()
        self.loss = []
        self.weight = []
        self.criterion = nn.ModuleList()
        for item in configs:
            self.loss.append(item.NAME)
            self.weight.append(item.WEIGHT)
            self.criterion.append(EventLowLightBatchLoss(item))
        info(f"Init Mixed Loss: {configs}")

    def forward(self, batch):
        name_to_loss = []
        total = 0
        for n, w, fun in zip(self.loss, self.weight, self.criterion):
            tmp = fun(batch)
            name_to_loss.append((n, tmp))
            total = total + tmp * w
        return total, name_to_loss
