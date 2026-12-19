from see.losses.loss_factory import MixedLoss
from see.losses.metric_factory import MixedMetric


def get_loss(config):
    return MixedLoss(config)


def get_metric(configs):
    return MixedMetric(configs)
