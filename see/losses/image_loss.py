import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.nn.modules.loss import _Loss


class L1Loss(_Loss):
    def __init__(self):
        super(L1Loss, self).__init__()

    def forward(self, x, y):
        return F.l1_loss(x, y)


class MSELoss(_Loss):
    def __init__(self):
        super(MSELoss, self).__init__()

    def forward(self, x, y):
        return F.mse_loss(x, y)


class L1CharbonnierLoss(_Loss):
    def __init__(self):
        super(L1CharbonnierLoss, self).__init__()
        self.eps = 1e-6

    def forward(self, x, y):
        diff = torch.add(x, -y)
        diff_sq = diff * diff
        error = torch.sqrt(diff_sq + self.eps)
        loss = torch.mean(error)
        return loss


class GradientLoss(_Loss):
    def __init__(self):
        super(GradientLoss, self).__init__()

    def forward(self, i, j):
        b, c, h, w = i.shape
        idx = torch.abs(i[:, :, :, 1:] - i[:, :, :, : w - 1])
        idy = torch.abs(i[:, :, 1:, :] - i[:, :, : h - 1, :])
        jdx = torch.abs(j[:, :, :, 1:] - j[:, :, :, : w - 1])
        jdy = torch.abs(j[:, :, 1:, :] - j[:, :, : h - 1, :])
        loss = torch.mean(torch.abs(idx - jdx)) + torch.mean(torch.abs(idy - jdy))
        return loss


class TemporalDifferenceLoss(_Loss):
    """EvLight++-style temporal fidelity loss on frame differences."""

    def __init__(self, pred_key="PRD_SEQUENCE", target_key="NL_SEQUENCE"):
        super(TemporalDifferenceLoss, self).__init__()
        self.pred_key = pred_key
        self.target_key = target_key

    @staticmethod
    def _as_sequence(x):
        if x.dim() == 5:
            return x
        if x.dim() == 4 and x.shape[1] % 3 == 0:
            bsz, channels, height, width = x.shape
            return x.view(bsz, channels // 3, 3, height, width)
        raise ValueError(f"Expected [B,T,3,H,W] or [B,3T,H,W], got {tuple(x.shape)}.")

    def forward(self, batch):
        if self.pred_key not in batch:
            raise KeyError(f"Missing {self.pred_key}; temporal loss requires model sequence predictions.")
        if self.target_key not in batch:
            raise KeyError(f"Missing {self.target_key}; temporal loss requires target frame sequence.")
        pred = self._as_sequence(batch[self.pred_key])
        target = self._as_sequence(batch[self.target_key]).to(pred.device)
        if pred.shape != target.shape:
            raise ValueError(
                f"Temporal prediction/target shape mismatch: "
                f"{tuple(pred.shape)} vs {tuple(target.shape)}."
            )
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        return F.l1_loss(pred_diff, target_diff)


# Selfconstraints


class SpatialConsistencyLoss(nn.Module):
    def __init__(self):
        super(SpatialConsistencyLoss, self).__init__()

        kernel_lf = torch.tensor([[[[0, 0, 0], [-1, 1, 0], [0, 0, 0]]]], dtype=torch.float32)
        kernel_rt = torch.tensor([[[[0, 0, 0], [0, 1, -1], [0, 0, 0]]]], dtype=torch.float32)
        kernel_up = torch.tensor([[[[0, -1, 0], [0, 1, 0], [0, 0, 0]]]], dtype=torch.float32)
        kernel_dn = torch.tensor([[[[0, 0, 0], [0, 1, 0], [0, -1, 0]]]], dtype=torch.float32)

        self.weight_lf = nn.Parameter(kernel_lf, requires_grad=False)
        self.weight_rt = nn.Parameter(kernel_rt, requires_grad=False)
        self.weight_up = nn.Parameter(kernel_up, requires_grad=False)
        self.weight_dn = nn.Parameter(kernel_dn, requires_grad=False)
        self.pool = nn.AvgPool2d(4)

    def forward(self, original, enhanced):
        b, c, h, w = original.shape
        original_mean = torch.mean(original, dim=1, keepdim=True)
        enhanced_mean = torch.mean(enhanced, dim=1, keepdim=True)
        original_pool = self.pool(original_mean)
        enhanced_pool = self.pool(enhanced_mean)

        D_org_lf = F.conv2d(original_pool, self.weight_lf, padding=1)
        D_org_rt = F.conv2d(original_pool, self.weight_rt, padding=1)
        D_org_up = F.conv2d(original_pool, self.weight_up, padding=1)
        D_org_dn = F.conv2d(original_pool, self.weight_dn, padding=1)

        D_enh_lf = F.conv2d(enhanced_pool, self.weight_lf, padding=1)
        D_enh_rt = F.conv2d(enhanced_pool, self.weight_rt, padding=1)
        D_enh_up = F.conv2d(enhanced_pool, self.weight_up, padding=1)
        D_enh_dn = F.conv2d(enhanced_pool, self.weight_dn, padding=1)

        D_lf = torch.pow(D_org_lf - D_enh_lf, 2)
        D_rt = torch.pow(D_org_rt - D_enh_rt, 2)
        D_up = torch.pow(D_org_up - D_enh_up, 2)
        D_dn = torch.pow(D_org_dn - D_enh_dn, 2)

        E = D_lf + D_rt + D_up + D_dn
        E = E.mean()
        return E


# More Sample Constraints


class SEEMoreSampleConstraint(nn.Module):
    def __init__(self, config):
        super(SEEMoreSampleConstraint, self).__init__()
        self.config = config
        self.slw = config.spatial_loss_weight
        self.ecw = config.exposure_constancy_weight
        self.ccw = config.color_constancy_weight
        self.isw = config.ill_smooth_weight

        self.spatial_loss = SpatialConsistencyLoss()
        self.color_constancy = ColorConstancyRegularization()
        self.ill_smooth = IlluminationSmoothnessRegularization()

    def forward(self, nl, sc, ll, nlr, nlr_e):
        """
        nl: normal light. B 3 H W
        sc: self reconstructed. B 3 H W
        ll: low light. B 3 H W
        nlr: normal light reconstructed. B N 3 H W
        nlr_e: enhanced normal light reconstructed. B N
        """
        B, N, C, H, W = nlr.shape
        loss = 0
        # spatial loss
        loss = loss + self.spatial_loss(nl, sc) * self.slw
        for i in range(N):
            loss = loss + self.spatial_loss(nl, nlr[:, i, :, :, :]) * self.slw / N
        # exposure loss
        loss = loss + F.mse_loss(sc.mean([1, 2, 3], keepdim=True), ll.mean([1, 2, 3], keepdim=True)).mean() * self.ecw
        loss = loss + F.mse_loss(nlr.mean([2, 3, 4], keepdim=True), nlr_e).mean() * self.ecw
        # color constancy loss
        loss = loss + self.color_constancy(sc) * self.ccw
        for i in range(N):
            loss = loss + self.color_constancy(nlr[:, i, :, :, :]) * self.ccw / N
        # illumination smoothness loss
        loss = loss + self.ill_smooth(sc) * self.isw
        for i in range(N):
            loss = loss + self.ill_smooth(nlr[:, i, :, :, :]) * self.isw / N
        return loss


# Regularization Items


class ColorConstancyRegularization(_Loss):
    def __init__(self):
        super(ColorConstancyRegularization, self).__init__()

    def forward(self, x):
        b, c, h, w = x.shape
        mean_rgb = torch.mean(x, [2, 3], keepdim=True)
        mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr - mg, 2)
        Drb = torch.pow(mr - mb, 2)
        Dgb = torch.pow(mb - mg, 2)
        k = torch.pow(torch.pow(Drg, 2) + torch.pow(Drb, 2) + torch.pow(Dgb, 2), 0.5)
        k = torch.mean(k)
        return k


class ExposureControlRegularization(_Loss):
    def __init__(self, smoothing_kernal_size, expected_exposure_mean):
        super(ExposureControlRegularization, self).__init__()
        assert smoothing_kernal_size % 2 == 1
        assert expected_exposure_mean > 0.4 and expected_exposure_mean < 0.7
        self.pool = nn.AvgPool2d(smoothing_kernal_size)
        self.mean_val = torch.FloatTensor([expected_exposure_mean]).cuda()

    def forward(self, x):
        b, c, h, w = x.shape
        x = torch.mean(x, 1, keepdim=True)
        mean = self.pool(x)
        d = torch.mean(torch.pow(mean - self.mean_val, 2))
        return d


class IlluminationSmoothnessRegularization(_Loss):
    def __init__(self):
        super(IlluminationSmoothnessRegularization, self).__init__()

    def forward(self, x):
        b, c, h, w = x.shape
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, : h - 1, :]), 2).mean()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, : w - 1]), 2).mean()
        loss = h_tv + w_tv
        return torch.mean(loss)


class IlluminationFrequencyRegularization(_Loss):
    """Regularize predicted illumination maps as smooth low-frequency fields."""

    def __init__(self, config=None):
        super(IlluminationFrequencyRegularization, self).__init__()
        self.smooth_weight = float(getattr(config, "smooth_weight", 1.0)) if config is not None else 1.0
        self.high_freq_weight = float(getattr(config, "high_freq_weight", 1.0)) if config is not None else 1.0
        self.low_freq_weight = float(getattr(config, "low_freq_weight", 0.2)) if config is not None else 0.2
        self.edge_lambda = float(getattr(config, "edge_lambda", 10.0)) if config is not None else 10.0
        self.low_pass_kernel = int(getattr(config, "low_pass_kernel", 15)) if config is not None else 15
        if self.low_pass_kernel % 2 == 0:
            self.low_pass_kernel += 1
        self.eps = 1e-6

    @staticmethod
    def _luma(x):
        if x.shape[1] >= 3:
            weight = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            return (x[:, :3] * weight).sum(dim=1, keepdim=True)
        return x.mean(dim=1, keepdim=True)

    @staticmethod
    def _pad_even(x):
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x

    def _low_pass(self, x):
        kernel = torch.ones((x.shape[1], 1, self.low_pass_kernel, self.low_pass_kernel), device=x.device, dtype=x.dtype)
        kernel = kernel / float(self.low_pass_kernel * self.low_pass_kernel)
        return F.conv2d(x, kernel, padding=self.low_pass_kernel // 2, groups=x.shape[1])

    def _haar_hf_loss(self, x):
        x = self._pad_even(x)
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        return torch.sqrt(lh * lh + self.eps).mean() + torch.sqrt(hl * hl + self.eps).mean() + torch.sqrt(hh * hh + self.eps).mean()

    def _edge_aware_smooth(self, illum, image_luma):
        illum_dx = torch.abs(illum[:, :, :, 1:] - illum[:, :, :, :-1])
        illum_dy = torch.abs(illum[:, :, 1:, :] - illum[:, :, :-1, :])
        img_dx = torch.abs(image_luma[:, :, :, 1:] - image_luma[:, :, :, :-1]).mean(dim=1, keepdim=True)
        img_dy = torch.abs(image_luma[:, :, 1:, :] - image_luma[:, :, :-1, :]).mean(dim=1, keepdim=True)
        loss_x = illum_dx * torch.exp(-self.edge_lambda * img_dx)
        loss_y = illum_dy * torch.exp(-self.edge_lambda * img_dy)
        return loss_x.mean() + loss_y.mean()

    def forward(self, batch):
        from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB

        if "ILLUM_MAP" not in batch:
            return batch[ELB.PRD].new_tensor(0.0)
        illum = batch["ILLUM_MAP"]
        image_luma = self._luma(batch[ELB.LL]).detach()
        if image_luma.shape[-2:] != illum.shape[-2:]:
            image_luma = F.interpolate(image_luma, size=illum.shape[-2:], mode="bilinear", align_corners=False)

        smooth = self._edge_aware_smooth(illum, image_luma)
        high_freq = self._haar_hf_loss(illum)
        low_freq = torch.sqrt((self._low_pass(illum) - self._low_pass(image_luma)).pow(2) + self.eps).mean()
        return smooth * self.smooth_weight + high_freq * self.high_freq_weight + low_freq * self.low_freq_weight



class SSIMLoss(_Loss):
    def __init__(self, win_size: int = 7, k1: float = 0.01, k2: float = 0.03, eps: float = 1e-6):
        super(SSIMLoss, self).__init__()
        self.win_size = win_size
        self.k1 = k1
        self.k2 = k2
        self.eps = eps

    def forward(self, x, y):
        assert x.shape == y.shape, 'SSIMLoss expects prediction and target with the same shape'
        b, c, h, w = x.shape
        effective_win = max(1, min(self.win_size, h, w))
        kernel = torch.ones(c, 1, effective_win, effective_win, device=x.device, dtype=x.dtype)
        kernel = kernel / float(effective_win ** 2)
        padding = 0

        ux = F.conv2d(x, kernel, padding=padding, groups=c)
        uy = F.conv2d(y, kernel, padding=padding, groups=c)
        uxx = F.conv2d(x * x, kernel, padding=padding, groups=c)
        uyy = F.conv2d(y * y, kernel, padding=padding, groups=c)
        uxy = F.conv2d(x * y, kernel, padding=padding, groups=c)

        npix = effective_win ** 2
        cov_norm = npix / max(npix - 1, 1)
        vx = cov_norm * (uxx - ux * ux)
        vy = cov_norm * (uyy - uy * uy)
        vxy = cov_norm * (uxy - ux * uy)

        data_max = torch.maximum(x.amax(dim=(1, 2, 3)), y.amax(dim=(1, 2, 3)))
        data_min = torch.minimum(x.amin(dim=(1, 2, 3)), y.amin(dim=(1, 2, 3)))
        data_range = (data_max - data_min).clamp_min(self.eps).view(b, 1, 1, 1)
        c1 = (self.k1 * data_range) ** 2
        c2 = (self.k2 * data_range) ** 2

        a1 = 2 * ux * uy + c1
        a2 = 2 * vxy + c2
        b1 = ux ** 2 + uy ** 2 + c1
        b2 = vx + vy + c2
        denom = b1 * b2
        denom = denom + (denom == 0).to(denom.dtype) * self.eps
        ssim = (a1 * a2) / denom
        return 1 - ssim.mean()


# ---------------------------------------------------------------------------
# BaryIR losses: WB decomposition regularization
# ---------------------------------------------------------------------------


class BaryIRMSELoss(_Loss):
    """MSE loss between source_latent and bary_latent.

    Encourages the barycenter map to preserve the source content while
    projecting to the degradation-agnostic WB space.
    """

    def __init__(self):
        super().__init__()

    def forward(self, batch):
        source_latent = batch["BARY_SOURCE_LATENT"]
        bary_latent = batch["BARY_LATENT"]
        loss = torch.mean(torch.abs(source_latent - bary_latent) ** 2) ** 0.5
        return loss


class BaryIROrthogonalityLoss(_Loss):
    """Orthogonality loss between bary_latent and res_bary.

    Enforces the WB space and residual subspaces to be orthogonal, so that
    degradation-agnostic and degradation-specific factors are disentangled.
    """

    def __init__(self):
        super().__init__()

    def forward(self, batch):
        bary_latent = batch["BARY_LATENT"]
        res_bary = batch["BARY_RES"]
        B = bary_latent.shape[0]
        loss = bary_latent.new_tensor(0.0)
        for i in range(B):
            zc = F.normalize(bary_latent[i].flatten(), dim=0)
            for j in range(B):
                zs = F.normalize(res_bary[j].flatten(), dim=0)
                inner = torch.sum(zc * zs)
                loss = loss + inner ** 2
        return loss / max(B, 1)


class BaryIRContrastiveLoss(_Loss):
    """Contrastive loss on residual embeddings.

    Pulls together residuals from the same source (positive pairs) and pushes
    apart residuals from different sources (negative pairs), so each residual
    subspace captures source-specific degradation knowledge.
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, batch):
        res_bary = batch["BARY_RES"]
        source_ids = batch["BARY_SOURCE_IDS"]
        B = res_bary.shape[0]
        if B <= 1:
            return res_bary.new_tensor(0.0)
        loss = res_bary.new_tensor(0.0)
        for i in range(B):
            zi = F.normalize(res_bary[i].flatten(), dim=0)
            pos = res_bary.new_tensor(0.0)
            neg = res_bary.new_tensor(0.0)
            for j in range(B):
                zj = F.normalize(res_bary[j].flatten(), dim=0)
                sim = torch.exp(torch.sum(zi * zj) / self.temperature)
                if source_ids[i] == source_ids[j]:
                    pos = pos + sim
                else:
                    neg = neg + sim
            if pos > 0:
                loss = loss - torch.log(pos / (pos + neg + 1e-8))
        return loss / max(B, 1)


class BaryIRPotentialLoss(_Loss):
    """Potential loss for the Wasserstein Barycenter dual formulation.

    Encourages the bary_latent to move towards the WB distribution by
    minimizing the potential value (dual variable of the OT problem).
    """

    def __init__(self):
        super().__init__()

    def forward(self, batch):
        bary_latent = batch["BARY_LATENT"]
        source_ids = batch["BARY_SOURCE_IDS"]
        potentials = batch["BARY_POTENTIALS"]
        B = bary_latent.shape[0]
        loss = bary_latent.new_tensor(0.0)
        for i in range(B):
            sid = int(source_ids[i].item()) if torch.is_tensor(source_ids) else int(source_ids[i])
            sid = min(sid, potentials.num_potentials - 1)
            loss = loss + potentials(bary_latent[i], sid).squeeze()
        return loss / max(B, 1)
