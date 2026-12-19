import os
from os import makedirs
from os.path import join

import cv2
import numpy as np
import torch
from absl.logging import debug, flags, info

from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB
from see.visualize.vis_tools import event_vis

FLAGS = flags.FLAGS


def _to_uint8_bgr(frame):
    frame = np.clip(frame.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


class EventLowLightBatchVisualizer:
    def __init__(self, visdir, tag, vis_intermediate=False):
        self.folder = join(FLAGS.log_dir, visdir)
        makedirs(self.folder, exist_ok=True)
        self.tag = tag
        self.vis_intermediate = vis_intermediate

    def __call__(self, batch):
        E = batch[ELB.E]
        LL = batch[ELB.LL]
        HL = batch[ELB.HL]
        NL = batch[ELB.NL]
        PRD = batch[ELB.PRD]
        SLR = batch.get(ELB.SLR)
        video_names = batch[ELB.VIDEO_NAME]
        frame_names = batch[ELB.FRAME_NAME]
        tag = self.tag

        B = E.shape[0]
        for b in range(B):
            testdata = join(self.folder, video_names[b])
            frame_name = frame_names[b]
            makedirs(testdata, exist_ok=True)
            # E
            event_voxel = E[b].cpu().numpy()
            event_image = event_vis(event_voxel)
            cv2.imwrite(join(testdata, f"{frame_name}_ev_{tag}.png"), event_image)
            # LL
            if isinstance(LL[b], torch.Tensor):
                NC, H, W = LL[b].shape
                ll_frame = LL[b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    ll = _to_uint8_bgr(ll_frame[i])
                    cv2.imwrite(join(testdata, f"{frame_name}_l{i}_{tag}.png"), ll)
                    # linear scale mean value to 100
                    ll_lm127 = np.clip(ll.astype(np.float32) * (127 / max(ll.mean(), 1e-6)), 0, 255).astype(np.uint8)
                    cv2.imwrite(join(testdata, f"{frame_name}_g{i}_{tag}.png"), ll_lm127)
            # NL
            if isinstance(NL[b], torch.Tensor):
                NC, H, W = NL[b].shape
                nl_frame = NL[b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    nl = _to_uint8_bgr(nl_frame[i])
                    cv2.imwrite(join(testdata, f"{frame_name}_n{i}_{tag}.png"), nl)
            # PRED
            if isinstance(PRD[b], torch.Tensor):
                NC, H, W = PRD[b].shape
                prd_frame = PRD[b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    prd = _to_uint8_bgr(prd_frame[i])
                    cv2.imwrite(join(testdata, f"{frame_name}_p{i}_{tag}.png"), prd)

            # RetinexFormer intermediates (optional)
            if 'retinex_illu_map' in batch and isinstance(batch['retinex_illu_map'][b], torch.Tensor):
                NC, H, W = batch['retinex_illu_map'][b].shape
                illu_frame = batch['retinex_illu_map'][b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    illu = (illu_frame[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
                    illu = cv2.cvtColor(illu, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(join(testdata, f"{frame_name}_illu{i}_{tag}.png"), illu)

            if 'retinex_input_img' in batch and isinstance(batch['retinex_input_img'][b], torch.Tensor):
                NC, H, W = batch['retinex_input_img'][b].shape
                input_frame = batch['retinex_input_img'][b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    input_img = (input_frame[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
                    input_img = cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(join(testdata, f"{frame_name}_rin{i}_{tag}.png"), input_img)

            if 'retinex_stage_pred' in batch and isinstance(batch['retinex_stage_pred'][b], torch.Tensor):
                NC, H, W = batch['retinex_stage_pred'][b].shape
                stage_pred_frame = batch['retinex_stage_pred'][b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    stage_pred = (stage_pred_frame[i].transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
                    stage_pred = cv2.cvtColor(stage_pred, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(join(testdata, f"{frame_name}_rp{i}_{tag}.png"), stage_pred)
            if SLR is not None and isinstance(SLR[b], torch.Tensor):
                NC, H, W = SLR[b].shape
                slr_frame = SLR[b].cpu().numpy().reshape(NC // 3, 3, H, W)
                for i in range(NC // 3):
                    slr = _to_uint8_bgr(slr_frame[i])
                    cv2.imwrite(join(testdata, f"{frame_name}_s{i}_{tag}.png"), slr)

            # batch[ELB.NLR_EP]
            # batch[ELB.NLR]
            nlr = batch.get(ELB.NLR)
            nlr_ep = batch.get(ELB.NLR_EP)
            if nlr is not None and nlr_ep is not None and isinstance(nlr[b], torch.Tensor):
                N, C, H, W = nlr[b].shape
                info(f"batch[ELB.NLR][b].shape: {nlr[b].shape}")
                nlr_frame = nlr[b].cpu().numpy().reshape(N, 3, H, W)
                prompt = nlr_ep[b].cpu().numpy()
                for i in range(N):
                    info(f"Prompt: {prompt[i]}")
                    pp = prompt[i][0][0][0]
                    nlr = _to_uint8_bgr(nlr_frame[i])
                    cv2.imwrite(join(testdata, f"{frame_name}_nlr{i}_p{pp:.2f}_{tag}.png"), nlr)
