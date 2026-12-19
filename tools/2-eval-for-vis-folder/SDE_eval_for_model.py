import os
from os import listdir
from os.path import join
from os.path import isfile
from absl import app
from absl import flags
from absl import logging
from absl.logging import info
import cv2
import numpy as np
import torch

from see.losses.psnr import PSNR, NormalizedPSNR
from see.losses.ssim import SSIM

from skimage.metrics import structural_similarity as ski_ssim
from skimage.metrics import peak_signal_noise_ratio as ski_psnr


"""
Root
    Vis
        i_1
            1689563525934644_ev_DCE_SDE-v1.png # Event Visualization
            1689563525934644_g0_DCE_SDE-v1.png # Gamma Visualization (Using Linear to Adjust the Brightness)
            1689563525934644_l0_DCE_SDE-v1.png # Low Quality Image (Input)
            1689563525934644_n0_DCE_SDE-v1.png # Normal Quailty Image (Ground Truth)
            1689563525934644_p0_DCE_SDE-v1.png # Prediction (Output)
        o_2
            ...
        ...
    Log.INFO
"""

FLAGS = flags.FLAGS

flags.DEFINE_string("root", None, "Root directory")

class Eval:
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.psnr = 0
        self.ssim = 0
        self.npsnr = 0

    def add(self, psnr, ssim, npsnr):
        self.count += 1
        self.psnr += psnr
        self.ssim += ssim
        self.npsnr += npsnr

    def get(self):
        return self.psnr / self.count, self.ssim / self.count, self.npsnr / self.count


def _load_image(image_path):
    frame = cv2.imread(image_path)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32).transpose(2, 0, 1) / 255.0
    frame = torch.from_numpy(frame)
    return frame

def main(_):
    # import pudb

    # pudb.set_trace()

    logging.set_verbosity(logging.DEBUG)
    info(f"log_dir: {FLAGS.log_dir}")
    logging.get_absl_handler().use_absl_log_file()
    #
    vis_folder = join(FLAGS.root, "vis")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info(f"Eval device: {device}")
    f_psnr = PSNR().to(device)
    f_ssim = SSIM().to(device)
    f_npsnr = NormalizedPSNR("linear").to(device)

    all_eval = Eval("all")
    in_eval = Eval("in")
    out_eval = Eval("out")
    in_eval_ski = Eval("in_ski")
    out_eval_ski = Eval("out_ski")

    path_video_img_psnr_ssim_npsnr = [["Path", "Video", "Image", "PSNR", "SSIM", "NPSNR"]]
    for video_name in sorted(listdir(vis_folder)):
        video_folder = join(vis_folder, video_name)
        in_out_gt = [[], [], []]
        for img_name in sorted(listdir(video_folder)):
            name_parts = img_name.split("_", 2)
            if len(name_parts) < 3:
                continue
            ts, tp, method_data = name_parts
            # 1689563525934644_ev_DCE_SDE-v1.png # Event Visualization
            # 1689563525934644_g0_DCE_SDE-v1.png # Gamma Visualization (Using Linear to Adjust the Brightness)
            # 1689563525934644_l0_DCE_SDE-v1.png # Low Quality Image (Input)
            # 1689563525934644_n0_DCE_SDE-v1.png # Normal Quailty Image (Ground Truth)
            # 1689563525934644_p0_DCE_SDE-v1.png # Prediction (Output)
            if tp[:2] == "l0":
                gt_name = img_name.replace("l0", "n0")
                pd_name = img_name.replace("l0", "p0")

                ll_path = join(video_folder, img_name)
                lp_path = join(video_folder, pd_name)
                lg_path = join(video_folder, gt_name)

                if isfile(ll_path) and isfile(lp_path) and isfile(lg_path):

                    info(f"Low Quality Image: {img_name}")
                    info(f"Prediction       : {pd_name}")
                    info(f"Ground Truth     : {gt_name}")

                    in_out_gt[0].append(ll_path)
                    in_out_gt[1].append(lp_path)
                    in_out_gt[2].append(lg_path)
        # Eval
        for i, o, g in zip(in_out_gt[0], in_out_gt[1], in_out_gt[2]):
            oi = _load_image(o)
            gi = _load_image(g)
            s_psnr = ski_psnr(oi.permute(1, 2, 0).cpu().numpy(), gi.permute(1, 2, 0).cpu().numpy(), data_range=1.0)
            s_ssim = ski_ssim(oi.permute(1, 2, 0).cpu().numpy(), gi.permute(1, 2, 0).cpu().numpy(), channel_axis=-1, data_range=1.0)
            # Use CUDA when available, otherwise fall back to CPU-only eval.
            oi, gi = oi.to(device).unsqueeze(0), gi.to(device).unsqueeze(0)
            psnr = f_psnr(oi, gi).item()
            ssim = f_ssim(oi, gi).item()
            npsnr = f_npsnr(oi, gi).item()
            info(f"Image: {i}")
            #
            if video_name[0] == "i":
                in_eval.add(psnr, ssim, npsnr)
                info(f"Add In: {psnr:.2f} {ssim:.4f} {npsnr:.2f}")
                info(f"Evl In: {in_eval.get()}")
                in_eval_ski.add(s_psnr, s_ssim, 0)
                info(f"Add In SKI: {s_psnr:.2f} {s_ssim:.4f} {0:.2f}")
                info(f"Evl In SKI: {in_eval_ski.get()}")
            else:
                out_eval.add(psnr, ssim, npsnr)
                info(f"Add Out: {psnr:.2f} {ssim:.4f} {npsnr:.2f}")
                info(f"Evl Out: {out_eval.get()}")
                out_eval_ski.add(s_psnr, s_ssim, 0)
                info(f"Add Out SKI: {s_psnr:.2f} {s_ssim:.4f} {0:.2f}")
                info(f"Evl Out SKI: {out_eval_ski.get()}")

            all_eval.add(psnr, ssim, npsnr)
            info(f"Add All: {psnr:.2f} {ssim:.4f} {npsnr:.2f}")
            info(f"Evl All: {all_eval.get()}")
            #
            res = [vis_folder, video_name, i.split("/")[-1], psnr, ssim, npsnr]
            path_video_img_psnr_ssim_npsnr.append(res)
    info(f"ROOT   : {FLAGS.root}")
    info(f"Evl In : {in_eval.get()}")
    info(f"Evl Out: {out_eval.get()}")
    info(f"Evl All: {all_eval.get()}")
    info(f"Evl In SKI: {in_eval_ski.get()}")
    info(f"Evl Out SKI: {out_eval_ski.get()}")

    # store the result as csv
    np.savetxt(join(FLAGS.root, "eval.csv"), path_video_img_psnr_ssim_npsnr, delimiter=",", fmt="%s")
    info("Done!")


if __name__ == "__main__":
    app.run(main)
