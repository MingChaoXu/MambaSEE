# MambaSEE

Official PyTorch implementation of **MambaSEE: Event-Guided Broad-Range Brightness Restoration** (*ICLR 2027*).

**Authors:** Mingchao Xu, Yunfan Lu\* (*\*Corresponding author*)

[Project Page](https://mingchaoxu.github.io/MambaSEE/) | [Paper (arXiv PDF)](https://arxiv.org/pdf/2612.32010)

**MambaSEE** is a compact spatiotemporal architecture for event-guided broad-range brightness restoration. It combines RGB frames, event voxels, and a target exposure prompt through fixed-width additive spatial Mamba modeling, a quantization-aware FIFO ConvGRU, and an exposure-conditioned depthwise-convolution decoder.

The main model is implemented in:

```text
see/models/mambasee.py
```

## Key Ideas

- **MASE: Mamba Additive Spatial Encoder** for image-event fusion.
- **GSSB: Global State-Space Block** for long-range spatial context with Mamba selective scan.
- **FIFO temporal input** with three frames by default, e.g. `[t-2, t-1, t]`.
- **Backward-then-forward W8A8 QAT ConvGRU** so the forward path consumes
  backward context from the complete three-frame window.
- **Exposure-conditioned DWConv decoder** for controllable restored RGB output.

## Default Configs

SEE training:

```text
options/SEE/MambaSEE.yaml
options/SEE/MambaSEE.sh
```

SDE training:

```text
options/SDE/MambaSEE_SDE.yaml
options/SDE/MambaSEE_SDE.sh
```

Default model settings:

```yaml
MODEL:
  NAME: MambaSEE
  input_frames: 3
  event_moments: 192
  C1: 64
  C2: 64
  loop: 1
  SEE_config:
    temporal_fusion_config:
      temporal_gru_direction_mode: backward_then_forward
      quantization:
        quant_min: -128
        quant_max: 127
```

For the default three-frame setup, `event_moments: 192` means `64` event bins per frame.

## Installation

MambaSEE requires CUDA because GSSB uses Mamba selective scan kernels.

```bash
conda create -n mambasee python=3.10 -y
conda activate mambasee

pip install -r requirements.txt
pip install -e ./causal-conv1d
pip install -e ./mamba
```

If the bundled CUDA extensions do not match your PyTorch/CUDA version, rebuild `causal-conv1d` and `mamba` in your environment.

## Dependencies

The main runtime dependencies are:

- Python 3.10
- PyTorch and Torchvision with a CUDA-enabled build
- Mamba selective-scan CUDA kernels
- `causal-conv1d`
- NumPy, SciPy, Numba, and Einops
- OpenCV and Kornia
- Timm
- PyYAML, EasyDict, and Abseil
- TensorBoard and Tqdm

Python packages are listed in `requirements.txt`. The `mamba/` and
`causal-conv1d/` directories contain the CUDA extensions used by this
repository. Their original license and attribution files are retained to
comply with the corresponding third-party licenses.

## Data

This repository provides source code and configurations, not datasets or
pretrained weights. Obtain the datasets from their original distributors.

Update the dataset root in the corresponding yaml before training.

SEE example:

```yaml
DATASET:
  NAME: see_everything_everytime_dataset
  root: /path/to/SEE-600K/RoboticArm
  temporal_sampling_mode: fifo
  in_frames: 3
```

SDE example:

```yaml
DATASET:
  NAME: seeing_dynamic_with_event
  root: /path/to/SDE_dataset/sde_release_all
  temporal_sampling_mode: fifo
  in_frames: 3
```

## Training

Train on SEE:

```bash
bash options/SEE/MambaSEE.sh
```

Train on SDE:

```bash
bash options/SDE/MambaSEE_SDE.sh
```

Warm-start from a compatible checkpoint without restoring the optimizer or
epoch:

```bash
PRETRAINED=/path/to/checkpoint.pth.tar bash options/SEE/MambaSEE.sh
```

Strictly resume a backward-then-forward MambaSEE checkpoint:

```bash
RESUME=/path/to/checkpoint.pth.tar bash options/SEE/MambaSEE.sh
```

## Evaluation

```bash
python -m see.main \
  --yaml_file=options/SEE/MambaSEE.yaml \
  --log_dir=/path/to/eval_log \
  --RESUME_PATH=/path/to/checkpoint.pth.tar \
  --TEST_ONLY=True \
  --VISUALIZE=True \
  --VAL_BATCH_SIZE=1 \
  --alsologtostderr=True
```

By default, `options/SEE/MambaSEE.yaml` trains on `128x256` crops and evaluates at the native `260x346` resolution (`eval_crop_h: 260`, `eval_crop_w: 346`), while `options/SDE/MambaSEE_SDE.yaml` uses `256x256` crops for both training and evaluation.

Saved prediction folders can be scored with:

```bash
bash tools/2-eval-for-vis-folder/SEE_eval.sh /path/to/eval_log
bash tools/2-eval-for-vis-folder/SDE_eval.sh /path/to/eval_log
```

## Notes

- RGB input uses `3 * input_frames` channels.
- Event input can be `[B, C, H, W]` or `[B, T, C_per_frame, H, W]`.
- `event_moments` must be divisible by `input_frames`.
- `MODEL.loop` is fixed to `1` in MambaSEE.
- Temporal propagation first scans `[t, t-1, t-2]` backward, projects each
  backward state into the recurrent input channels, and then scans
  `[t-2, t-1, t]` forward.
- Legacy parallel-ConvGRU checkpoints do not contain `backward_projection`
  weights. Load them with `PRETRAINED` for a non-strict warm start; use
  `RESUME` only with backward-then-forward checkpoints.
- QAT uses fake quantization during training; parameters are stored in floating
  point unless exported to an integer backend.

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@inproceedings{xu2027mambasee,
  author    = {Mingchao Xu and Yunfan Lu},
  title     = {{MambaSEE}: Event-Guided Broad-Range Brightness Restoration},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/pdf/2612.32010}
}
```

## License

The project uses [GNU GPL v3.0](LICENSE). Bundled and adapted third-party code
retains its upstream licensing and attribution; see
[Third-party notices](THIRD_PARTY_NOTICES.md).
