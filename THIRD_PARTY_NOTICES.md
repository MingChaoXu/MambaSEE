# Third-party notices

| Upstream project | Where used | License and provenance |
| --- | --- | --- |
| [SEE](https://github.com/yunfanLu/SEE) | Training and dataset utilities under `see/` | [GPL-3.0](LICENSE). SEE-derived code was modified for the MambaSEE model, configurations and evaluation protocol in this release snapshot (2026-12-19). |
| [MambaIRv2](https://github.com/csguoh/MambaIR/blob/dfb6653d7e15845a85ef410b49e55e409f6e6ca9/basicsr/archs/mambairv2_arch.py) | Spatial routing and prompted scan in `see/models/mambasee.py` | [Apache-2.0](licenses/MambaIR-Apache-2.0.txt). The code was adapted for the MASE spatial encoder. |
| [PyTorch SSIM by Po-Hsun Su](https://github.com/Po-Hsun-Su/pytorch-ssim/blob/881d210fba3fc9af9d67787db11ae29b8f118268/pytorch_ssim/__init__.py) | `see/losses/ssim.py` | The upstream [`LICENSE.txt`](https://github.com/Po-Hsun-Su/pytorch-ssim/blob/881d210fba3fc9af9d67787db11ae29b8f118268/LICENSE.txt) states `MIT`. The [original designation](licenses/pytorch-ssim-upstream.txt) is reproduced verbatim. |
| [Mamba](https://github.com/state-spaces/mamba) | `mamba/` | [Apache-2.0](mamba/LICENSE); [upstream authors](mamba/AUTHORS). |
| [Causal Conv1d](https://github.com/Dao-AILab/causal-conv1d) | `causal-conv1d/` | [BSD-3-Clause](causal-conv1d/LICENSE); [upstream authors](causal-conv1d/AUTHORS). |
