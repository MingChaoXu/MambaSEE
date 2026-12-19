import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

import torch
from torch import nn
import yaml


ROOT = Path(__file__).resolve().parents[1]


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error


def wrap_config(value):
    if isinstance(value, dict):
        return Config({key: wrap_config(item) for key, item in value.items()})
    if isinstance(value, list):
        return [wrap_config(item) for item in value]
    return value


def load_config(dataset):
    name = "MambaSEE.yaml" if dataset == "SEE" else "MambaSEE_SDE.yaml"
    return wrap_config(
        yaml.safe_load((ROOT / "options" / dataset / name).read_text())
    )


def load_model_module():
    stubs = {
        "see": types.ModuleType("see"),
        "see.datasets": types.ModuleType("see.datasets"),
        "see.datasets.basic_batch": types.ModuleType(
            "see.datasets.basic_batch"
        ),
        "einops": types.ModuleType("einops"),
        "mamba_ssm": types.ModuleType("mamba_ssm"),
        "mamba_ssm.ops": types.ModuleType("mamba_ssm.ops"),
        "mamba_ssm.ops.selective_scan_interface": types.ModuleType(
            "mamba_ssm.ops.selective_scan_interface"
        ),
    }
    stubs["see"].__path__ = [str(ROOT / "see")]
    stubs["see.datasets"].__path__ = [str(ROOT / "see" / "datasets")]
    stubs["see.datasets.basic_batch"].EVENT_LOW_LIGHT_BATCH = (
        types.SimpleNamespace(LL="LL", E="E", NL="NL", PRD="PRD")
    )
    stubs["einops"].repeat = (
        lambda tensor, pattern, d: tensor.unsqueeze(0).repeat(d, 1)
    )
    stubs[
        "mamba_ssm.ops.selective_scan_interface"
    ].selective_scan_fn = lambda *args, **kwargs: None

    previous = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        path = ROOT / "see" / "models" / "mambasee.py"
        spec = importlib.util.spec_from_file_location(
            "_mambasee_release_under_test",
            path,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class SumCell(nn.Module):
    def __init__(self, direction, calls):
        super().__init__()
        self.direction = direction
        self.calls = calls

    def forward(self, features, hidden=None):
        self.calls.append((self.direction, features.item()))
        return features if hidden is None else features + hidden


class UnitGate(nn.Module):
    def forward(self, context):
        return torch.ones_like(context[:, :1])


class ForwardState(nn.Module):
    def forward(self, context):
        return context[:, 1:2]


class MambaSEEReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.module = load_model_module()
        cls.see = load_config("SEE")
        cls.sde = load_config("SDE")

    def test_final_configs(self):
        self.assertEqual(self.see.MODEL, self.sde.MODEL)
        self.assertEqual((self.see.DATASET.crop_h, self.see.DATASET.crop_w), (128, 256))
        self.assertEqual(
            (self.see.DATASET.eval_crop_h, self.see.DATASET.eval_crop_w),
            (260, 346),
        )
        self.assertEqual((self.sde.END_EPOCH, self.sde.OPTIMIZER.LR), (40, 0.0004))
        self.assertFalse(Path(self.see.DATASET.root).is_absolute())
        self.assertFalse(Path(self.sde.DATASET.root).is_absolute())
        temporal = self.see.MODEL.SEE_config.temporal_fusion_config
        self.assertEqual(
            temporal.temporal_gru_direction_mode,
            "backward_then_forward",
        )
        self.assertEqual(
            (temporal.quantization.quant_min, temporal.quantization.quant_max),
            (-128, 127),
        )

    def test_parameter_count_and_checkpoint_compatibility(self):
        config = self.see.MODEL
        model = self.module.MambaSEE(
            config.input_frames,
            config.event_moments,
            config.C1,
            config.C2,
            config.loop,
            config.exposure_sample_num,
            config.SEE_config,
        )
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()),
            725986,
        )
        restored = self.module.MambaSEE(
            config.input_frames,
            config.event_moments,
            config.C1,
            config.C2,
            config.loop,
            config.exposure_sample_num,
            self.sde.MODEL.SEE_config,
        )
        restored.load_state_dict(model.state_dict(), strict=True)

        legacy_config = copy.deepcopy(config)
        del legacy_config.SEE_config.temporal_fusion_config[
            "temporal_gru_direction_mode"
        ]
        legacy = self.module.MambaSEE(
            legacy_config.input_frames,
            legacy_config.event_moments,
            legacy_config.C1,
            legacy_config.C2,
            legacy_config.loop,
            legacy_config.exposure_sample_num,
            legacy_config.SEE_config,
        )
        self.assertEqual(legacy.temporal_fusion.direction_mode, "parallel")
        self.assertIsNone(legacy.temporal_fusion.backward_projection)
        self.assertEqual(
            sum(parameter.numel() for parameter in legacy.parameters()),
            722914,
        )

    def test_complete_backward_pass_precedes_forward(self):
        config = copy.deepcopy(
            self.see.MODEL.SEE_config.temporal_fusion_config
        )
        config.temporal_gru_downsample = 1
        config.temporal_gru_hidden_channels = 1
        temporal = self.module.W8A8TemporalConvGRU(3, 1, config)
        calls = []
        temporal.backward_gru = SumCell("backward", calls)
        temporal.forward_gru = SumCell("forward", calls)
        temporal.backward_projection = nn.Identity()
        temporal.temporal_modulation_gate = UnitGate()
        temporal.temporal_residual_update = ForwardState()

        sequence = torch.tensor([1.0, 2.0, 3.0]).view(
            1, 3, 1, 1, 1
        ).requires_grad_()
        output = temporal.forward_sequence(sequence)

        self.assertEqual(
            calls,
            [
                ("backward", 3.0),
                ("backward", 2.0),
                ("backward", 1.0),
                ("forward", 7.0),
                ("forward", 7.0),
                ("forward", 6.0),
            ],
        )
        torch.testing.assert_close(
            output.flatten(),
            torch.tensor([8.0, 16.0, 23.0]),
        )
        output[:, -1].sum().backward()
        self.assertTrue((sequence.grad > 0).all().item())

    def test_launchers(self):
        with tempfile.NamedTemporaryFile() as checkpoint:
            for dataset, script_name, yaml_name in (
                ("SEE", "MambaSEE.sh", "MambaSEE.yaml"),
                ("SDE", "MambaSEE_SDE.sh", "MambaSEE_SDE.yaml"),
            ):
                script = ROOT / "options" / dataset / script_name
                base_environment = {
                    "PATH": "/usr/bin:/bin",
                    "PYTHON_BIN": "/bin/echo",
                }
                result = subprocess.run(
                    ["bash", str(script), "--TEST_ONLY=True"],
                    cwd="/tmp",
                    env=base_environment,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                self.assertIn(
                    f"--yaml_file=options/{dataset}/{yaml_name}",
                    result.stdout,
                )
                self.assertIn("--TEST_ONLY=True", result.stdout)

                for variable, set_epoch, strict in (
                    ("PRETRAINED", "False", "False"),
                    ("RESUME", "True", "True"),
                ):
                    environment = dict(base_environment)
                    environment[variable] = checkpoint.name
                    result = subprocess.run(
                        ["bash", str(script)],
                        cwd="/tmp",
                        env=environment,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertIn(
                        f"--RESUME_SET_EPOCH={set_epoch}",
                        result.stdout,
                    )
                    self.assertIn(
                        f"--RESUME_STRICT={strict}",
                        result.stdout,
                    )


if __name__ == "__main__":
    unittest.main()
