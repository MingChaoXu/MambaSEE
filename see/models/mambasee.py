"""MambaSEE: event-guided broad-range brightness restoration with spatial Mamba and QAT-GRU.

All experiment-specific modules are kept in this file:

    shared image/event heads
        -> MASE (Mamba Additive Spatial Encoder)
        -> W8A8 bidirectional ConvGRU temporal fusion
        -> exposure-conditioned depthwise-convolution decoder

MASE uses GSSB (Global State-Space Block) for global spatial modeling.
"""

# The routing and selective-scan code adapts MambaIRv2 (Apache-2.0) for the
# MASE spatial encoder. See THIRD_PARTY_NOTICES.md.

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from see.datasets.basic_batch import EVENT_LOW_LIGHT_BATCH as ELB


def _cfg_value(cfg, name, default):
    return getattr(cfg, name, default) if cfg is not None else default


def get_bayer_pattern_coordinate(height, width, with_xy_coordinates):
    height_coordinates = torch.arange(height, dtype=torch.int32)
    width_coordinates = torch.arange(width, dtype=torch.int32)
    mesh_height, mesh_width = torch.meshgrid(
        height_coordinates,
        width_coordinates,
        indexing="ij",
    )
    coordinates = [
        torch.remainder(mesh_height, 2).float(),
        torch.remainder(mesh_width, 2).float(),
    ]
    if with_xy_coordinates:
        coordinates.extend(
            [
                mesh_height.float() / height,
                mesh_width.float() / width,
            ]
        )
    return torch.stack(coordinates, dim=0)


class HSwish(nn.Module):
    def forward(self, features):
        return features * F.relu6(features + 3, inplace=True) / 6


class CosineEmbedding(nn.Module):
    def __init__(self, input_channels, embedding_channels):
        super().__init__()
        if input_channels not in (1, 2, 4):
            raise ValueError(f"Unsupported coordinate channels: {input_channels}")
        self.input_channels = input_channels
        self.embedding_channels = embedding_channels
        self.register_buffer("frequency_limit", torch.tensor(10000.0), persistent=False)

    def forward(self, coordinates):
        batch, channels, height, width = coordinates.shape
        if channels != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} coordinate channels, got {channels}."
            )
        coordinates = coordinates.view(batch * channels, height, width)
        frequencies = torch.exp(
            torch.linspace(
                0,
                torch.log(self.frequency_limit),
                self.embedding_channels // (2 * channels),
                device=coordinates.device,
            )
        )
        embeddings = torch.einsum("nhw,d->nhwd", coordinates, frequencies)
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        embeddings = embeddings.view(
            batch,
            channels,
            height,
            width,
            self.embedding_channels,
        )
        embeddings = embeddings.permute(0, 1, 4, 2, 3)
        return embeddings.reshape(
            batch,
            channels * self.embedding_channels,
            height,
            width,
        )


class PositionEmbedding(nn.Module):
    def __init__(self, embedding_type, input_channels, embedding_channels):
        super().__init__()
        supported_types = ("learning:1x1", "learning:1x1+1x1", "sin-cos")
        if embedding_type not in supported_types:
            raise ValueError(f"Unknown position embedding type: {embedding_type}")
        self.embedding_type = embedding_type
        if embedding_type == "learning:1x1":
            self.embedding = nn.Conv2d(
                input_channels,
                embedding_channels,
                1,
                bias=True,
            )
        elif embedding_type == "learning:1x1+1x1":
            self.first_projection = nn.Conv2d(
                input_channels,
                embedding_channels,
                1,
                bias=True,
            )
            self.second_projection = nn.Conv2d(
                input_channels + embedding_channels,
                embedding_channels,
                1,
                bias=True,
            )
        else:
            self.embedding = CosineEmbedding(input_channels, embedding_channels)

    def forward(self, coordinates):
        if self.embedding_type == "learning:1x1+1x1":
            first = self.first_projection(coordinates)
            return self.second_projection(torch.cat([coordinates, first], dim=1))
        return self.embedding(coordinates)


def index_reverse(index):
    reverse_index = torch.zeros_like(index)
    ordered_index = torch.arange(index.shape[-1], device=index.device)
    for batch_index in range(index.shape[0]):
        reverse_index[batch_index, index[batch_index]] = ordered_index
    return reverse_index


def semantic_neighbor(features, index):
    index_dimensions = index.dim()
    if features.shape[:index_dimensions] != index.shape:
        raise ValueError(
            f"Feature shape {features.shape} and index shape {index.shape} are incompatible."
        )
    for _ in range(features.dim() - index.dim()):
        index = index.unsqueeze(-1)
    return torch.gather(
        features,
        dim=index_dimensions - 1,
        index=index.expand(features.shape),
    )


class PromptSelectiveScan(nn.Module):
    """MambaIRv2 selective scan with a semantic state prompt."""

    def __init__(
        self,
        model_channels,
        state_channels=16,
        expand=1.0,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
    ):
        super().__init__()
        self.state_channels = state_channels
        self.inner_channels = int(expand * model_channels)
        self.dt_rank = (
            math.ceil(model_channels / 16) if dt_rank == "auto" else int(dt_rank)
        )

        input_projection = nn.Linear(
            self.inner_channels,
            self.dt_rank + 2 * state_channels,
            bias=False,
        )
        self.input_projection_weight = nn.Parameter(
            input_projection.weight.unsqueeze(0)
        )

        delta_projection = self._initialize_delta_projection(
            self.dt_rank,
            self.inner_channels,
            dt_scale,
            dt_init,
            dt_min,
            dt_max,
            dt_init_floor,
        )
        self.delta_projection_weight = nn.Parameter(
            delta_projection.weight.unsqueeze(0)
        )
        self.delta_projection_bias = nn.Parameter(
            delta_projection.bias.unsqueeze(0)
        )
        self.transition_log = self._initialize_transition(
            state_channels,
            self.inner_channels,
        )
        self.skip = self._initialize_skip(self.inner_channels)

    @staticmethod
    def _initialize_delta_projection(
        rank,
        inner_channels,
        scale,
        initialization,
        minimum,
        maximum,
        floor,
    ):
        projection = nn.Linear(rank, inner_channels, bias=True)
        standard_deviation = rank ** -0.5 * scale
        if initialization == "constant":
            nn.init.constant_(projection.weight, standard_deviation)
        elif initialization == "random":
            nn.init.uniform_(
                projection.weight,
                -standard_deviation,
                standard_deviation,
            )
        else:
            raise ValueError(f"Unknown delta initialization: {initialization}")

        delta = torch.exp(
            torch.rand(inner_channels) * (math.log(maximum) - math.log(minimum))
            + math.log(minimum)
        ).clamp(min=floor)
        inverse_softplus = delta + torch.log(-torch.expm1(-delta))
        with torch.no_grad():
            projection.bias.copy_(inverse_softplus)
        projection.bias._no_reinit = True
        return projection

    @staticmethod
    def _initialize_transition(state_channels, inner_channels):
        transition = repeat(
            torch.arange(1, state_channels + 1, dtype=torch.float32),
            "n -> d n",
            d=inner_channels,
        ).contiguous()
        transition_log = nn.Parameter(torch.log(transition))
        transition_log._no_weight_decay = True
        return transition_log

    @staticmethod
    def _initialize_skip(inner_channels):
        skip = nn.Parameter(torch.ones(inner_channels))
        skip._no_weight_decay = True
        return skip

    def forward(self, features, prompt):
        batch, length, channels = features.shape
        scan_directions = 1
        scan_input = features.permute(0, 2, 1).view(
            batch,
            scan_directions,
            channels,
            length,
        )

        projected = torch.einsum(
            "bkdl,kcd->bkcl",
            scan_input,
            self.input_projection_weight,
        )
        delta, state_input, state_output = torch.split(
            projected,
            [self.dt_rank, self.state_channels, self.state_channels],
            dim=2,
        )
        delta = torch.einsum(
            "bkrl,kdr->bkdl",
            delta,
            self.delta_projection_weight,
        )

        scan_input = scan_input.float().view(batch, -1, length)
        delta = delta.contiguous().float().view(batch, -1, length)
        state_input = state_input.float().view(
            batch,
            scan_directions,
            self.state_channels,
            length,
        )
        prompt = prompt.permute(0, 2, 1).contiguous().view(
            batch,
            scan_directions,
            self.state_channels,
            length,
        )
        state_output = state_output.float().view(
            batch,
            scan_directions,
            self.state_channels,
            length,
        )
        state_output = state_output + prompt

        transition = -torch.exp(self.transition_log.float()).view(
            -1,
            self.state_channels,
        )
        output = selective_scan_fn(
            scan_input,
            delta,
            transition,
            state_input,
            state_output,
            self.skip.float().view(-1),
            z=None,
            delta_bias=self.delta_projection_bias.float().view(-1),
            delta_softplus=True,
            return_last_state=False,
        )
        return output.view(batch, channels, length).permute(0, 2, 1).contiguous()


class GlobalStateSpaceBlock(nn.Module):
    """GSSB: semantic routing followed by a prompted global selective scan."""

    def __init__(
        self,
        channels,
        state_channels,
        num_tokens=64,
        inner_rank=32,
        expansion=2.0,
    ):
        super().__init__()
        hidden_channels = int(channels * expansion)
        self.channels = channels
        self.state_channels = state_channels

        self.selective_scan = PromptSelectiveScan(
            model_channels=hidden_channels,
            state_channels=state_channels,
            expand=1.0,
        )
        self.output_norm = nn.LayerNorm(hidden_channels)
        self.output_projection = nn.Linear(hidden_channels, channels, bias=True)
        self.input_projection = nn.Conv2d(channels, hidden_channels, 1)
        self.conditional_position_encoding = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            3,
            padding=1,
            groups=hidden_channels,
        )
        self.route_embedding = nn.Embedding(num_tokens, inner_rank)
        self.route_embedding.weight.data.uniform_(-1 / num_tokens, 1 / num_tokens)
        self.semantic_router = nn.Sequential(
            nn.Linear(channels, channels // 3),
            nn.GELU(),
            nn.Linear(channels // 3, num_tokens),
            nn.LogSoftmax(dim=-1),
        )

    def forward(self, tokens, spatial_size, state_token):
        batch, length, channels = tokens.shape
        height, width = spatial_size
        full_embedding = self.route_embedding.weight @ state_token.weight

        route_probability = self.semantic_router(tokens)
        route_policy = F.gumbel_softmax(
            route_probability,
            hard=True,
            dim=-1,
        )
        prompt = torch.matmul(route_policy, full_embedding).view(
            batch,
            length,
            self.state_channels,
        )

        route_index = torch.argmax(route_policy.detach(), dim=-1)
        sorted_index = torch.sort(route_index, dim=-1, stable=False).indices
        reverse_index = index_reverse(sorted_index)

        features = tokens.permute(0, 2, 1).reshape(
            batch,
            channels,
            height,
            width,
        )
        features = self.input_projection(features)
        features = features * torch.sigmoid(
            self.conditional_position_encoding(features)
        )
        features = features.flatten(2).transpose(1, 2).contiguous()

        features = semantic_neighbor(features, sorted_index)
        features = self.selective_scan(features, prompt)
        features = self.output_projection(self.output_norm(features))
        return semantic_neighbor(features, reverse_index)


class GSSB2D(nn.Module):
    """Two-dimensional residual wrapper for GSSB."""

    def __init__(self, input_channels, output_channels, config):
        super().__init__()
        self.output_channels = output_channels
        self.projection = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1, bias=False)
        )
        state_channels = int(_cfg_value(config, "d_state", 16))
        inner_rank = int(_cfg_value(config, "inner_rank", 32))
        self.gssb = GlobalStateSpaceBlock(
            channels=output_channels,
            state_channels=state_channels,
            num_tokens=int(_cfg_value(config, "num_tokens", 64)),
            inner_rank=inner_rank,
            expansion=float(_cfg_value(config, "mlp_ratio", 2.0)),
        )
        self.state_token = nn.Embedding(inner_rank, state_channels)
        self.state_token.weight.data.uniform_(-1 / inner_rank, 1 / inner_rank)

    def forward(self, features):
        if features.device.type != "cuda":
            raise RuntimeError(
                "GSSB requires CUDA because mamba_ssm selective scan is CUDA-only."
            )
        features = self.projection(features)
        residual = features
        batch, _, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2).contiguous()
        tokens = self.gssb(tokens, (height, width), self.state_token)
        tokens = tokens.transpose(1, 2).reshape(
            batch,
            self.output_channels,
            height,
            width,
        )
        return residual + tokens


class AdditiveImageEventFusion(nn.Module):
    """Add image/event features, then refine them with one 3x3 convolution."""

    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.fusion = nn.Conv2d(
            input_channels,
            output_channels,
            3,
            padding=1,
            bias=True,
        )

    def forward(self, image_features, event_features):
        if event_features.shape[-2:] != image_features.shape[-2:]:
            event_features = F.interpolate(
                event_features,
                size=image_features.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        fused = self.fusion(image_features + event_features)
        return fused, fused


class MambaAdditiveSpatialEncoder(nn.Module):
    """MASE: additive cross-modal fusion with three spatial GSSBs."""

    def __init__(self, input_channels, output_channels, config):
        super().__init__()
        self.input_fusion = AdditiveImageEventFusion(
            input_channels,
            output_channels,
        )
        self.image_gssb = GSSB2D(output_channels, input_channels, config)
        self.event_gssb = GSSB2D(output_channels, input_channels, config)
        self.mid_fusion = AdditiveImageEventFusion(
            input_channels,
            input_channels,
        )
        self.output_gssb = GSSB2D(input_channels, output_channels, config)
        self.activation = HSwish()

    def forward(self, image_features, event_features):
        image_seed, event_seed = self.input_fusion(
            image_features,
            event_features,
        )
        image_input = self.activation(image_seed)
        event_input = self.activation(event_seed)
        image_features = self.image_gssb(image_input)
        event_features = self.event_gssb(event_input)
        image_features, _ = self.mid_fusion(image_features, event_features)
        image_features = self.output_gssb(image_features)
        return self.activation((image_input - image_features) + image_seed)


def _downsample_sequence(sequence, factor):
    if factor <= 1:
        return sequence
    batch, frames, channels, height, width = sequence.shape
    sequence = sequence.reshape(batch * frames, channels, height, width)
    sequence = F.avg_pool2d(sequence, kernel_size=factor, stride=factor)
    _, _, reduced_height, reduced_width = sequence.shape
    return sequence.view(
        batch,
        frames,
        channels,
        reduced_height,
        reduced_width,
    )


def _symmetric_fake_quant(
    features,
    bits,
    per_output_channel=False,
    quant_min=None,
    quant_max=None,
):
    """Fake-quantize with STE to a configurable signed integer range."""

    if bits >= 32:
        return features
    if bits < 2 or bits > 16:
        raise ValueError(f"Expected quantization bits in [2, 16], got {bits}.")

    full_quant_min = -(2 ** (bits - 1))
    full_quant_max = 2 ** (bits - 1) - 1
    quant_min = full_quant_min if quant_min is None else int(quant_min)
    quant_max = full_quant_max if quant_max is None else int(quant_max)
    if not (full_quant_min <= quant_min < 0 < quant_max <= full_quant_max):
        raise ValueError(
            f"Expected quantization range within "
            f"[{full_quant_min}, {full_quant_max}], got "
            f"[{quant_min}, {quant_max}]."
        )
    quant_min = float(quant_min)
    quant_max = float(quant_max)
    if per_output_channel:
        reduce_dimensions = tuple(range(1, features.ndim))
        minimum = features.detach().amin(
            dim=reduce_dimensions,
            keepdim=True,
        )
        maximum = features.detach().amax(
            dim=reduce_dimensions,
            keepdim=True,
        )
    else:
        minimum = features.detach().amin()
        maximum = features.detach().amax()
    positive_scale = maximum.clamp_min(0) / quant_max
    negative_scale = (-minimum).clamp_min(0) / (-quant_min)
    scale = torch.maximum(positive_scale, negative_scale).clamp_min(
        torch.finfo(features.dtype).eps
    )
    normalized = (features / scale).clamp(quant_min, quant_max)
    rounded = normalized + (normalized.round() - normalized).detach()
    return rounded * scale


class INT8QATConv2d(nn.Conv2d):
    """W8A8 fake-quantized convolution used during QAT."""

    def __init__(
        self,
        *args,
        weight_bits=8,
        activation_bits=8,
        quant_min=None,
        quant_max=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.weight_bits = int(weight_bits)
        self.activation_bits = int(activation_bits)
        self.quant_min = quant_min
        self.quant_max = quant_max
        self.is_int8_qat = True

    def forward(self, features):
        quantized_features = _symmetric_fake_quant(
            features,
            bits=self.activation_bits,
            per_output_channel=False,
            quant_min=self.quant_min,
            quant_max=self.quant_max,
        )
        quantized_weight = _symmetric_fake_quant(
            self.weight,
            bits=self.weight_bits,
            per_output_channel=True,
            quant_min=self.quant_min,
            quant_max=self.quant_max,
        )
        return F.conv2d(
            quantized_features,
            quantized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def extra_repr(self):
        representation = super().extra_repr()
        return (
            f"{representation}, weight_bits={self.weight_bits}, "
            f"activation_bits={self.activation_bits}, "
            f"quant_range=[{self.quant_min}, {self.quant_max}]"
        )


class INT8QATConvGRUCell(nn.Module):
    """ConvGRU cell with W8A8 convolutions and a floating-point hidden state."""

    def __init__(
        self,
        input_channels,
        hidden_channels,
        kernel_size,
        quantization_config,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        convolution_arguments = {
            "weight_bits": int(
                _cfg_value(quantization_config, "weight_bits", 8)
            ),
            "activation_bits": int(
                _cfg_value(quantization_config, "activation_bits", 8)
            ),
            "quant_min": _cfg_value(
                quantization_config, "quant_min", None
            ),
            "quant_max": _cfg_value(
                quantization_config, "quant_max", None
            ),
        }
        self.gates = INT8QATConv2d(
            input_channels + hidden_channels,
            hidden_channels * 2,
            kernel_size,
            padding=padding,
            bias=True,
            **convolution_arguments,
        )
        self.candidate = INT8QATConv2d(
            input_channels + hidden_channels,
            hidden_channels,
            kernel_size,
            padding=padding,
            bias=True,
            **convolution_arguments,
        )

    def forward(self, features, hidden=None):
        if hidden is None:
            hidden = features.new_zeros(
                features.shape[0],
                self.hidden_channels,
                features.shape[-2],
                features.shape[-1],
            )
        gate_features = self.gates(torch.cat([features, hidden], dim=1))
        update_gate, reset_gate = gate_features.chunk(2, dim=1)
        update_gate = torch.sigmoid(update_gate)
        reset_gate = torch.sigmoid(reset_gate)
        candidate = torch.tanh(
            self.candidate(
                torch.cat([features, reset_gate * hidden], dim=1)
            )
        )
        return (1.0 - update_gate) * hidden + update_gate * candidate


def _make_qat_convolution(
    input_channels,
    output_channels,
    kernel_size,
    quantization_config,
    stride=1,
    padding=0,
    groups=1,
    bias=True,
):
    return INT8QATConv2d(
        input_channels,
        output_channels,
        kernel_size,
        stride=stride,
        padding=padding,
        groups=groups,
        bias=bias,
        weight_bits=int(_cfg_value(quantization_config, "weight_bits", 8)),
        activation_bits=int(
            _cfg_value(quantization_config, "activation_bits", 8)
        ),
        quant_min=_cfg_value(quantization_config, "quant_min", None),
        quant_max=_cfg_value(quantization_config, "quant_max", None),
    )


class W8A8TemporalConvGRU(nn.Module):
    """W8A8 ConvGRU with parallel or backward-then-forward propagation."""

    def __init__(self, frames, channels, config):
        super().__init__()
        if frames < 1:
            raise ValueError("W8A8TemporalConvGRU expects at least one frame.")
        self.frames = frames
        self.channels = channels
        self.downsample = int(
            _cfg_value(config, "temporal_gru_downsample", 2)
        )
        hidden_channels = int(
            _cfg_value(config, "temporal_gru_hidden_channels", channels)
        )
        kernel_size = int(
            _cfg_value(config, "temporal_gru_kernel_size", 3)
        )
        self.bidirectional = bool(
            _cfg_value(config, "temporal_gru_bidirectional", True)
        )
        self.direction_mode = str(
            _cfg_value(config, "temporal_gru_direction_mode", "parallel")
        )
        if self.direction_mode not in ("parallel", "backward_then_forward"):
            raise ValueError(
                f"Unknown temporal_gru_direction_mode: {self.direction_mode}."
            )
        if self.direction_mode == "backward_then_forward" and not self.bidirectional:
            raise ValueError(
                "backward_then_forward requires temporal_gru_bidirectional=true."
            )
        quantization_config = getattr(config, "quantization", None)
        if quantization_config is None or not bool(
            _cfg_value(quantization_config, "enabled", True)
        ):
            raise ValueError(
                "W8A8TemporalConvGRU requires quantization.enabled=true."
            )

        self.forward_gru = INT8QATConvGRUCell(
            channels,
            hidden_channels,
            kernel_size,
            quantization_config,
        )
        self.backward_gru = (
            INT8QATConvGRUCell(
                channels,
                hidden_channels,
                kernel_size,
                quantization_config,
            )
            if self.bidirectional
            else None
        )

        context_channels = channels + hidden_channels * (
            2 if self.bidirectional else 1
        )
        quantize_refinement = bool(
            _cfg_value(quantization_config, "quantize_gate_delta", True)
        )

        def convolution(
            input_channels,
            output_channels,
            kernel_size,
            **kwargs,
        ):
            if quantize_refinement:
                return _make_qat_convolution(
                    input_channels,
                    output_channels,
                    kernel_size,
                    quantization_config,
                    **kwargs,
                )
            return nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size,
                **kwargs,
            )

        self.temporal_modulation_gate = nn.Sequential(
            convolution(
                context_channels,
                channels,
                1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.GELU(),
            convolution(
                channels,
                channels,
                1,
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Sigmoid(),
        )
        self.temporal_residual_update = nn.Sequential(
            convolution(
                context_channels,
                channels,
                1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.GELU(),
            convolution(
                channels,
                channels,
                3,
                stride=1,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.GELU(),
            convolution(
                channels,
                channels,
                1,
                stride=1,
                padding=0,
                bias=True,
            ),
        )
        nn.init.zeros_(self.temporal_residual_update[-1].weight)
        nn.init.zeros_(self.temporal_residual_update[-1].bias)

        self.backward_projection = (
            _make_qat_convolution(
                hidden_channels,
                channels,
                1,
                quantization_config,
                bias=False,
            )
            if self.direction_mode == "backward_then_forward"
            else None
        )

    def _backward_states(self, recurrent_input):
        states = [None] * self.frames
        hidden = None
        for frame_index in range(self.frames - 1, -1, -1):
            hidden = self.backward_gru(
                recurrent_input[:, frame_index],
                hidden,
            )
            states[frame_index] = hidden
        return states

    def forward_sequence(self, sequence):
        batch, frames, channels, height, width = sequence.shape
        if frames != self.frames or channels != self.channels:
            raise ValueError(
                f"Expected [B,{self.frames},{self.channels},H,W], "
                f"got {tuple(sequence.shape)}."
            )
        recurrent_input = _downsample_sequence(sequence, self.downsample)

        backward_states = None
        if self.direction_mode == "backward_then_forward":
            backward_states = self._backward_states(recurrent_input)

        forward_states = []
        hidden = None
        for frame_index in range(self.frames):
            frame = recurrent_input[:, frame_index]
            if self.backward_projection is not None:
                frame = frame + self.backward_projection(
                    backward_states[frame_index]
                )
            hidden = self.forward_gru(
                frame,
                hidden,
            )
            forward_states.append(hidden)

        if self.bidirectional and backward_states is None:
            backward_states = self._backward_states(recurrent_input)

        outputs = []
        for frame_index in range(self.frames):
            context = [sequence[:, frame_index], forward_states[frame_index]]
            if self.bidirectional:
                context.append(backward_states[frame_index])
            if context[1].shape[-2:] != (height, width):
                context[1:] = [
                    F.interpolate(
                        state,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )
                    for state in context[1:]
                ]
            context = torch.cat(context, dim=1)
            modulation = self.temporal_modulation_gate(context)
            residual_update = self.temporal_residual_update(context)
            outputs.append(
                sequence[:, frame_index] + modulation * residual_update
            )
        return torch.stack(outputs, dim=1)


class PromptDWConvResidualBlock(nn.Module):
    def __init__(
        self,
        channels,
        kernel_size=5,
        dilation=1,
        expansion=2.0,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Decoder kernel_size must be odd.")
        hidden_channels = int(channels * expansion)
        padding = dilation * (kernel_size // 2)
        self.normalization = nn.GroupNorm(1, channels)
        self.depthwise_convolution = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.channel_mixer = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 1, bias=True),
        )

    def forward(self, features, light_embedding):
        conditioned = features + light_embedding
        residual = self.channel_mixer(
            self.depthwise_convolution(
                self.normalization(conditioned)
            )
        )
        return features + residual


class PromptDWConvResidualGroup(nn.Module):
    def __init__(
        self,
        channels,
        num_blocks,
        kernel_size,
        dilations,
        expansion,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                PromptDWConvResidualBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilations[index % len(dilations)],
                    expansion=expansion,
                )
                for index in range(num_blocks)
            ]
        )
        self.tail = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=True),
        )

    def forward(self, features, light_embedding):
        identity = features
        for block in self.blocks:
            features = block(features, light_embedding)
        return identity + self.tail(features)


class PromptDWConvSkipDecoder(nn.Module):
    def __init__(
        self,
        channels,
        num_groups=4,
        blocks_per_group=2,
        kernel_size=5,
        dilations=(1, 2, 3, 1),
        expansion=2.0,
    ):
        super().__init__()
        self.input_projection = nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            bias=True,
        )
        self.groups = nn.ModuleList(
            [
                PromptDWConvResidualGroup(
                    channels=channels,
                    num_blocks=blocks_per_group,
                    kernel_size=kernel_size,
                    dilations=dilations,
                    expansion=expansion,
                )
                for _ in range(num_groups)
            ]
        )
        self.global_tail = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=True),
        )
        self.output_projection = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(channels, 3, 3, padding=1, bias=True),
        )

    def forward(self, features, light_embedding):
        features = self.input_projection(features + light_embedding)
        global_identity = features
        for group in self.groups:
            features = group(features, light_embedding)
        features = global_identity + self.global_tail(features)
        return self.output_projection(features)


class MambaSEE(nn.Module):
    """Three-frame FIFO MambaSEE with spatial GSSB and W8A8 temporal ConvGRU."""

    def __init__(
        self,
        frames,
        moments,
        C1,
        C2,
        loop,
        exposure_sample_num,
        SEE_config,
    ):
        super().__init__()
        if loop != 1:
            raise ValueError("MambaSEE is unrolled and expects MODEL.loop=1.")
        if frames < 2:
            raise ValueError("This MambaSEE configuration expects temporal input.")
        if moments % frames != 0:
            raise ValueError(
                f"event_moments ({moments}) must be divisible by frames ({frames})."
            )

        self.frames = int(frames)
        self.image_channels = int(C1)
        self.feature_channels = int(C2)
        self.event_moments_per_frame = moments // frames
        self.exposure_sample_num = int(exposure_sample_num)
        self.SEE_config = SEE_config

        temporal_config = self.SEE_config.temporal_fusion_config
        if not bool(_cfg_value(temporal_config, "enabled", True)):
            raise ValueError("MambaSEE requires temporal_fusion_config.enabled=true.")
        output_frame = str(_cfg_value(temporal_config, "output_frame", "last"))
        if output_frame not in ("last", "center"):
            raise ValueError(f"Unknown temporal output_frame: {output_frame}")
        self.output_frame = (
            self.frames - 1 if output_frame == "last" else self.frames // 2
        )

        if self.SEE_config.position_embedding not in ("bayer_pattern", "none"):
            raise ValueError(
                f"Unknown position embedding: {self.SEE_config.position_embedding}"
            )
        if self.SEE_config.position_embedding == "bayer_pattern":
            position_channels = 4 if self.SEE_config.w_xy_coords else 2
            self.position_embedding = PositionEmbedding(
                self.SEE_config.position_embedding_type,
                position_channels,
                C1,
            )
            embedded_position_channels = C1
        else:
            embedded_position_channels = 0

        self.image_head = nn.Conv2d(
            3 + embedded_position_channels,
            C1,
            1,
            bias=False,
        )
        self.event_head = nn.Sequential(
            nn.Conv2d(
                self.event_moments_per_frame + embedded_position_channels,
                C1,
                1,
                bias=False,
            ),
            nn.Sigmoid(),
            nn.Conv2d(C1, C1, 1, bias=False),
            nn.Sigmoid(),
        )

        self.mase = MambaAdditiveSpatialEncoder(
            C1,
            C2,
            self.SEE_config.mase_config,
        )
        self.temporal_fusion = W8A8TemporalConvGRU(
            self.frames,
            C2,
            temporal_config,
        )
        self.light_embedding = PositionEmbedding(
            self.SEE_config.exposure_embedding_type,
            1,
            C2,
        )
        decoder_config = self.SEE_config.dwconv_decoder_config
        self.decoder = PromptDWConvSkipDecoder(
            channels=C2,
            num_groups=int(_cfg_value(decoder_config, "num_groups", 4)),
            blocks_per_group=int(
                _cfg_value(decoder_config, "blocks_per_group", 2)
            ),
            kernel_size=int(_cfg_value(decoder_config, "kernel_size", 5)),
            dilations=tuple(
                _cfg_value(decoder_config, "dilations", [1, 2, 3, 1])
            ),
            expansion=float(_cfg_value(decoder_config, "expansion", 2.0)),
        )

    def _position_map(self, batch, height, width, device):
        coordinates = get_bayer_pattern_coordinate(
            height,
            width,
            self.SEE_config.w_xy_coords,
        )
        coordinates = coordinates.unsqueeze(0).repeat(batch, 1, 1, 1)
        return self.position_embedding(coordinates.to(device))

    def _split_rgb_frames(self, images):
        batch, channels, height, width = images.shape
        expected_channels = self.frames * 3
        if channels != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} RGB channels, got {channels}."
            )
        return images.view(batch, self.frames, 3, height, width)

    def _split_event_frames(self, events):
        if events.dim() == 5:
            if events.shape[1:3] != (
                self.frames,
                self.event_moments_per_frame,
            ):
                raise ValueError(
                    "Unexpected temporal event shape: "
                    f"{tuple(events.shape)}."
                )
            return events
        if events.dim() != 4:
            raise ValueError(
                f"Expected events [B,C,H,W] or [B,T,C,H,W], got {events.shape}."
            )
        batch, channels, height, width = events.shape
        expected_channels = self.frames * self.event_moments_per_frame
        if channels != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} event channels, got {channels}."
            )
        return events.view(
            batch,
            self.frames,
            self.event_moments_per_frame,
            height,
            width,
        )

    def _select_target(self, target):
        if target is None or isinstance(target, str):
            return None
        if target.dim() == 4 and target.shape[1] == self.frames * 3:
            batch, _, height, width = target.shape
            target = target.view(batch, self.frames, 3, height, width)
            return target[:, self.output_frame]
        return target

    def _extract_feature_sequences(self, images, events):
        batch, _, height, width = images.shape
        image_sequence = self._split_rgb_frames(images)
        event_sequence = self._split_event_frames(events)

        if self.SEE_config.position_embedding == "bayer_pattern":
            position = self._position_map(batch, height, width, images.device)
            position = position.unsqueeze(1).expand(
                -1,
                self.frames,
                -1,
                -1,
                -1,
            )
            image_sequence = torch.cat([image_sequence, position], dim=2)
            event_sequence = torch.cat([event_sequence, position], dim=2)

        flat_images = image_sequence.reshape(
            batch * self.frames,
            image_sequence.shape[2],
            height,
            width,
        )
        image_features = self.image_head(flat_images).view(
            batch,
            self.frames,
            self.image_channels,
            height,
            width,
        )

        flat_events = event_sequence.reshape(
            batch * self.frames,
            event_sequence.shape[2],
            height,
            width,
        )
        event_features = self.event_head(flat_events).view(
            batch,
            self.frames,
            self.image_channels,
            height,
            width,
        )
        return image_features, event_features

    def _decode(self, features, exposure_prompt):
        batch, _, height, width = features.shape
        prompt_map = features.new_zeros(batch, 1, height, width)
        prompt_map = prompt_map + exposure_prompt
        light_embedding = F.relu(self.light_embedding(prompt_map))
        return self.decoder(features, light_embedding)

    def forward(self, batch):
        events = batch[ELB.E]
        images = batch[ELB.LL]
        target = self._select_target(batch[ELB.NL])
        if target is None:
            raise ValueError("MambaSEE requires a target to construct the exposure prompt.")

        image_features, event_features = self._extract_feature_sequences(
            images,
            events,
        )
        spatial_features = torch.stack(
            [
                self.mase(
                    image_features[:, frame_index],
                    event_features[:, frame_index],
                )
                for frame_index in range(self.frames)
            ],
            dim=1,
        )
        temporal_features = self.temporal_fusion.forward_sequence(
            spatial_features
        )
        current_features = temporal_features[:, self.output_frame]

        batch["HOLISTIC_FEATURE_SEQUENCE"] = spatial_features
        batch["TEMPORAL_HOLISTIC_FEATURE_SEQUENCE"] = temporal_features
        batch["TEMPORAL_HOLISTIC_FEATURE"] = current_features

        exposure_prompt = torch.mean(
            target,
            dim=(1, 2, 3),
            keepdim=True,
        )
        batch[ELB.PRD] = self._decode(current_features, exposure_prompt)

        if "NL_SEQUENCE" in batch:
            target_sequence = batch["NL_SEQUENCE"]
            if target_sequence.dim() == 4:
                batch_size, _, height, width = target_sequence.shape
                target_sequence = target_sequence.view(
                    batch_size,
                    self.frames,
                    3,
                    height,
                    width,
                )
            batch["PRD_SEQUENCE"] = torch.stack(
                [
                    self._decode(
                        temporal_features[:, frame_index],
                        torch.mean(
                            target_sequence[:, frame_index],
                            dim=(1, 2, 3),
                            keepdim=True,
                        ),
                    )
                    for frame_index in range(self.frames)
                ],
                dim=1,
            )

        if self.exposure_sample_num > 0:
            batch[ELB.NLR] = []
            batch[ELB.NLR_EP] = []
            for sample_index in range(self.exposure_sample_num):
                if self.training:
                    exposure_mean = random.uniform(0.4, 0.7)
                else:
                    exposure_mean = (
                        0.2
                        + sample_index / self.exposure_sample_num * 0.5
                    )
                sample_prompt = images.new_full(
                    (images.shape[0], 1, 1, 1),
                    exposure_mean,
                )
                batch[ELB.NLR].append(
                    self._decode(current_features, sample_prompt)
                )
                batch[ELB.NLR_EP].append(sample_prompt)
            batch[ELB.NLR] = torch.stack(batch[ELB.NLR], dim=1)
            batch[ELB.NLR_EP] = torch.stack(batch[ELB.NLR_EP], dim=1)

        return batch
