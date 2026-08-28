"""Clean reference implementation of the attention paths used by MMSGF.

Source reviewed at:
https://github.com/Aircraft-carrier/MMSGF/tree/4d1508788f64b91ab2d7056f065e985d812a5eb1

The file separates four concepts that are easy to confuse:

1. ``MOTMaskMetadata`` describes every packed token.
2. A dense boolean mask materializes every allowed query/key pair.
3. FlexAttention converts the same rule into a sparse ``BlockMask``.
4. FlashAttention has two paths: ordinary full attention and FA4 custom-mask
   attention. Standard FlashAttention does not consume the MoT dense mask.

All public attention wrappers use the local MMSGF layout ``[B, T, H, C]``:
``B`` is batch, ``T`` is tokens, ``H`` is heads, and ``C`` is head dimension.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Literal, Optional

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_block_mask,
    flex_attention,
)


# -----------------------------------------------------------------------------
# Token metadata: the single source of truth for MoT visibility
# -----------------------------------------------------------------------------

STREAM_VIDEO = 0
STREAM_ACTION = 1
STREAM_GEOMETRY = 2

NOISE_NOISY = 0
NOISE_CLEAN = 1
NOISE_GEOMETRY = 2


@dataclass
class MOTMaskMetadata:
    """Per-token metadata for the packed ``NV, CV, G, NA, CA`` sequence.

    ``seq_ids`` keeps samples isolated. ``order_ids`` is the causal clock:
    video and geometry use ``2 * chunk_id`` while action uses
    ``2 * chunk_id + 1``. ``stream_ids`` and ``noise_ids`` describe token
    semantics without relying on fragile offsets in the packed tensor.
    """

    seq_ids: torch.Tensor
    order_ids: torch.Tensor
    stream_ids: torch.Tensor
    noise_ids: torch.Tensor
    window_size: int
    frame_ids: Optional[torch.Tensor] = None
    token_valid_ids: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        return self.seq_ids.device

    @property
    def batch_size(self) -> int:
        return self.seq_ids.shape[0]

    @property
    def seq_len(self) -> int:
        return self.seq_ids.shape[1]


def _repeat_frame_values(
    values: torch.Tensor,
    tokens_per_frame: int,
    batch_size: int,
) -> torch.Tensor:
    """Expand ``[F]`` frame values to ``[B, F * tokens_per_frame]``."""

    return (
        values[:, None]
        .expand(-1, tokens_per_frame)
        .reshape(1, -1)
        .expand(batch_size, -1)
    )


def build_mot_metadata(
    *,
    batch_size: int,
    video_tokens_per_frame: int,
    action_tokens_per_frame: int,
    num_frames: int,
    chunk_size: int,
    window_size: int,
    device: torch.device,
    geometry_tokens_per_frame: int = 0,
    token_valid_ids: Optional[torch.Tensor] = None,
) -> MOTMaskMetadata:
    """Build metadata for X-only or joint V/A/G attention.

    Set ``geometry_tokens_per_frame=0`` for the X-only odd-layer layout
    ``NV, CV, NA, CA``. A positive value inserts ``G`` between ``CV`` and
    ``NA``, producing the even-layer layout ``NV, CV, G, NA, CA``.
    """

    # Stage 1/3: assign one causal clock value to every token in a frame.
    frame = torch.arange(num_frames, device=device)
    chunk_order = frame.div(chunk_size, rounding_mode="floor") * 2
    video_order = _repeat_frame_values(
        chunk_order,
        video_tokens_per_frame,
        batch_size,
    )
    action_order = _repeat_frame_values(
        chunk_order + 1,
        action_tokens_per_frame,
        batch_size,
    )
    video_frame = _repeat_frame_values(
        frame,
        video_tokens_per_frame,
        batch_size,
    )
    action_frame = _repeat_frame_values(
        frame,
        action_tokens_per_frame,
        batch_size,
    )

    # Stage 2/3: describe each physical stream in packed-tensor order.
    sections = [
        (video_order, video_frame, STREAM_VIDEO, NOISE_NOISY),
        (video_order, video_frame, STREAM_VIDEO, NOISE_CLEAN),
    ]
    if geometry_tokens_per_frame > 0:
        geometry_order = _repeat_frame_values(
            chunk_order,
            geometry_tokens_per_frame,
            batch_size,
        )
        geometry_frame = _repeat_frame_values(
            frame,
            geometry_tokens_per_frame,
            batch_size,
        )
        sections.append(
            (
                geometry_order,
                geometry_frame,
                STREAM_GEOMETRY,
                NOISE_GEOMETRY,
            )
        )
    sections.extend(
        [
            (action_order, action_frame, STREAM_ACTION, NOISE_NOISY),
            (action_order, action_frame, STREAM_ACTION, NOISE_CLEAN),
        ]
    )

    sample_ids = torch.arange(batch_size, device=device)[:, None]
    seq_ids = torch.cat(
        [sample_ids.expand(-1, order.shape[1]) for order, _, _, _ in sections],
        dim=1,
    )
    order_ids = torch.cat([order for order, _, _, _ in sections], dim=1)
    frame_ids = torch.cat([frame_id for _, frame_id, _, _ in sections], dim=1)
    stream_ids = torch.cat(
        [torch.full_like(order, stream) for order, _, stream, _ in sections],
        dim=1,
    )
    noise_ids = torch.cat(
        [torch.full_like(order, noise) for order, _, _, noise in sections],
        dim=1,
    )

    # Stage 3/3: attach optional padding/validity information.
    if token_valid_ids is not None:
        token_valid_ids = token_valid_ids.to(device=device, dtype=torch.bool)
        if token_valid_ids.shape != seq_ids.shape:
            raise ValueError(
                "token_valid_ids must match the packed metadata shape: "
                f"{tuple(token_valid_ids.shape)} != {tuple(seq_ids.shape)}"
            )
        if bool(token_valid_ids.all().item()):
            token_valid_ids = None

    return MOTMaskMetadata(
        seq_ids=seq_ids,
        order_ids=order_ids,
        stream_ids=stream_ids,
        noise_ids=noise_ids,
        window_size=window_size,
        frame_ids=frame_ids,
        token_valid_ids=token_valid_ids,
    )


# -----------------------------------------------------------------------------
# Canonical MoT visibility rule
# -----------------------------------------------------------------------------

def _mot_pair_is_visible(
    meta: MOTMaskMetadata,
    batch_index: torch.Tensor,
    query_index: torch.Tensor,
    key_index: torch.Tensor,
) -> torch.Tensor:
    """Return whether each selected query/key pair is allowed to interact."""

    query_seq = meta.seq_ids[batch_index, query_index]
    key_seq = meta.seq_ids[batch_index, key_index]
    query_order = meta.order_ids[batch_index, query_index]
    key_order = meta.order_ids[batch_index, key_index]
    query_stream = meta.stream_ids[batch_index, query_index]
    key_stream = meta.stream_ids[batch_index, key_index]
    query_noise = meta.noise_ids[batch_index, query_index]
    key_noise = meta.noise_ids[batch_index, key_index]

    # Stage 1/3: reject other samples, distant chunks, and padded tokens.
    valid = (query_seq == key_seq) & (query_seq >= 0)
    valid = valid & ((query_order - key_order).abs() <= meta.window_size)
    if meta.token_valid_ids is not None:
        valid = valid & meta.token_valid_ids[batch_index, query_index]
        valid = valid & meta.token_valid_ids[batch_index, key_index]

    query_is_x = (query_stream == STREAM_VIDEO) | (
        query_stream == STREAM_ACTION
    )
    key_is_x = (key_stream == STREAM_VIDEO) | (key_stream == STREAM_ACTION)
    query_is_geometry = query_stream == STREAM_GEOMETRY
    key_is_geometry = key_stream == STREAM_GEOMETRY

    # Stage 2/3: noisy/clean V/A rules from the original LingBot mask.
    clean_to_clean = (
        (query_noise == NOISE_CLEAN)
        & (key_noise == NOISE_CLEAN)
        & (key_order <= query_order)
    )
    noisy_to_clean = (
        (query_noise == NOISE_NOISY)
        & (key_noise == NOISE_CLEAN)
        & (key_order < query_order)
    )
    noisy_to_noisy = (
        (query_noise == NOISE_NOISY)
        & (key_noise == NOISE_NOISY)
        & (key_order == query_order)
    )
    x_to_x = query_is_x & key_is_x & (
        clean_to_clean | noisy_to_clean | noisy_to_noisy
    )

    # Stage 3/3: G reads only causal G; V/A may read strict-past G.
    # There is deliberately no G -> V/A branch, which prevents leakage into G.
    geometry_to_geometry = (
        query_is_geometry & key_is_geometry & (key_order <= query_order)
    )
    x_to_geometry = query_is_x & key_is_geometry & (key_order < query_order)
    return valid & (x_to_x | geometry_to_geometry | x_to_geometry)


# -----------------------------------------------------------------------------
# Dense mask + ordinary PyTorch SDPA
# -----------------------------------------------------------------------------

def build_dense_mot_mask(meta: MOTMaskMetadata) -> torch.Tensor:
    """Materialize the canonical rule as a boolean ``[B, Q, K]`` mask.

    ``True`` means visible, matching ``scaled_dot_product_attention`` boolean
    mask semantics. This representation costs ``O(B * T^2)`` memory and is kept
    mainly as the readable reference and fallback implementation.
    """

    batch_index = torch.arange(meta.batch_size, device=meta.device)[:, None, None]
    query_index = torch.arange(meta.seq_len, device=meta.device)[None, :, None]
    key_index = torch.arange(meta.seq_len, device=meta.device)[None, None, :]
    return _mot_pair_is_visible(
        meta,
        batch_index,
        query_index,
        key_index,
    )


def torch_sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    allow_mask: Optional[torch.Tensor] = None,
    *,
    is_causal: bool = False,
) -> torch.Tensor:
    """Run ordinary PyTorch SDPA with ``[B, T, H, C]`` tensors."""

    # SDPA expects [B, H, T, C]. The mask broadcasts over all heads.
    attention_mask = None
    if allow_mask is not None:
        attention_mask = allow_mask[:, None, :, :]
    output = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attention_mask,
        is_causal=is_causal,
    )
    return output.transpose(1, 2)


# -----------------------------------------------------------------------------
# FlexAttention: metadata rule -> sparse BlockMask -> attention
# -----------------------------------------------------------------------------

_compiled_flex_attention = torch.compile(flex_attention, dynamic=True)
_compiled_create_block_mask = torch.compile(create_block_mask)


def make_mot_mask_mod(meta: MOTMaskMetadata) -> Callable:
    """Create the scalar mask callback consumed by FlexAttention."""

    def mask_mod(batch_index, head_index, query_index, key_index):
        del head_index  # The MoT policy is identical for every attention head.
        return _mot_pair_is_visible(
            meta,
            batch_index,
            query_index,
            key_index,
        )

    return mask_mod


def create_flex_mot_block_mask(
    meta: MOTMaskMetadata,
    *,
    compile: Optional[bool] = None,
    block_size: int = 128,
) -> BlockMask:
    """Convert the metadata rule to a sparse FlexAttention ``BlockMask``."""

    if compile is None:
        compile = meta.device.type == "cuda"
    create = _compiled_create_block_mask if compile else create_block_mask
    return create(
        make_mot_mask_mod(meta),
        meta.batch_size,
        1,
        meta.seq_len,
        meta.seq_len,
        device=meta.device,
        BLOCK_SIZE=block_size,
        _compile=compile,
    )


def flex_attention_from_meta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    meta: MOTMaskMetadata,
    *,
    block_mask: Optional[BlockMask] = None,
    compile: Optional[bool] = None,
) -> torch.Tensor:
    """Run FlexAttention using the sparse mask generated from metadata."""

    if compile is None:
        compile = query.device.type == "cuda"
    if block_mask is None:
        block_mask = create_flex_mot_block_mask(meta, compile=compile)

    attention = _compiled_flex_attention if compile else flex_attention
    output = attention(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        score_mod=None,
        block_mask=block_mask,
        kernel_options={
            "BLOCK_M": 64,
            "BLOCK_N": 64,
            "BLOCK_M1": 32,
            "BLOCK_N1": 64,
            "BLOCK_M2": 64,
            "BLOCK_N2": 32,
        },
    )
    return output.transpose(1, 2)


# -----------------------------------------------------------------------------
# Standard FlashAttention: full/causal attention without the MoT custom mask
# -----------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_standard_flash_attention() -> Callable:
    """Load FA3, FA2, or the FA4 CuTe full-attention entry point."""

    try:
        from flash_attn_interface import flash_attn_func
    except ImportError:
        try:
            from flash_attn import flash_attn_func
        except ImportError:
            try:
                from flash_attn.cute.interface import flash_attn_func
            except ImportError as exc:
                raise RuntimeError(
                    "FlashAttention is not installed; use backend='torch' or "
                    "install the FlashAttention package required by MMSGF."
                ) from exc
    return flash_attn_func


def flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Run standard full FlashAttention on contiguous ``[B, T, H, C]`` Q/K/V.

    This is the unmasked path used by MMSGF's ``WanAttention``. It is not the
    MoT metadata-mask path; arbitrary boolean masks require dense SDPA, Flex,
    or the FA4 custom-mask wrapper below.
    """

    flash_attn_func = _load_standard_flash_attention()
    output = flash_attn_func(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
    )
    return output[0] if isinstance(output, tuple) else output


# -----------------------------------------------------------------------------
# FlashAttention-4 custom mask: metadata -> CuTe mask + block-sparse metadata
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class _FA4Runtime:
    flash_attn_func: Any
    block_sparse_type: Any
    cutlass: Any
    cute: Any
    utils: Any


@lru_cache(maxsize=1)
def _load_fa4_runtime() -> _FA4Runtime:
    try:
        import cutlass
        import cutlass.cute as cute
        from flash_attn.cute import utils
        from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
        from flash_attn.cute.interface import flash_attn_func
    except Exception as exc:
        raise RuntimeError(
            "FA4 custom-mask attention requires the FlashAttention CuTe package."
        ) from exc
    return _FA4Runtime(
        flash_attn_func=flash_attn_func,
        block_sparse_type=BlockSparseTensorsTorch,
        cutlass=cutlass,
        cute=cute,
        utils=utils,
    )


def _require_h100(query: torch.Tensor) -> None:
    if query.device.type != "cuda":
        raise RuntimeError("FA4 custom-mask attention requires CUDA tensors.")
    major, _ = torch.cuda.get_device_capability(query.device)
    if major != 9:
        raise RuntimeError("The MMSGF FA4 custom-mask path requires H100/SM90.")


@lru_cache(maxsize=1)
def _cute_mot_mask() -> Callable:
    """Compile the canonical MoT visibility rule in the CuTe mask DSL."""

    runtime = _load_fa4_runtime()
    cutlass = runtime.cutlass
    cute = runtime.cute
    utils = runtime.utils

    @cute.jit
    def mask_mod(
        batch,
        head,
        query_index,
        key_index,
        sequence_info,
        auxiliary_tensors,
        auxiliary_scalars,
    ):
        del sequence_info
        seq_ids = auxiliary_tensors[0]
        order_ids = auxiliary_tensors[1]
        stream_ids = auxiliary_tensors[2]
        noise_ids = auxiliary_tensors[3]
        token_valid_ids = auxiliary_tensors[4]
        batch_index = batch[0]
        head_index = head[0]
        query = query_index[0]
        key = key_index[0]
        window_size = cutlass.Int32(auxiliary_scalars[0])

        query_seq = utils.scalar_to_ssa(
            seq_ids[batch_index, head_index, query],
            cutlass.Int32,
        )
        key_seq = utils.scalar_to_ssa(
            seq_ids[batch_index, head_index, key],
            cutlass.Int32,
        )
        query_order = utils.scalar_to_ssa(
            order_ids[batch_index, head_index, query],
            cutlass.Int32,
        )
        key_order = utils.scalar_to_ssa(
            order_ids[batch_index, head_index, key],
            cutlass.Int32,
        )
        query_stream = utils.scalar_to_ssa(
            stream_ids[batch_index, head_index, query],
            cutlass.Int32,
        )
        key_stream = utils.scalar_to_ssa(
            stream_ids[batch_index, head_index, key],
            cutlass.Int32,
        )
        query_noise = utils.scalar_to_ssa(
            noise_ids[batch_index, head_index, query],
            cutlass.Int32,
        )
        key_noise = utils.scalar_to_ssa(
            noise_ids[batch_index, head_index, key],
            cutlass.Int32,
        )
        query_valid = utils.scalar_to_ssa(
            token_valid_ids[batch_index, head_index, query],
            cutlass.Int32,
        )
        key_valid = utils.scalar_to_ssa(
            token_valid_ids[batch_index, head_index, key],
            cutlass.Int32,
        )

        valid = (query_seq == key_seq) & (query_seq >= cutlass.Int32(0))
        valid = valid & (query_valid != cutlass.Int32(0))
        valid = valid & (key_valid != cutlass.Int32(0))
        valid = valid & ((query_order - key_order) <= window_size)
        valid = valid & ((key_order - query_order) <= window_size)

        query_is_x = (
            (query_stream == cutlass.Int32(STREAM_VIDEO))
            | (query_stream == cutlass.Int32(STREAM_ACTION))
        )
        key_is_x = (
            (key_stream == cutlass.Int32(STREAM_VIDEO))
            | (key_stream == cutlass.Int32(STREAM_ACTION))
        )
        query_is_geometry = query_stream == cutlass.Int32(STREAM_GEOMETRY)
        key_is_geometry = key_stream == cutlass.Int32(STREAM_GEOMETRY)

        clean_to_clean = (
            (query_noise == cutlass.Int32(NOISE_CLEAN))
            & (key_noise == cutlass.Int32(NOISE_CLEAN))
            & (key_order <= query_order)
        )
        noisy_to_clean = (
            (query_noise == cutlass.Int32(NOISE_NOISY))
            & (key_noise == cutlass.Int32(NOISE_CLEAN))
            & (key_order < query_order)
        )
        noisy_to_noisy = (
            (query_noise == cutlass.Int32(NOISE_NOISY))
            & (key_noise == cutlass.Int32(NOISE_NOISY))
            & (key_order == query_order)
        )
        x_to_x = query_is_x & key_is_x & (
            clean_to_clean | noisy_to_clean | noisy_to_noisy
        )
        geometry_to_geometry = (
            query_is_geometry
            & key_is_geometry
            & (key_order <= query_order)
        )
        x_to_geometry = query_is_x & key_is_geometry & (
            key_order < query_order
        )
        return valid & (x_to_x | geometry_to_geometry | x_to_geometry)

    return mask_mod


def _fa4_auxiliary_tensors(
    meta: MOTMaskMetadata,
    num_heads: int,
) -> list[torch.Tensor]:
    token_valid_ids = meta.token_valid_ids
    if token_valid_ids is None:
        token_valid_ids = torch.ones_like(meta.seq_ids, dtype=torch.bool)

    metadata_tensors = [
        meta.seq_ids,
        meta.order_ids,
        meta.stream_ids,
        meta.noise_ids,
        token_valid_ids,
    ]
    return [
        tensor[:, None, :]
        .expand(-1, num_heads, -1)
        .contiguous()
        .to(dtype=torch.int32)
        for tensor in metadata_tensors
    ]


def _fa4_block_sparse_metadata(
    meta: MOTMaskMetadata,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> tuple[Any, Any]:
    """Reuse Flex mask analysis to select FA4 forward/backward blocks."""

    runtime = _load_fa4_runtime()
    block_mask = create_block_mask(
        make_mot_mask_mod(meta),
        meta.batch_size,
        1,
        meta.seq_len,
        meta.seq_len,
        device=meta.device,
        BLOCK_SIZE=block_size,
    )
    (
        _query_length,
        _key_length,
        forward_mask_count,
        forward_mask_index,
        forward_full_count,
        forward_full_index,
        backward_mask_count,
        backward_mask_index,
        backward_full_count,
        backward_full_index,
        *_,
    ) = block_mask.as_tuple()

    forward = runtime.block_sparse_type(
        mask_block_cnt=forward_mask_count,
        mask_block_idx=forward_mask_index,
        full_block_cnt=forward_full_count,
        full_block_idx=forward_full_index,
        block_size=block_size,
    )
    backward = runtime.block_sparse_type(
        mask_block_cnt=backward_mask_count,
        mask_block_idx=backward_mask_index,
        full_block_cnt=backward_full_count,
        full_block_idx=backward_full_index,
        block_size=block_size,
    )
    return forward, backward


def fa4_attention_from_meta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    meta: MOTMaskMetadata,
) -> torch.Tensor:
    """Run FA4 with the same MoT policy used by dense and Flex attention."""

    _require_h100(query)
    runtime = _load_fa4_runtime()
    _, _, num_heads, head_dim = query.shape
    forward_blocks, backward_blocks = _fa4_block_sparse_metadata(meta)
    output, _ = runtime.flash_attn_func(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        softmax_scale=1.0 / math.sqrt(head_dim),
        pack_gqa=False,
        score_mod=None,
        score_mod_bwd=None,
        mask_mod=_cute_mot_mask(),
        aux_tensors=_fa4_auxiliary_tensors(meta, num_heads),
        aux_scalars=[runtime.cutlass.Int32(meta.window_size)],
        block_sparse_tensors=forward_blocks,
        block_sparse_tensors_bwd=backward_blocks,
        return_lse=False,
    )
    return output


# -----------------------------------------------------------------------------
# Backend dispatch
# -----------------------------------------------------------------------------

def full_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    backend: Literal["torch", "flash"] = "torch",
    is_causal: bool = False,
) -> torch.Tensor:
    """Dispatch ordinary full/causal attention without a custom MoT mask."""

    if backend == "torch":
        return torch_sdpa_attention(
            query,
            key,
            value,
            is_causal=is_causal,
        )
    if backend == "flash":
        if is_causal:
            raise ValueError(
                "The standard MMSGF FlashAttention path is unmasked; use the "
                "PyTorch backend for built-in causal attention."
            )
        return flash_attention(query, key, value)
    raise ValueError(f"Unsupported full-attention backend: {backend!r}")


def attention_from_meta(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    meta: MOTMaskMetadata,
    *,
    backend: Literal["dense", "flex", "fa4"] = "flex",
    block_mask: Optional[BlockMask] = None,
    compile: Optional[bool] = None,
) -> torch.Tensor:
    """Dispatch metadata-masked MoT attention to dense, Flex, or FA4."""

    if backend == "dense":
        output = torch_sdpa_attention(
            query,
            key,
            value,
            build_dense_mot_mask(meta),
        )
    elif backend == "flex":
        output = flex_attention_from_meta(
            query,
            key,
            value,
            meta,
            block_mask=block_mask,
            compile=compile,
        )
    elif backend == "fa4":
        output = fa4_attention_from_meta(query, key, value, meta)
    else:
        raise ValueError(f"Unsupported metadata attention backend: {backend!r}")

    # Invalid query rows should not contribute downstream, independent of backend.
    if meta.token_valid_ids is not None:
        output = output * meta.token_valid_ids[:, :, None, None].to(
            device=output.device,
            dtype=output.dtype,
        )
    return output
