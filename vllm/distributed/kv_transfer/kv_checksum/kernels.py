# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernel for the KV block checksums (see `checksum.py`) of several
layers of one layout, in one launch."""

import torch

from vllm.triton_utils import tl, triton


# One variant per layout; the output may have any number of columns.
@triton.jit(do_not_specialize=["out_stride"])
def _layers_checksum_kernel(
    pieces_ptr,  # int [num_blocks, kernel_blocks, heads, tokens, pieces]
    stride_block,
    stride_kernel_block: tl.constexpr,
    stride_head: tl.constexpr,
    stride_token: tl.constexpr,
    stride_piece: tl.constexpr,
    layers_ptr,  # int64 [num_layers, 3]: base address, first slice, column
    block_ids_ptr,  # int64 [num_rows]
    first_tokens_ptr,  # int64 [num_rows]
    valid_tokens_ptr,  # int64 [num_rows]
    out_ptr,  # int64 [num_rows, num_columns], accumulated into
    out_stride,
    kernel_blocks: tl.constexpr,
    heads: tl.constexpr,
    tokens: tl.constexpr,
    num_pieces: tl.constexpr,
    PIECE_BITS: tl.constexpr,
    TILES_PER_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
    SINGLE_LAYER: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    # Each tile belongs to one head, so its weight applies after reduction.
    tile = tl.program_id(0)
    layer = tl.program_id(1)
    head = tile // TILES_PER_HEAD % heads
    kernel_block = tile // (TILES_PER_HEAD * heads) % kernel_blocks
    row = tile // (TILES_PER_HEAD * heads * kernel_blocks)
    if SINGLE_LAYER:
        # The cache's own pointer, whose alignment Triton knows: up to a third
        # faster than one loaded from the table.
        layer_ptr = pieces_ptr
    else:
        layer_ptr = tl.load(layers_ptr + 3 * layer).to(
            tl.pointer_type(pieces_ptr.dtype.element_ty)
        )
        if ALIGNED:
            layer_ptr = tl.multiple_of(layer_ptr, 16)
    first_slice = tl.load(layers_ptr + 3 * layer + 1).to(tl.uint64)
    column = tl.load(layers_ptr + 3 * layer + 2)
    block_id = tl.load(block_ids_ptr + row)
    first_token = tl.load(first_tokens_ptr + row).to(tl.uint64)
    valid_tokens = tl.load(valid_tokens_ptr + row)
    offsets = tile % TILES_PER_HEAD * BLOCK + tl.arange(0, BLOCK)
    token = offsets // num_pieces
    piece = offsets % num_pieces
    start = kernel_block * tokens
    x = tl.load(
        layer_ptr
        + block_id * stride_block
        + kernel_block.to(tl.int64) * stride_kernel_block
        + head.to(tl.int64) * stride_head
        + token.to(tl.int64) * stride_token
        + piece.to(tl.int64) * stride_piece,
        mask=(token < tokens) & (start + token < valid_tokens),
        other=0,
    )
    # Pieces narrower than 64 bits count as unsigned.
    x = x.to(tl.int64)
    if PIECE_BITS < 64:
        x = x & ((1 << PIECE_BITS) - 1)
    x = x.to(tl.uint64, bitcast=True)
    position = (first_token + start.to(tl.uint64)) * num_pieces + offsets.to(tl.uint64)
    slice_weight = 2 * (first_slice + head.to(tl.uint64)) + 1
    total = tl.sum(x * (2 * position + 1)) * slice_weight
    # Tiles and layers add up in any order modulo 2**64.
    tl.atomic_add(
        out_ptr + row * out_stride + column,
        total.to(tl.int64, bitcast=True),
        sem="relaxed",
    )


def layers_checksum(
    pieces: torch.Tensor,
    layers: torch.Tensor,
    block_ids: torch.Tensor,
    first_tokens: torch.Tensor,
    valid_tokens: torch.Tensor,
    out: torch.Tensor,
    aligned: bool,
) -> None:
    """Add each layer's weighted piece sum of each block row into its column
    of `out`.

    Args:
        pieces: The first layer's cache as integer pieces
            `[num_blocks, kernel_blocks, heads, tokens, pieces]`, read as
            unsigned. Every layer's cache has its shape, strides and dtype.
        layers: `[num_layers, 3]` int64 on the device: each layer's cache
            address, `layer * H + head` of its first head, and its column
            of `out`.
        block_ids: `[n]` int64 logical block ids.
        first_tokens: `[n]` int64 position in the request of each block's
            first token.
        valid_tokens: `[n]` int64 tokens to include from each block's start.
        out: `[n, num_columns]` int64 accumulator with unit column stride.
        aligned: Every address in `layers` is a multiple of 16 bytes.

    """
    _, kernel_blocks, heads, tokens, num_pieces = pieces.shape
    block = min(triton.next_power_of_2(tokens * num_pieces), 1024)
    tiles_per_head = triton.cdiv(tokens * num_pieces, block)
    grid = (block_ids.shape[0] * kernel_blocks * heads * tiles_per_head, len(layers))
    _layers_checksum_kernel[grid](
        pieces,
        *pieces.stride(),
        layers,
        block_ids,
        first_tokens,
        valid_tokens,
        out,
        out.stride(0),
        kernel_blocks,
        heads,
        tokens,
        num_pieces,
        PIECE_BITS=8 * pieces.element_size(),
        TILES_PER_HEAD=tiles_per_head,
        BLOCK=block,
        SINGLE_LAYER=len(layers) == 1,
        ALIGNED=aligned,
    )
