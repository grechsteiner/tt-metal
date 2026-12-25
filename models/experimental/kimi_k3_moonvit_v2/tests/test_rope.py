# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Rope` tables, and `rotary_embedding_llama` with them against the reference `apply_rope`.

The tables are written in place, so each test first fills them for another image."""

from __future__ import annotations

import torch

import ttnn
from models.experimental.kimi_k3_moonvit_v2.tt import host_prep
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import apply_rope
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    random_tensor,
    assert_quality,
    device_config,
    MeshRows,
    P150,
    SIMULATOR,
    reference_rope,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_IMAGES,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.rope import TT_Rope

TABLES_PCC = 0.9999
TABLES_RELATIVE_RMSE = 0.003
APPLY_RELATIVE_RMSE = 0.008


def build(mesh_device, sp_axis, config, rows: MeshRows) -> TT_Rope:
    config = device_config(config, sp_axis)
    parallel = resolve_parallel(mesh_device, None, None, config)
    return TT_Rope(config, padded_length=rows.share, mesh_device=mesh_device, parallel=parallel)


def write_tables(tt_rope: TT_Rope, config, rows: MeshRows, h: int, w: int):
    """The mesh's rows of `host_prep.rope_tables` for an (h, w) image."""
    return tt_rope.write(*(rows.padded_rows(t) for t in host_prep.rope_tables(config, h, w, rows.rows)))


def check_rope_tables(mesh_device, sp_axis, config, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`MeshRows`)."""
    ((_, h, w),) = grid
    rows = MeshRows(h * w, bucket.padded_length, sp_axis)
    tt_rope = build(mesh_device, sp_axis, config, rows)
    previous = write_tables(tt_rope, config, rows, 8, 8)
    rope = write_tables(tt_rope, config, rows, h, w)
    assert all(a is b for a, b in zip(rope, previous))
    cos, sin = host_prep.rope_cos_sin(config, h, w)
    cos, sin = (rows.real_rows(host_prep.to_window_order(t, h, w, config.merge_kernel_size)) for t in (cos, sin))
    limits = {"pcc": TABLES_PCC, "relative_rmse": TABLES_RELATIVE_RMSE}
    assert_quality(cos, rows.gather(rope.cos, mesh_device), **limits, label="cos")
    assert_quality(sin, rows.gather(rope.sin, mesh_device), **limits, label="sin")


def check_rope_apply(mesh_device, sp_axis, config, reference, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`MeshRows`)."""
    ((_, h, w),) = grid
    rows = MeshRows(h * w, bucket.padded_length, sp_axis)
    q = random_tensor(h * w, config.num_attention_heads, config.head_dim)
    _, _, rope_freqs_cis = reference_rope(reference, torch.tensor(grid))
    golden, _ = apply_rope(q, q, rope_freqs_cis)
    golden = host_prep.to_window_order(golden, h, w, config.merge_kernel_size)

    tt_rope = build(mesh_device, sp_axis, config, rows)
    write_tables(tt_rope, config, rows, 8, 8)
    rope = write_tables(tt_rope, config, rows, h, w)
    q_window = host_prep.to_window_order(q, h, w, config.merge_kernel_size)
    q_tt = rows.shard(q_window, mesh_device)  # [1, heads, S/sp, head_dim]
    out = ttnn.experimental.rotary_embedding_llama(q_tt, rope.cos, rope.sin, rope.trans_mat, is_decode_mode=False)
    assert_quality(rows.real_rows(golden), rows.gather(out, mesh_device), relative_rmse=APPLY_RELATIVE_RMSE)


@P150
@BUCKET_IMAGES
def test_rope_tables(mesh_device, sp_axis, config, bucket, size):
    check_rope_tables(mesh_device, sp_axis, config, bucket, bucket_grid(bucket, size))


@SIMULATOR
def test_rope_tables_small(mesh_device, sp_axis, config):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_rope_tables(mesh_device, sp_axis, config, SIMULATOR_BUCKET, SIMULATOR_GRID)


@P150
@SYNTHETIC
@BUCKET_IMAGES
def test_rope_apply(mesh_device, sp_axis, config, reference, bucket, size):
    check_rope_apply(mesh_device, sp_axis, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_rope_apply_small(mesh_device, sp_axis, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_rope_apply(mesh_device, sp_axis, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)
