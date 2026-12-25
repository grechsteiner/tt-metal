# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Vision_MLP` against the reference `blocks[layer].mlp`, which runs on the CPU."""

from __future__ import annotations

import torch

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    REAL,
    SAMPLED_LAYERS,
    random_tensor,
    assert_quality,
    device_config,
    P150,
    SIMULATOR,
    MeshRows,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_PATCH_COUNTS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import linear_kernel_config
from models.experimental.kimi_k3_moonvit_v2.tt.vision_mlp import TT_Vision_MLP

RELATIVE_RMSE = 0.005


def check_vision_mlp(mesh_device, sp_axis, config, reference, layer, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`MeshRows`)."""
    linear_config = linear_kernel_config(mesh_device)
    tt = TT_Vision_MLP(device_config(config, sp_axis), mesh_device=mesh_device, compute_kernel_config=linear_config)
    tt.load_torch_state_dict(reference.vision_tower.encoder.blocks[layer].mlp.state_dict())

    ((_, h, w),) = grid
    rows = MeshRows(h * w, bucket.padded_length, sp_axis)
    x = random_tensor(h * w, config.hidden_size)
    with torch.no_grad():
        golden = reference.vision_tower.encoder.blocks[layer].mlp(rows.real_rows(x))

    out = tt(rows.shard(x, mesh_device), bucket.op_configs)
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=RELATIVE_RMSE)


@P150
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@BUCKET_PATCH_COUNTS
def test_vision_mlp(mesh_device, sp_axis, config, reference, bucket, size, layer):
    check_vision_mlp(mesh_device, sp_axis, config, reference, layer, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_vision_mlp_small(mesh_device, sp_axis, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_vision_mlp(mesh_device, sp_axis, config, reference, 0, SIMULATOR_BUCKET, SIMULATOR_GRID)
