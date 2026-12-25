# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Projector` against the reference `mm_projector`, which runs on the CPU."""

from __future__ import annotations

import torch

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    REAL,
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
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config
from models.experimental.kimi_k3_moonvit_v2.tt.projector import TT_Projector

RELATIVE_RMSE = 0.01


def check_projector(mesh_device, sp_axis, config, reference, bucket, grid) -> None:
    """The merged tokens of `grid`, padded to a quarter of the bucket's length (its length after merging);
    one chip runs its quarter (`MeshRows`)."""
    tt = TT_Projector(
        device_config(config, sp_axis),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    tt.load_torch_state_dict(reference.mm_projector.state_dict())

    ((_, h, w),) = grid
    rows = MeshRows(h * w // config.merge_area, bucket.padded_length // config.merge_area, sp_axis)
    x = random_tensor(rows.n, config.merge_area, config.hidden_size)
    with torch.no_grad():
        (golden,) = reference.mm_projector([rows.real_rows(x)])

    out = tt(rows.shard(x.reshape(rows.n, config.merged_dim), mesh_device), bucket.op_configs)
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=RELATIVE_RMSE)


@P150
@SYNTHETIC
@REAL
@BUCKET_PATCH_COUNTS
def test_projector(mesh_device, sp_axis, config, reference, bucket, size):
    check_projector(mesh_device, sp_axis, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_projector_small(mesh_device, sp_axis, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_projector(mesh_device, sp_axis, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)
