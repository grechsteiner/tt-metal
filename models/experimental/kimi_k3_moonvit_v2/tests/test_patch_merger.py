# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Patch_Merger` on window-ordered rows against the reference `tpool_patch_merger` on raster
rows: still images (a reshape, exact) and video chunks of t frames (the mean over frames)."""

from __future__ import annotations

import torch

from models.experimental.kimi_k3_moonvit_v2.tt import host_prep
from models.experimental.kimi_k3_moonvit_v2.reference.modeling_kimi_k3 import tpool_patch_merger
from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    random_tensor,
    assert_quality,
    device_config,
    MeshRows,
    P150,
    SIMULATOR,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_IMAGES,
    BUCKET_VIDEOS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.patch_merger import TT_Patch_Merger


def check_patch_merger(mesh_device, sp_axis, config, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`MeshRows`)."""
    tt = TT_Patch_Merger(device_config(config, sp_axis))

    ((_, h, w),) = grid
    x = random_tensor(h * w, config.hidden_size)
    (golden,) = tpool_patch_merger(x, torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    golden = golden.reshape(-1, config.merged_dim)

    # A window is 4 consecutive rows and each chip's share is whole windows, so the merged tokens on
    # the mesh are those of its patch rows.
    rows = MeshRows(h * w, bucket.padded_length, sp_axis)
    merged = MeshRows(h * w // config.merge_area, bucket.padded_length // config.merge_area, sp_axis)
    out = tt(rows.shard(host_prep.to_window_order(x, h, w, config.merge_kernel_size), mesh_device))
    # A pure copy: the result must match exactly.
    golden, actual = merged.real_rows(golden), merged.gather(out, mesh_device)
    assert_quality(golden, actual)
    assert torch.equal(golden, actual)


@P150
@BUCKET_IMAGES
def test_patch_merger(mesh_device, sp_axis, config, bucket, size):
    check_patch_merger(mesh_device, sp_axis, config, bucket, bucket_grid(bucket, size))


def check_video_patch_merger(mesh_device, sp_axis, config, bucket, grid) -> None:
    """A chunk of t frames padded to the bucket's length; one chip runs its quarter (`MeshRows`). Each chip's share
    is whole windows of 4t rows, so the merged tokens on the mesh are those of its patch rows."""
    tt = TT_Patch_Merger(device_config(config, sp_axis))

    ((t, h, w),) = grid
    x = random_tensor(t * h * w, config.hidden_size)
    # The mean of the bf16 values in fp32, rounded once, as the device does.
    (golden,) = tpool_patch_merger(x.float(), torch.tensor(grid), merge_kernel_size=config.merge_kernel_size)
    golden = golden.reshape(-1, config.merged_dim).bfloat16()

    rows = MeshRows(t * h * w, bucket.padded_length, sp_axis)
    merged = MeshRows(h * w // config.merge_area, bucket.padded_length // (config.merge_area * t), sp_axis)
    out = tt(rows.shard(host_prep.to_window_order(x, h, w, config.merge_kernel_size, t), mesh_device), t)
    golden, actual = merged.real_rows(golden), merged.gather(out, mesh_device)
    assert_quality(golden, actual)


@P150
@BUCKET_VIDEOS
def test_patch_merger_video(mesh_device, sp_axis, config, bucket, t, size):
    check_video_patch_merger(mesh_device, sp_axis, config, bucket, bucket_grid(bucket, size, t))


@SIMULATOR
def test_patch_merger_small(mesh_device, sp_axis, config):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_patch_merger(mesh_device, sp_axis, config, SIMULATOR_BUCKET, SIMULATOR_GRID)
