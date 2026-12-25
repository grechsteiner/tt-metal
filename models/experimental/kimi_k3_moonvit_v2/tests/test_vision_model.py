# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: the full `TT_MoonViT_Vision_Model` (patch embed, all 27 encoder blocks, final norm, patch merger,
projector) against the reference `KimiK3VisionModel` in fp32 (`goldens.to_fp32`), on small images.
Not the bf16 reference: its own rounding is larger than the device's error. `test_full_size.py`
runs it on a full-size image against the saved fp32 outputs. Each grid runs in every bucket that holds it, one after
the other on the same weights, each against the reference.

`test_vision_model_video` runs small video chunks of 2 to 4 frames: the time embedding, RoPE repeated per frame,
attention over every frame of the chunk and the merger's mean over frames.

`test_vision_model_small_image` is the CI end-to-end check: a 48x48-patch image (672x672 px), so the
CPU reference takes seconds. CI runs it with the checkpoint's weights. The config and kernels stay at
production size.

`test_replay_alternates_buckets` replays the traces of every bucket in turn and checks that none changes another's
output."""

from __future__ import annotations

import copy
import itertools

import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    REAL,
    assert_quality_parts,
    RING,
    RING_TRACE,
    ModelTraces,
    assert_same_as_untraced,
    random_patches,
    ring_parallel,
)
from models.experimental.kimi_k3_moonvit_v2.tests.goldens import to_fp32
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    ATTENTION_GRIDS,
    MODEL_SMALL_IMAGE_GRIDS,
    MODEL_VIDEO_GRIDS,
    bucket_grid,
    grid_id,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import BUCKETS
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Vision_Model


PCC = 0.99
RELATIVE_RMSE = 0.07


def build_model(mesh_device, sp_axis, num_links, config, reference) -> TT_MoonViT_Vision_Model:
    sequence_parallel, ccl = ring_parallel(mesh_device, sp_axis, num_links)
    tt = TT_MoonViT_Vision_Model(config, mesh_device=mesh_device, sequence_parallel=sequence_parallel, ccl=ccl)
    tt.load_torch_state_dict(reference.state_dict())
    return tt


def check_vision_model(mesh_device, sp_axis, num_links, config, reference, grid) -> None:
    """The model on the ring on random patches of `grid`, in every bucket that holds it, against the fp32 reference
    computed here. Every bucket runs and is logged before any failure is raised."""
    tt = build_model(mesh_device, sp_axis, num_links, config, reference)
    pixels, grid_thws = random_patches(config, grid)
    with torch.no_grad():
        (golden,) = to_fp32(copy.deepcopy(reference))(pixels.float(), grid_thws)
    (grid_row,) = grid
    parts = [
        (f"in {bucket.padded_length} rows", golden, tt.run(pixels, grid_thws, bucket))
        for bucket in tt.buckets
        if bucket.bucket_config.holds(*grid_row)
    ]
    assert parts
    assert_quality_parts(parts, PCC, RELATIVE_RMSE, grid_id(grid))


@RING
@SYNTHETIC
@REAL
@ATTENTION_GRIDS
def test_vision_model(mesh_device, sp_axis, num_links, config, reference, grid):
    check_vision_model(mesh_device, sp_axis, num_links, config, reference, grid)


@RING
@SYNTHETIC
@REAL
@MODEL_VIDEO_GRIDS
def test_vision_model_video(mesh_device, sp_axis, num_links, config, reference, grid):
    check_vision_model(mesh_device, sp_axis, num_links, config, reference, grid)


@RING
@SYNTHETIC
@REAL
@MODEL_SMALL_IMAGE_GRIDS
def test_vision_model_small_image(mesh_device, sp_axis, num_links, config, reference, grid):
    check_vision_model(mesh_device, sp_axis, num_links, config, reference, grid)


# The cases of `test_replay_alternates_buckets`: in each, one grid per bucket (`grids.BUCKET_GRIDS`), of different
# frame counts. Over the cases, each bucket gets every frame count it serves.
ALTERNATING_GRIDS = [
    [
        bucket_grid(bucket, "large", bucket.frame_counts[(case + i) % len(bucket.frame_counts)])[0]
        for i, bucket in enumerate(BUCKETS)
    ]
    for case in range(max(len(bucket.frame_counts) for bucket in BUCKETS))
]
# The buckets it replays, by index: every bucket follows every bucket, itself included.
ALTERNATING_TURNS = [index for pair in itertools.product(range(len(BUCKETS)), repeat=2) for index in pair]


@RING_TRACE
@SYNTHETIC
@REAL
def test_replay_alternates_buckets(mesh_device, sp_axis, num_links, config, reference):
    """Replays of the buckets in turn, with the inputs of each written once before them: every replay must give
    that grid's untraced output exactly, so no replay writes over another bucket's inputs, gather buffers or traces.
    """
    tt = build_model(mesh_device, sp_axis, num_links, config, reference)
    cases = []
    for grids in ALTERNATING_GRIDS:
        case = []
        for bucket_config, (t, h, w) in zip(BUCKETS, grids, strict=True):
            pixels, grid_thws = random_patches(config, [(t, h, w)], seed=t)
            bucket, frames = tt.prepare_inputs(pixels, grid_thws)
            assert (bucket.padded_length, frames) == (bucket_config.padded_length, t)
            out = tt(bucket, frames)
            merged_n = h * w // config.merge_area
            case.append((pixels, grid_thws, merged_n, tt.gather_output(out, logical_n=merged_n)))
            ttnn.deallocate(out)
        cases.append(case)

    with ModelTraces(tt) as traces:
        for case in cases:
            prepared = [tt.prepare_inputs(pixels, grid_thws) for pixels, grid_thws, _, _ in case]
            for turn in ALTERNATING_TURNS:
                bucket, frames = prepared[turn]
                *_, merged_n, untraced = case[turn]
                out = tt.gather_output(traces.replay(bucket, frames), logical_n=merged_n)
                assert_same_as_untraced(untraced, out, f"{bucket.padded_length} rows, {frames} frames")
