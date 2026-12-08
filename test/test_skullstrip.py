# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Test for full SkullStrip worklfow (synthstrip_wf)."""

import flyte
import pytest
from flyte.io import File

from mriqc_flyte import shared
from mriqc_flyte.models import SkullStrip
from mriqc_flyte.shared import skullstrip
from mriqc_flyte.testing import TOLERANCES, assert_images_close, baseline_node, dice


@pytest.mark.baseline
@pytest.mark.binaries
def test_skullstrip_wf():
    pre_clip_data = baseline_node("run-1", "synthstrip_wf", "pre_clip")

    in_file = File.from_local_sync(pre_clip_data["inputs"]["in_file"])

    baseline_synthstrip = baseline_node("run-1", "synthstrip_wf", "synthstrip")
    print(baseline_synthstrip)

    model = baseline_synthstrip["inputs"]["model"]

    out: SkullStrip = flyte.run(skullstrip, in_file=in_file, model=model, nthreads=1).outputs()[0]

    baseline_post_n4 = baseline_node("run-1", "synthstrip_wf", "post_n4")

    baseline_corrected = baseline_post_n4["outputs"]["output_image"]
    baseline_bias = baseline_post_n4["outputs"]["bias_image"]
    baseline_mask = baseline_synthstrip["outputs"]["out_mask"]

    # The baseline goes first: the tolerance is relative to it
    rtol = TOLERANCES["n4"]["rtol"]
    assert_images_close(baseline_corrected, out.corrected.path, rtol=rtol, atol=0)
    assert_images_close(baseline_bias, out.bias.path, rtol=rtol, atol=0)
    assert dice(baseline_mask, out.mask.path) >= TOLERANCES["synthstrip"]["dice"]


def test_skullstrip_wiring(tmp_path, monkeypatch):
    """Which file goes where, with the four child tasks replaced, so CI runs it."""
    calls = {}

    def file(name):
        path = tmp_path / name
        path.touch()
        return File.from_local_sync(str(path))

    async def fake_clip_intensity(**kwargs):
        calls["clip_intensity"] = kwargs
        return file("clipped.nii.gz")

    async def fake_n4_pre(**kwargs):
        calls["n4_pre"] = kwargs
        return file("clipped_corrected.nii.gz")

    async def fake_synthstrip(**kwargs):
        calls["synthstrip"] = kwargs
        return file("clipped_corrected_desc-brain_mask.nii.gz")

    async def fake_n4_post(**kwargs):
        calls["n4_post"] = kwargs
        return SkullStrip(
            file("clipped_corrected.nii.gz"),
            kwargs["mask"],
            file("clipped_corrected_bias.nii.gz"),
        )

    monkeypatch.setattr(shared, "clip_intensity", fake_clip_intensity)
    monkeypatch.setattr(shared, "n4_pre", fake_n4_pre)
    monkeypatch.setattr(shared, "synthstrip", fake_synthstrip)
    monkeypatch.setattr(shared, "n4_post", fake_n4_post)

    in_file = file("conformed.nii.gz")
    run = flyte.run(shared.skullstrip, in_file=in_file, model="model.pt", nthreads=3)
    out = run.outputs()[0]
    assert calls["n4_pre"]["in_file"].path == str(tmp_path / "clipped.nii.gz")
    assert calls["synthstrip"]["in_file"].path == str(tmp_path / "clipped_corrected.nii.gz")
    assert calls["n4_post"]["in_file"].path == str(tmp_path / "clipped.nii.gz")
    assert calls["n4_post"]["mask"].path == str(
        tmp_path / "clipped_corrected_desc-brain_mask.nii.gz"
    )

    assert calls["clip_intensity"]["in_file"].path == in_file.path
    assert calls["synthstrip"]["model"] == "model.pt"
    assert calls["n4_pre"]["nthreads"] == 3
    assert calls["synthstrip"]["nthreads"] == 3
    assert calls["n4_post"]["nthreads"] == 3

    assert isinstance(out, SkullStrip)
