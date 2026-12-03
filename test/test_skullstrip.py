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
from flyte.io import File

from mriqc_flyte import shared
from mriqc_flyte.models import SkullStrip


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
        print("kwargs data wola", kwargs)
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
    assert calls["n4_post"]["in_file"].path == str(tmp_path / "clipped_corrected.nii.gz")
    assert calls["n4_post"]["mask"].path == str(
        tmp_path / "clipped_corrected_desc-brain_mask.nii.gz"
    )

    assert calls["n4_pre"]["nthreads"] == 3
    assert calls["synthstrip"]["nthreads"] == 3
    assert calls["n4_pre"]["nthreads"] == 3

    assert isinstance(out, SkullStrip)
