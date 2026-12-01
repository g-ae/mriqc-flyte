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
"""Tests for types defined in `src/mriqc_flyte/models.py`"""

import dataclasses

import flyte
import pytest
from flyte.io import File

from mriqc_flyte.models import AnatInput

env = flyte.TaskEnvironment(name="test-types")


@env.task
async def pass_anat_input(x: AnatInput) -> AnatInput:
    return x


@pytest.fixture
def anat(tmp_path):
    """An ``AnatInput`` with the test T1w's values, around a stand-in file."""
    path = tmp_path / "sub-50137_T1w.nii.gz"
    path.write_bytes(b"not an image")
    return AnatInput(
        in_file=File.from_local_sync(str(path)),
        bids_relpath="sub-50137/anat/sub-50137_T1w.nii.gz",
        modality="T1w",
        metadata={"FileSize": 0.0062345, "FileSizeUnits": "GB", "NumberOfVolumes": 1},
        entities={
            "subject": "50137",
            "datatype": "anat",
            "suffix": "T1w",
            "extension": ".nii.gz",
        },
    )


def test_round_trip(anat):
    out = flyte.run(pass_anat_input, x=anat).outputs()[0]
    assert isinstance(out, AnatInput)
    assert out.in_file.path == anat.in_file.path
    assert out.bids_relpath == anat.bids_relpath
    assert out.modality == anat.modality

    # dict content
    assert tuple(out.metadata.keys()) == tuple(anat.metadata.keys())
    assert tuple(out.metadata.values()) == tuple(anat.metadata.values())
    assert tuple(out.entities.keys()) == tuple(anat.entities.keys())
    assert tuple(out.entities.values()) == tuple(anat.entities.values())


def test_frozen(anat):
    with pytest.raises(dataclasses.FrozenInstanceError):
        anat.modality = "test"
