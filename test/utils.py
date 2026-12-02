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
"""Utils for the test files"""

import json
from pathlib import Path

import nibabel as nb
import numpy as np


def save(path, data, affine=None):
    """Write ``data`` as a NIfTI image at ``path``, and return the path as a string."""
    nb.Nifti1Image(data, np.eye(4) if affine is None else affine).to_filename(path)
    return str(path)


def save_json(path, data) -> str:
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    return str(path)


def find_file(path: str | Path, name: str) -> str:
    """Searches for file name in path and returns first one it finds."""
    return str(list(Path(path).glob(f"**/{name}*"))[0])
