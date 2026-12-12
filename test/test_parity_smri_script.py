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
"""Tests for the parity sMRI script"""

import os
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


from parity_smri import make_parity_table


def test_parity_smri_matching(tmp_path):
    # create one parquet and use as all inputs, test if matches
    data = {"d1": 1.0, "d2": 2.0, "d3": 5.63434, "d4": 1000}

    parquet_path = str(tmp_path / "data.parquet")
    pd.DataFrame(data, index=[0]).to_parquet(path=parquet_path)

    md = make_parity_table(parquet_path, parquet_path, parquet_path)

    assert "port **matches** baseline" in md


def test_parity_smri_not_matching(tmp_path):
    # create two different parquets and test if matches
    data1 = {"d1": 1.0, "d2": 2.0, "d3": 5.63434, "d4": 1000}
    data2 = {"d1": 1.0, "d2": 2.0, "d3": 5.63434, "d4": 1001}

    parquet_path1 = str(tmp_path / "data1.parquet")
    pd.DataFrame(data1, index=[0]).to_parquet(path=parquet_path1)

    parquet_path2 = str(tmp_path / "data2.parquet")
    pd.DataFrame(data2, index=[0]).to_parquet(path=parquet_path2)

    md = make_parity_table(parquet_path1, parquet_path1, parquet_path2)

    assert "port **does not match** baseline" in md


@pytest.mark.baseline
def test_parity_smri_baseline():
    baseline = Path(os.getenv("MRIQC_FLYTE_BASELINE"))
    docs = Path(__file__).resolve().parent.parent / "docs"
    FILENAME = "sub-50137_T1w+iqms.parquet"
    md = make_parity_table(
        run_1_parquet_path=baseline / "run-1" / "out" / "sub-50137" / "anat" / FILENAME,
        run_2_parquet_path=baseline / "run-2" / "out" / "sub-50137" / "anat" / FILENAME,
        port_parquet_path=docs / "parity-smri" / FILENAME,
    )

    assert "|---|---|" in md
    assert "|run-1's value|port's value|" in md
    assert "|wm2max|" in md

    # match first | to last | in file
    table = r"\|.+\|"
    regex_results = re.findall(table, md, re.DOTALL)

    assert len(regex_results) == 1

    parity_table = regex_results[0]

    page = (docs / "parity-smri.md").read_text()
    # name the rows that differ, so that a failure says what to update
    stale = [row for row in parity_table.splitlines() if row not in page.splitlines()]
    assert parity_table in page, f"rerun scripts/parity_smri.py and paste its table: {stale}"
