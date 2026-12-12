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


def table_rows(md: str) -> dict[str, list[str]]:
    """Return the cells of each row of the parity table, by IQM name."""
    lines = [line for line in md.splitlines() if line.startswith("|")]
    return {cells[0]: cells for cells in (line.strip("|").split("|") for line in lines[2:])}


def test_parity_smri_rows(tmp_path):
    """Each row shows its own IQM's values and differences, and whether it matches."""
    run_1 = {"cjv": 0.5, "cnr": 1.6, "efc": 0.7, "fber": 7842.0, "qi_1": 0.0, "size_x": 208}
    # each IQM off by its own amount, so a row paired with another IQM shows the wrong one
    port = {"cjv": 0.5, "cnr": 1.616, "efc": 0.714, "fber": 8077.26, "qi_1": 0.04, "size_x": 208}
    diffs = {"cjv": 0.0, "cnr": 0.01, "efc": 0.02, "fber": 0.03, "qi_1": 0.04, "size_x": 0.0}
    for name, data in {"run_1": run_1, "port": port}.items():
        pd.DataFrame(data, index=[0]).to_parquet(tmp_path / f"{name}.parquet")

    run_1_path, port_path = str(tmp_path / "run_1.parquet"), str(tmp_path / "port.parquet")
    md = make_parity_table(run_1_path, run_1_path, port_path)

    rows = table_rows(md)
    assert rows.keys() == run_1.keys()
    for iqm, diff in diffs.items():
        _, run_1_value, port_value, port_diff, run_2_diff, matches = rows[iqm]
        assert float(run_1_value) == run_1[iqm]
        assert float(port_value) == port[iqm]
        assert abs(float(port_diff) - diff) < 1e-9, iqm
        assert float(run_2_diff) == 0.0
        assert matches == str(diff == 0.0)
    assert "port **does not match** baseline" in md


def test_parity_smri_missing_iqm(tmp_path):
    """A port that lacks an IQM does not match, even when the others are equal."""
    pd.DataFrame({"cjv": 0.5, "efc": 0.7}, index=[0]).to_parquet(tmp_path / "run_1.parquet")
    pd.DataFrame({"cjv": 0.5}, index=[0]).to_parquet(tmp_path / "port.parquet")

    run_1_path, port_path = str(tmp_path / "run_1.parquet"), str(tmp_path / "port.parquet")
    md = make_parity_table(run_1_path, run_1_path, port_path)

    assert table_rows(md)["efc"][5] == "False"
    assert "port **does not match** baseline" in md
