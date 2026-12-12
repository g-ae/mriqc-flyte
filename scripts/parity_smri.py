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
"""Print the sMRI parity table: the port's IQMs next to MRIQC's.

Reads MRIQC's IQM tables (the baseline's run-1 and run-2) and the port's, and prints a
Markdown table with one row per IQM: run-1's value, the port's, the relative differences of
the port and of run-2 to run-1 (``compare_iqms()``), and whether the port matches exactly.

The defaults are the layout of README.rst: the baseline mounted at ``/baseline``, and the
port's tables kept in ``docs/parity-smri/``. In the dev container, from the repository's root::

    python3 scripts/parity_smri.py > parity.md

``--run-1``, ``--run-2`` and ``--port`` take other paths to ``+iqms.parquet`` tables.
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from mriqc_flyte.testing import compare_iqms

DIR_PATH = os.path.dirname(Path(__file__).resolve())
BASE_TEST_FILE = "sub-50137_T1w+iqms.parquet"


def get_json_from_parquet_path(path: str | Path) -> str:
    """
    Takes the Parquet IQM file and returns the JSON's path.
    Simply removes .parquet and adds .json

    Input path must end with .parquet
    """

    path = str(path)

    assert path.endswith(".parquet"), "read_iqms's input must be a Parquet file"

    return path[: len(path) - 8] + ".json"


def read_iqms(path: str | Path) -> dict[str, float]:
    """
    Reads the IQMs given at ``path `` and returns the Parquet's data

    Expects ``path`` to be the Parquet file's path.
    """

    assert str(path).endswith(".parquet"), "read_iqms's input must be a Parquet file"

    return pd.read_parquet(path).T.to_dict()[0]


def dataframe_to_markdown_table(df: pd.DataFrame) -> str:
    """
    Takes a pandas DataFrame, and creates a Markdown table row by row,
    returns the Markdown table as a string.
    """

    # column names
    markdown_string = "|"
    for column in df.columns:
        markdown_string += column + "|"

    # column/value separation (|---|)
    markdown_string += "\n|"
    for _column in df.columns:
        markdown_string += "---|"

    # rows
    for _, row in df.iterrows():
        markdown_string += "\n|"
        for column in df.columns:
            markdown_string += str(row[column]) + "|"

    return markdown_string


def make_parity_table(
    run_1_parquet_path: str,
    run_2_parquet_path: str,
    port_parquet_path: str,
) -> str:
    run_1_data = read_iqms(run_1_parquet_path)
    run_2_data = read_iqms(run_2_parquet_path)
    port_data = read_iqms(port_parquet_path)

    sidecar_path = get_json_from_parquet_path(port_parquet_path)

    try:
        with open(sidecar_path) as f:
            sidecar = json.load(f)
    except FileNotFoundError:
        sidecar = ""

    metrics = list(run_1_data)
    # compare_iqms() returns its IQMs in no fixed order, so each row looks its IQM up by name
    port_diffs = compare_iqms(run_1_data, port_data)
    run_2_diffs = compare_iqms(run_1_data, run_2_data)

    out_file = pd.DataFrame(
        data={
            "metric": metrics,
            "run-1's value": [run_1_data[m] for m in metrics],
            "port's value": [port_data.get(m) for m in metrics],
            "relative diff of port to run-1": [port_diffs.get(m) for m in metrics],
            "relative diff of run-2 to run-1": [run_2_diffs.get(m) for m in metrics],
            # an IQM the port lacks has no difference, so it does not match
            "port matches": [port_diffs.get(m) == 0.0 for m in metrics],
        },
    )

    md_table = dataframe_to_markdown_table(out_file)
    matches = all(out_file["port matches"])

    # output
    output = "# mriqc-flyte parity table\n"
    output += "## IQMs paths:\n"
    output += f"- run-1 : `{run_1_parquet_path}`\n"
    output += f"- run-2 : `{run_2_parquet_path}`\n"
    output += f"- port : `{port_parquet_path}`\n"
    output += "## Port IQM metadata\n"
    output += "```json\n"
    output += sidecar if sidecar == "" else json.dumps(sidecar["bids_meta"], indent=4)
    output += "\n```\n"
    output += "## Parity table\n"
    output += md_table
    output += "\n## Port match\n"
    output += (
        f"**mriqc-flyte** port **{'matches' if matches else 'does not match'}** baseline "
        + f"(largest relative difference to run-1: **{max(port_diffs.values())}**)\n"
    )

    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser("parity_smri")
    parser.add_argument(
        "--run-1",
        help="Path to the IQM Parquet file of run-1",
        type=str,
        default=f"/baseline/run-1/out/sub-50137/anat/{BASE_TEST_FILE}",
        required=False,
    )
    parser.add_argument(
        "--run-2",
        help="Path to the IQM Parquet file of run-2",
        type=str,
        default=f"/baseline/run-2/out/sub-50137/anat/{BASE_TEST_FILE}",
        required=False,
    )
    parser.add_argument(
        "--port",
        help="Path to the IQM Parquet file of this port",
        type=str,
        default=str(Path(DIR_PATH).parent / "docs" / "parity-smri" / BASE_TEST_FILE),
        required=False,
    )
    args = parser.parse_args()

    make_parity_table(
        run_1_parquet_path=args.run_1,
        run_2_parquet_path=args.run_2,
        port_parquet_path=args.port,
    )
