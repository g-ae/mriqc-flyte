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
"""Entrypoint for the MRIQC Flyte CLI."""

from itertools import chain
from pathlib import Path

import flyte
import mriqc.cli.parser
from mriqc import config

from mriqc_flyte.main import main as mriqc_main
from mriqc_flyte.models import AnatInput, anat_input_from_path
from mriqc_flyte.settings import AnatSettings


def build_inputs(argv: list[str] | None) -> tuple[list[AnatInput], AnatSettings]:
    """Parse ``argv`` as MRIQC does, then build an ``AnatInput`` for each T1w and T2w scan it
    selects, and the settings from ``mriqc.config``. Other modalities get a warning.
    """

    mriqc.cli.parser.parse_args(argv)

    dataset = list(
        chain(
            config.workflow.inputs.get("t1w", []),
            config.workflow.inputs.get("t2w", []),
        )
    )

    # MRIQC also selects bold, dwi and FLAIR scans, which the port can't process yet
    if skipped := sorted(config.workflow.inputs.keys() - {"t1w", "t2w"}):
        config.loggers.cli.warning("mriqc-flyte skips the scans of %s.", ", ".join(skipped))

    layout = config.execution.layout

    return [
        anat_input_from_path(layout.root, str(Path(path).relative_to(layout.root)), layout)
        for path in dataset
    ], AnatSettings.from_mriqc_config()


def main(argv: list[str] | None = None) -> None:
    """Main entrypoint for the MRIQC Flyte CLI."""
    flyte.init()
    inputs, settings = build_inputs(argv)
    flyte.with_runcontext(mode="local").run(
        mriqc_main,
        inputs=inputs,
        settings=settings,
        output_dir=str(config.execution.output_dir),
    )
