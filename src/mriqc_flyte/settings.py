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
"""AnatSettings (replaces reads of mriqc.config)"""

import random
from dataclasses import dataclass


def _draw_seeds(master: int) -> tuple[int, int]:
    """The ANTs and NumPy seeds, drawn as ``mriqc.config.seeds.init()`` draws them."""
    rng = random.Random(master)
    ants_seed = rng.randint(1, 65536)
    numpy_seed = rng.randint(1, 65536)

    return ants_seed, numpy_seed


# kw_only: the required field can sit among the others, and every call names its fields
@dataclass(frozen=True, kw_only=True)
class AnatSettings:
    """The MRIQC options the sMRI tasks need, so they don't read ``mriqc.config``."""

    template_id: str = "MNI152NLin2009cAsym"
    """Replaces ``config.workflow.template_id``."""
    omp_nthreads: int = 1
    """Replaces ``config.nipype.omp_nthreads``."""
    ants_float: bool = False
    """Replaces ``config.execution.ants_float``."""
    debug: bool = False
    """Replaces ``config.execution.debug``."""
    synthstrip_model: str
    """Replaces ``config.environment.synthstrip_path``."""
    dsname: str = "<unset>"
    """Replaces ``config.execution.dsname``."""
    random_seed: int | None = None
    """Replaces ``config.seeds.master``."""
    no_sub: bool = True
    """Replaces ``config.execution.no_sub``, but ``True`` by default so that tests never upload."""
    webapi_url: str = "https://mriqc.nimh.nih.gov:443/api/v1"
    """Replaces ``config.execution.webapi_url``."""
    webapi_token: str = "<secret_token>"
    """Replaces ``config.execution.webapi_token``."""
    upload_strict: bool = False
    """Replaces ``config.execution.upload_strict``."""

    @property
    def ants_seed(self) -> int | None:
        """The ANTs seed, drawn from ``random_seed`` as MRIQC does; ``None`` without it."""
        if self.random_seed is None:
            return None

        return _draw_seeds(self.random_seed)[0]

    @property
    def numpy_seed(self) -> int | None:
        """Numpy seed, drawn from ``random_seed`` as MRIQC does; ``None`` without it."""
        if self.random_seed is None:
            return None

        return _draw_seeds(self.random_seed)[1]

    @property
    def registration_flavor(self) -> str:
        """``"fast"`` in debug mode, ``"testing"`` otherwise, as MRIQC chooses."""
        return "fast" if self.debug else "testing"

    @classmethod
    def from_mriqc_config(cls) -> "AnatSettings":
        """Make an ``AnatSettings`` with the values in ``mriqc.config``."""
        # Here, not at the top: importing it takes a second and loads nipype
        from mriqc import config

        # Trap: without FreeSurfer this is None, and str(None) is "None"
        if config.environment.synthstrip_path is None:
            raise RuntimeError("MRIQC found no SynthStrip model")
        return cls(
            template_id=config.workflow.template_id,
            omp_nthreads=config.nipype.omp_nthreads,
            ants_float=config.execution.ants_float,
            debug=config.execution.debug,
            synthstrip_model=str(config.environment.synthstrip_path),
            dsname=config.execution.dsname,
            random_seed=config.seeds.master,
            no_sub=config.execution.no_sub,
            webapi_url=config.execution.webapi_url,
            webapi_token=config.execution.webapi_token,
            upload_strict=config.execution.upload_strict,
        )
