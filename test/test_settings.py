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
"""Tests for settings.py."""

from pathlib import Path

import flyte
import pytest
from mriqc import config

from mriqc_flyte.settings import AnatSettings

env = flyte.TaskEnvironment("test_env")


def test_seeds_42():
    settings = AnatSettings(synthstrip_model="synthstrip.1.pt", random_seed=42)
    assert (settings.ants_seed, settings.numpy_seed) == (14593, 3279)


def test_from_mriqc_config(monkeypatch):
    # The container has FreeSurfer's model and GitHub Actions does not: set it in every
    # from_mriqc_config() test, or the test passes here and fails on CI
    model = Path("/models/synthstrip.1.pt")
    monkeypatch.setattr(config.workflow, "template_id", "abc")
    monkeypatch.setattr(config.nipype, "omp_nthreads", 4)
    monkeypatch.setattr(config.execution, "ants_float", True)
    monkeypatch.setattr(config.execution, "debug", True)
    monkeypatch.setattr(config.environment, "synthstrip_path", model)
    monkeypatch.setattr(config.execution, "dsname", "nametest")
    monkeypatch.setattr(config.seeds, "master", 42)
    monkeypatch.setattr(config.execution, "no_sub", False)
    monkeypatch.setattr(config.execution, "webapi_url", "https://example.org/api/v1")
    monkeypatch.setattr(config.execution, "webapi_token", "abc123")
    monkeypatch.setattr(config.execution, "upload_strict", True)

    settings = AnatSettings.from_mriqc_config()
    assert settings.template_id == "abc"
    assert settings.omp_nthreads == 4
    assert settings.ants_float
    assert settings.debug
    assert settings.synthstrip_model == str(model)
    assert settings.dsname == "nametest"
    assert settings.random_seed == 42
    assert not settings.no_sub
    assert settings.webapi_url == "https://example.org/api/v1"
    assert settings.webapi_token == "abc123"
    assert settings.upload_strict


def test_default_settings():
    """Test if default values are correct"""
    settings = AnatSettings(synthstrip_model="x")

    assert settings.template_id == "MNI152NLin2009cAsym"
    assert settings.omp_nthreads == 1
    assert not settings.ants_float
    assert not settings.debug
    assert settings.dsname == "<unset>"

    assert settings.ants_seed is None
    assert settings.numpy_seed is None
    assert settings.no_sub


def test_flavor():
    """Test if ``registration_flavor`` gives correct value from ``debug`` property"""
    settings_debug = AnatSettings(synthstrip_model="x", debug=True)
    assert settings_debug.registration_flavor == "fast"

    settings_nodebug = AnatSettings(synthstrip_model="x", debug=False)
    assert settings_nodebug.registration_flavor == "testing"


def test_missing_model(monkeypatch):
    monkeypatch.setattr(config.environment, "synthstrip_path", None)

    with pytest.raises(RuntimeError):
        AnatSettings.from_mriqc_config()


@env.task
def pass_anatsettings(settings: AnatSettings) -> AnatSettings:
    return settings


def test_flyte_carries_anatsettings():
    settings = AnatSettings(synthstrip_model="model.pt", debug=True)

    out = flyte.run(pass_anatsettings, settings=settings).outputs()[0]

    assert out == settings
    assert out.synthstrip_model == settings.synthstrip_model
    assert out.debug == settings.debug
    assert out.template_id == settings.template_id
