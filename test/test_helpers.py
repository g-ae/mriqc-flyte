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
"""Tests for the helper functions."""

import asyncio
import os
from os import listdir
from pathlib import Path

import numpy as np
from flyte.io import File
from mriqc import config
from nipype.interfaces.base import CommandLine, SimpleInterface, TraitedSpec, traits
from niworkflows.interfaces.nibabel import ApplyMask
from utils import save

from mriqc_flyte._helpers import (
    localize,
    mriqc_loggers,
    new_workdir,
    run_interface,
    set_environ,
    upload,
    upload_list,
)


def test_run_interface(tmp_path):
    t1w = save(tmp_path / "t1w.nii.gz", np.ones((4, 4, 4), dtype="float32"))
    mask = save(tmp_path / "mask.nii.gz", np.ones((4, 4, 4), dtype="uint8"))
    cwd = new_workdir(tmp_path, "applymask")
    outputs = run_interface(ApplyMask(), cwd, in_file=t1w, in_mask=mask, threshold=None)
    print(outputs)  # pytest -s shows it
    assert (
        len(outputs) == 1
        and isinstance(outputs["out_file"], str)
        and outputs["out_file"].startswith(cwd)
    )


def test_new_workdir(tmp_path):
    first = new_workdir(tmp_path, "step")
    second = new_workdir(tmp_path, "step")
    fpath = Path(first)
    spath = Path(second)
    fname = fpath.parent.name if not fpath.is_dir() else fpath.name
    sname = spath.parent.name if not spath.is_dir() else spath.name
    assert (
        first != second
        and len(listdir(first)) == 0
        and len(listdir(second)) == 0
        and fname.startswith("step-")
        and sname.startswith("step-")
    )


def test_mriqc_loggers(monkeypatch):
    monkeypatch.setattr(config.loggers, "interface", None)
    mriqc_loggers()
    assert config.loggers.interface is not None


def test_conform_image_gets_the_loggers(tmp_path, monkeypatch):
    from mriqc.interfaces import ConformImage

    monkeypatch.setattr(config.loggers, "interface", None)

    t1w = save(tmp_path / "t1w.nii.gz", np.ones((4, 4, 4), dtype="float32"))
    run_interface(ConformImage(), cwd=tmp_path, in_file=t1w)
    assert config.loggers.interface is not None


def test_resource_monitor_off(tmp_path):
    t1w = save(tmp_path / "t1w.nii.gz", np.ones((4, 4, 4), dtype="float32"))
    mask = save(tmp_path / "mask.nii.gz", np.ones((4, 4, 4), dtype="uint8"))
    interface = ApplyMask()
    assert interface.resource_monitor  # nipype's default
    run_interface(interface, new_workdir(tmp_path, "applymask"), in_file=t1w, in_mask=mask)
    assert interface.resource_monitor is False


def test_localize(tmp_path):
    (tmp_path / "a.nii.gz").write_bytes(b"a")
    a = File.from_local_sync(str(tmp_path / "a.nii.gz"))
    path, nothing, paths = asyncio.run(localize(a, None, [a, a]))
    assert path == str(tmp_path / "a.nii.gz")
    assert nothing is None
    assert tuple(paths) == (a.path, a.path)


def test_upload_none():
    out = asyncio.run(upload(None))
    assert out is None


def test_upload_file(tmp_path):
    (tmp_path / "a.nii.gz").write_bytes(b"a")
    out = asyncio.run(upload(tmp_path / "a.nii.gz"))

    assert out.path == str(tmp_path / "a.nii.gz")


def upload_list_file(tmp_path):
    files = [(tmp_path / f"file{i}.nii.gz").write_bytes(b"a") for i in range(4)]
    out = asyncio.run(upload_list(files))

    for i in range(len(out)):
        assert out[i].path == str(tmp_path / f"file{i}.nii.gz")


def test_set_environ(monkeypatch):
    monkeypatch.setenv("KEPT", "before")
    monkeypatch.delenv("ADDED", raising=False)
    with set_environ(KEPT="during", ADDED="during"):
        assert os.environ["KEPT"] == "during"
    assert os.environ.get("KEPT") == "before"
    assert os.environ.get("ADDED") is None
    # None leaves a variable as it is, whether it was set or not
    with set_environ(KEPT=None, ADDED=None):
        assert os.environ["KEPT"] == "before"
        assert "ADDED" not in os.environ
    assert os.environ["KEPT"] == "before"


class _ReadEnvironOutputSpec(TraitedSpec):
    value = traits.Str()


class ReadEnviron(SimpleInterface):
    """A Python interface, like niworkflows' registration: it has no ``environ`` input."""

    output_spec = _ReadEnvironOutputSpec

    def _run_interface(self, runtime):
        self._results["value"] = os.environ.get("MRIQC_FLYTE_TEST", "<unset>")
        return runtime


def test_run_interface_environ_python(tmp_path, monkeypatch):
    monkeypatch.delenv("MRIQC_FLYTE_TEST", raising=False)
    outputs = run_interface(ReadEnviron(), tmp_path, environ={"MRIQC_FLYTE_TEST": "seen"})
    assert outputs.get("value") == "seen"
    assert os.environ.get("MRIQC_FLYTE_TEST") is None


def test_run_interface_environ_command(tmp_path, monkeypatch):
    monkeypatch.delenv("MRIQC_FLYTE_TEST", raising=False)
    cmd = CommandLine(command="sh", args="-c 'printenv MRIQC_FLYTE_TEST > seen.txt'")
    run_interface(cmd, tmp_path, environ={"MRIQC_FLYTE_TEST": "seen"})
    assert (tmp_path / "seen.txt").read_text() == "seen\n"
    # The nipype way: in the command's own environment, never in the process's
    assert cmd.inputs.environ == {"MRIQC_FLYTE_TEST": "seen"}
    assert os.environ.get("MRIQC_FLYTE_TEST") is None
