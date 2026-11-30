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
"""Tests for types that the Flyte tasks return."""

import typing
from dataclasses import dataclass

import flyte
import pytest
from flyte.io import File

env = flyte.TaskEnvironment(name="types")


def get_test_file(tmp_path, file_name: str = "a.txt"):
    """Util function that creates a testing file in a temporary directory."""
    (tmp_path / file_name).write_text("a")
    return File.from_local_sync(str(tmp_path / file_name))


# Single File
@env.task
def pass_file(x: File) -> File:
    return x


def test_file(tmp_path):
    """Test that a file can be serialized for a Flyte task."""
    f = get_test_file(tmp_path)
    out = flyte.run(pass_file, x=f).outputs()[0]  # outputs() is a tuple
    assert out.path == f.path  # == on two Files also compares hidden state


# Optional File
@env.task
def file_none(x: File | None) -> File | None:
    return x


def test_file_optional_file(tmp_path):
    """Test that a file can be serialized for a "File | None" input for a Flyte task."""
    f = get_test_file(tmp_path)
    out = flyte.run(file_none, x=f).outputs()[0]  # outputs() is a tuple
    assert out.path == f.path  # == on two Files also compares hidden state


def test_file_optional_none():
    """Test that "None" can be used for a "File | None" input for a Flyte task."""
    out = flyte.run(file_none, x=None).outputs()[0]
    assert out is None


# list[File]
@env.task
def listfile(x: list[File]) -> list[File]:
    return x


def test_list_file(tmp_path):
    """Test that a list of Files can be correctly serialized and sent through a Flyte task"""
    files = [get_test_file(tmp_path, f"{i}.txt") for i in range(5)]
    out = flyte.run(listfile, x=files).outputs()[0]  # outputs() is a tuple
    right = [files[i].path == out[i].path for i in range(len(out))]
    set_right = set(right)
    assert len(out) == len(files) and len(set_right) == 1 and set_right.pop()


# dict[str, float | int]
@env.task
def dict_str_float_int(d: dict[str, float | int]) -> dict[str, float | int]:
    return d


def test_dataclass_dict_str_float_or_int():
    """dict[str, float | int] can be used as an input and return type while running flyte.run()."""
    d = {"a": 1.2, "b": 5.4, "c": 62}
    outputs = flyte.run(dict_str_float_int, d).outputs()[0]

    # are types right?
    right = [type(d[i]) is type(outputs[i]) for i in outputs]
    right_set = set(right)

    assert isinstance(outputs, dict) and len(right_set) == 1 and right_set.pop()


# Two outputs (tuple)
@env.task
def two_outputs(x: int) -> tuple[int, str]:
    return x, str(x)


def test_tuple():
    """Tuples are returned correctly from Flyte tasks"""
    test_val = 3
    run = flyte.run(two_outputs, x=test_val)
    assert (
        len(run.outputs()) == 2
        and run.outputs()[0] == test_val
        and run.outputs()[1] == str(test_val)
    )


# Scan dataclass
@dataclass(frozen=True)
class Scan:
    in_file: File
    bids_relpath: str


@env.task
def scan_dataclass(dc: Scan) -> Scan:
    return dc


def test_scan_dataclass(tmp_path):
    scan = Scan(in_file=get_test_file(tmp_path), bids_relpath=str(tmp_path / "test.nii.gz"))

    out = flyte.run(scan_dataclass, dc=scan).outputs()[0]

    assert (
        isinstance(out, Scan)
        and scan.in_file.path == out.in_file.path
        and scan.bids_relpath == out.bids_relpath
    )


# frozen dataclass holding a Scan, a list[File] and a metadata: dict[str, Any]
@dataclass(frozen=True)
class Frozen:
    scan: Scan
    listfile: list[File]
    metadata: dict[str, typing.Any]


@env.task
def frozen_dataclass(fd: Frozen) -> Frozen:
    return fd


def test_frozen_dataclass(tmp_path):
    # flyte can't serialize Path so str() is needed
    scan = Scan(get_test_file(tmp_path), str(tmp_path / "test.nii.gz"))
    listfile = [get_test_file(tmp_path)]
    metadata = {
        "RepetitionTime": 2.3,
        "FlipAngle": 9,
        "Manufacturer": "Siemens",
        "SliceTiming": [0.0, 1.15],
        "PhaseEncodingDirection": None,
    }
    fd = Frozen(scan, listfile, metadata)

    out = flyte.run(frozen_dataclass, fd=fd).outputs()[0]

    assert (
        fd.scan.in_file.path == out.scan.in_file.path
        and fd.metadata["SliceTiming"][0] == out.metadata["SliceTiming"][0]
        and isinstance(out.metadata["FlipAngle"], int)
    )


# bare dict[str, Any]
@env.task
def bare_dict(d: dict[str, typing.Any]) -> dict[str, typing.Any]:
    return d


@pytest.mark.xfail(reason="Cannot pickle None Value")
# Solution could be to have Flyte task return a `dict[str, Any | None]`.
# Dataclasses work because they are fully supported by Flyte.""",
def test_bare_dict():
    d = {
        "RepetitionTime": 2.3,
        "FlipAngle": 9,
        "Manufacturer": "Siemens",
        "SliceTiming": [0.0, 1.15],
        "PhaseEncodingDirection": None,
    }

    out = flyte.run(bare_dict, d=d).outputs()[0]

    assert (
        d["Manufacturer"] == out["Manufacturer"] and d["SliceTiming"][0] == out["SliceTiming"][0]
    )
