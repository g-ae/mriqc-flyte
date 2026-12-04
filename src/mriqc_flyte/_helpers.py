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
"""Helpers shared by all tasks: run a nipype interface, download inputs, upload outputs."""

import asyncio
import os
import tempfile
from pathlib import Path

from flyte.io import File
from nipype.interfaces.base.traits_extension import isdefined


def run_interface(interface, cwd, **inputs) -> dict:
    """Run a nipype interface in the folder ``cwd`` and return its defined outputs.

    Only pass defined values to the interface. ``None`` values are ignored.
    """

    for name, value in inputs.items():
        if value is not None:
            setattr(interface.inputs, name, value)

    result = interface.run(cwd=str(cwd))

    outputs = {}
    for name, value in result.outputs.get().items():
        if isdefined(value):
            outputs[name] = value

    return outputs


def new_workdir(parent: str | Path, name: str) -> str:
    """Create a new, empty folder ``<name>-<random>`` in ``parent`` and return its path.

    From ``tempfile.mkdtemp``:
        "Caller is responsible for deleting the directory when done with it."
    so the folder is never deleted.
    """
    os.makedirs(parent, exist_ok=True)
    return tempfile.mkdtemp(prefix=f"{name}-", dir=parent)


async def localize(*files: File | list[File] | None) -> list[str | list[str] | None]:
    """Download the given files and return their local paths, one entry per argument.

    ```python
    async def do(file: File) -> File:
        (local_path,) = await localize(file)
        ... # function
        return await upload(new_data)
    ```
    """

    async def one(f):
        if f is None:
            return None
        if isinstance(f, list):
            return list(await asyncio.gather(*(one(x) for x in f)))

        return await f.download()

    return list(await asyncio.gather(*(one(f) for f in files)))


async def upload(path: str | Path | None) -> File | None:
    """Turn a local path into a ``File`` that a task can return. ``None`` stays ``None``.

    ```python
    async def do(file: File) -> File:
        (local_path,) = await localize(file)
        ... # function
        return await upload(new_data)
    ```"""
    if path is None:
        return None

    return await File.from_local(path)


async def upload_list(paths: list[str | Path]) -> list[File]:
    """Upload several local paths at the same time, in the same order.

    ```python
    async def do(file: File) -> File:
        (local_path, ) = await localize(file)
        ... # function
        return await upload_list([data1_path, data2_path])
    ```
    """
    return list(await asyncio.gather(*(upload(f) for f in paths)))
