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
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from flyte.io import File
from nipype.interfaces.base.traits_extension import isdefined


def mriqc_loggers() -> None:
    """Give MRIQC's ``config.loggers`` the nipype loggers that its interfaces log through.

    MRIQC's loggers are set by ``mriqc.config.loggers.init()``, but it also reconfigures
    nipype's logging and the root logger for the whole process. Instead, this function only
    points the missing MRIQC loggers at nipype's own, the same ones ``init()`` would use.

    Without this, a warning fails with ``AttributeError: 'NoneType' object has
    no attribute 'warning'``.
    """
    from mriqc import config
    from nipype import logging as nipype_logging

    for name in ("workflow", "interface", "utils"):
        if getattr(config.loggers, name) is None:
            setattr(config.loggers, name, nipype_logging.getLogger(f"nipype.{name}"))


def run_interface(interface, cwd, environ: dict[str, str] | None = None, **inputs) -> dict:
    """Run a nipype interface in the folder ``cwd`` and return its defined outputs.

    Only pass defined values to the interface. ``None`` values are ignored. ``environ`` sets
    environment variables for the run, for programs that read a setting only from there
    (``ANTS_RANDOM_SEED``).

    The resource monitor is off for every run: if nipype's config turns it on, each run
    starts a thread that polls the process. Observability in Flyte is implemented differently
    and nipype's "artisanal" monitor will just consume resources for nothing.

    nipype changes the current directory of the whole process while the interface runs.
    In local mode, all tasks share that process, so never call this from two threads at
    once (for example through ``asyncio.to_thread``): see the primer, section 6.
    """

    for name, value in inputs.items():
        if value is not None:
            setattr(interface.inputs, name, value)

    if type(interface).__module__.startswith("mriqc"):
        mriqc_loggers()

    interface.resource_monitor = False

    environ = dict(environ or {})

    if environ and "environ" in interface.inputs.copyable_trait_names():
        interface.inputs.environ = interface.inputs.environ | environ
        environ.clear()

    with set_environ(**environ):
        result = interface.run(cwd=str(cwd))

    if result.outputs is None:  # an interface without outputs, such as a bare CommandLine
        return {}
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


@contextmanager
def set_environ(**values: str | None) -> Iterator[None]:
    """Set environment variables inside a ``with`` block, then restore them.

    A ``None`` value leaves that variable as it is. ``os.environ`` belongs to the whole
    process, so the threads rule of :func:`run_interface` applies here too.
    """
    saved = {name: os.environ.get(name) for name in values}  # None: it was not set

    try:
        # set env
        for k, v in values.items():
            if v is not None:
                os.environ[k] = v
        yield  # the body of the with block runs here
    finally:  # even when the body raises
        # clear environment variables
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
            else:
                os.environ.pop(k, None)
