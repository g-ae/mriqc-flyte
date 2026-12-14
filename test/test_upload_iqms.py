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
"""Tests for the ``upload_iqms`` node"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from mriqc_flyte.anat import upload_iqms_impl
from mriqc_flyte.settings import AnatSettings

_ID = "0123456789abcdef01234567"


def JSON():
    return {"_id": _ID}


@pytest.fixture
def iqms():
    docs_dir = Path(__file__).parent.parent / "docs" / "parity-smri"
    file_name = "sub-50137_T1w+iqms"

    return docs_dir / f"{file_name}.parquet"


def test_upload_iqms_201(monkeypatch, tmp_path, iqms):
    call_data = {}

    def fake_post(url, headers, data, timeout):
        call_data["url"] = url
        call_data["headers"] = headers
        return SimpleNamespace(status_code=201, text="", json=JSON)

    monkeypatch.setattr(requests, "post", fake_post)

    settings = AnatSettings(synthstrip_model="model.pt", upload_strict=False)
    res = upload_iqms_impl(
        in_iqms=iqms,
        endpoint=settings.webapi_url,
        auth_token=settings.webapi_token,
        strict=settings.upload_strict,
        cwd=tmp_path,
    )

    assert res == _ID
    assert call_data["url"] == settings.webapi_url + "/T1w"
    assert call_data["headers"]["Authorization"] == settings.webapi_token


def test_upload_iqms_500(monkeypatch, tmp_path, iqms):
    call_data = {}

    def fake_post(url, headers, data, timeout):
        call_data["url"] = url
        call_data["headers"] = headers
        return SimpleNamespace(status_code=500, text="", json=lambda: {"_status": "ERR"})

    monkeypatch.setattr(requests, "post", fake_post)

    settings = AnatSettings(synthstrip_model="model.pt", upload_strict=False)
    res = upload_iqms_impl(
        in_iqms=iqms,
        endpoint=settings.webapi_url,
        auth_token=settings.webapi_token,
        strict=settings.upload_strict,
        cwd=tmp_path,
    )

    assert res is None
    assert call_data["url"] == settings.webapi_url + "/T1w"
    assert call_data["headers"]["Authorization"] == settings.webapi_token


def test_upload_iqms_500_strict(monkeypatch, tmp_path, iqms):
    def fake_post(url, headers, data, timeout):
        return SimpleNamespace(status_code=500, text="", json=JSON)

    monkeypatch.setattr(requests, "post", fake_post)

    settings = AnatSettings(synthstrip_model="model.pt", upload_strict=True)

    with pytest.raises(RuntimeError):
        upload_iqms_impl(
            in_iqms=iqms,
            endpoint=settings.webapi_url,
            auth_token=settings.webapi_token,
            strict=settings.upload_strict,
            cwd=tmp_path,
        )


def test_upload_iqms_empty_token(monkeypatch, tmp_path, iqms):
    call_data = {}

    def fake_post(url, headers, data, timeout):
        call_data["url"] = url
        call_data["headers"] = headers
        return SimpleNamespace(status_code=201, text="", json=JSON)

    monkeypatch.setattr(requests, "post", fake_post)

    settings = AnatSettings(synthstrip_model="model.pt", upload_strict=False)

    res = upload_iqms_impl(
        in_iqms=iqms,
        endpoint=settings.webapi_url,
        auth_token="",
        strict=settings.upload_strict,
        cwd=tmp_path,
    )

    assert res is None
    assert call_data == {}  # nothing was posted


def test_upload_iqms_empty_token_strict(monkeypatch, tmp_path, iqms):
    call_data = {}

    def fake_post(url, headers, data, timeout):
        call_data["url"] = url
        call_data["headers"] = headers
        return SimpleNamespace(status_code=201, text="", json=JSON)

    monkeypatch.setattr(requests, "post", fake_post)

    settings = AnatSettings(synthstrip_model="model.pt", upload_strict=True)

    with pytest.raises(RuntimeError):
        upload_iqms_impl(
            in_iqms=iqms,
            endpoint=settings.webapi_url,
            auth_token="",
            strict=settings.upload_strict,
            cwd=tmp_path,
        )
    assert call_data == {}
