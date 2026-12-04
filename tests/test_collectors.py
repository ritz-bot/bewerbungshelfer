"""Offline mocked unit tests for §44b TDM compliance and BA/Arbeitnow collectors."""

from __future__ import annotations

import httpx
import pytest
from pytest_httpx import HTTPXMock

from data_pipeline.arbeitnow_collector import ARBEITNOW_API_URL, collect_arbeitnow_jobs
from data_pipeline.ba_collector import (
    BA_DETAILS_V4,
    BA_SEARCH_ENDPOINT,
    collect_ba_jobs,
    encode_refnr,
    extract_description,
)
from data_pipeline.tdm_compliance import check_tdm_optout, strip_html


def test_strip_html_and_encode_refnr() -> None:
    assert encode_refnr("10000-1183999289-S") == "MTAwMDAtMTE4Mzk5OTI4OS1T"
    cleaned = strip_html("<p>Hallo <b>Welt</b></p><ul><li>Python</li><li>PyTorch</li></ul>")
    assert "Hallo Welt" in cleaned
    assert "Python" in cleaned and "PyTorch" in cleaned


def test_extract_description_supports_v3_and_v4_keys() -> None:
    assert extract_description({"stellenbeschreibung": "<p>Test v4</p>"}) == "Test v4"
    assert extract_description({"stellenangebotsBeschreibung": "<p>Test v3</p>"}) == "Test v3"


def test_tdm_optout_respects_robots_and_header(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://example.de/robots.txt",
        text="User-agent: *\nDisallow: /private/\n",
    )
    res_blocked = check_tdm_optout("https://example.de/private/jobs")
    assert res_blocked.allowed is False
    assert res_blocked.robots_allowed is False

    httpx_mock.add_response(
        url="https://open.de/robots.txt",
        text="User-agent: *\nAllow: /\n",
    )
    res_header = check_tdm_optout(
        "https://open.de/jobs",
        response_headers={"TDM-Reservation": "1"},
    )
    assert res_header.allowed is False
    assert res_header.tdm_reservation_header == "1"


def test_collect_ba_jobs_two_step_flow_and_min_chars(httpx_mock: HTTPXMock) -> None:
    refnr = "10000-9999999999-S"
    b64 = encode_refnr(refnr)
    long_desc = "<p>Wir suchen eine*n Werkstudent*in im Bereich Machine Learning & Python. " * 12

    httpx_mock.add_response(
        url="https://rest.arbeitsagentur.de/robots.txt",
        status_code=404,
    )
    httpx_mock.add_response(
        url="https://rest.arbeitsagentur.de/robots.txt",
        status_code=404,
    )
    httpx_mock.add_response(
        url=httpx.URL(BA_SEARCH_ENDPOINT, params={"was": "Werkstudent ML", "size": 10, "page": 1}),
        json={
            "ergebnisliste": [
                {
                    "referenznummer": refnr,
                    "stellenangebotsTitel": "Werkstudent Machine Learning (m/w/d)",
                    "firma": "Beispiel Tech GmbH",
                    "stellenlokationen": [{"adresse": {"ort": "Kaiserslautern"}}],
                }
            ]
        },
    )
    httpx_mock.add_response(
        url=f"{BA_DETAILS_V4}/{b64}",
        json={"stellenbeschreibung": long_desc},
    )

    jobs = collect_ba_jobs(queries=["Werkstudent ML"], limit=5, min_chars=200, delay_s=0.0)
    assert len(jobs) == 1
    assert jobs[0]["source"] == "bundesagentur"
    assert jobs[0]["external_id"] == refnr
    assert jobs[0]["title"] == "Werkstudent Machine Learning (m/w/d)"
    assert jobs[0]["company"] == "Beispiel Tech GmbH"
    assert jobs[0]["location"] == "Kaiserslautern"
    assert len(jobs[0]["description"]) >= 200


def test_collect_arbeitnow_jobs_filters_tech_and_dedups(httpx_mock: HTTPXMock) -> None:
    tech_desc = "<p>Join our Berlin backend engineering team working with Python and Docker. " * 10
    finance_desc = "<p>Paid international accounts payable role maintaining fixed assets. " * 12

    httpx_mock.add_response(url="https://www.arbeitnow.com/robots.txt", status_code=404)
    httpx_mock.add_response(url="https://www.arbeitnow.com/robots.txt", status_code=404)
    httpx_mock.add_response(
        url=httpx.URL(ARBEITNOW_API_URL, params={"page": 1}),
        json={
            "data": [
                {
                    "slug": "python-werkstudent-berlin",
                    "title": "Working Student Python Backend Engineer",
                    "company_name": "Berlin AI GmbH",
                    "location": "Berlin",
                    "remote": True,
                    "tags": ["Python", "Backend"],
                    "job_types": ["working student"],
                    "url": "https://www.arbeitnow.com/jobs/python-werkstudent-berlin",
                    "description": tech_desc,
                },
                {
                    "slug": "accounts-payable-manager",
                    "title": "Accounts Payable Manager (f/m/d)",
                    "company_name": "Finance GmbH",
                    "location": "Berlin",
                    "remote": False,
                    "tags": ["Finance", "Accounting"],
                    "job_types": ["full time"],
                    "url": "https://www.arbeitnow.com/jobs/accounts-payable-manager",
                    "description": finance_desc,
                },
            ]
        },
    )

    jobs = collect_arbeitnow_jobs(limit=5, max_pages=1, min_chars=200, delay_s=0.0)
    assert len(jobs) == 1
    assert jobs[0]["source"] == "arbeitnow"
    assert jobs[0]["external_id"] == "python-werkstudent-berlin"


def test_collect_arbeitnow_raises_on_tdm_optout(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url="https://www.arbeitnow.com/robots.txt",
        text="User-agent: *\nDisallow: /api/\n",
    )
    with pytest.raises(PermissionError, match="opt-out"):
        collect_arbeitnow_jobs(limit=5, max_pages=1)
