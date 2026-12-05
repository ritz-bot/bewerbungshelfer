"""Unit tests for Duden / DIN 5008 salutation, address-block, and closing rules."""

from __future__ import annotations

from bewerbung.parsing.schemas import ContactPerson
from bewerbung.utils.salutation import build_closing, build_salutation, format_address_recipient


def test_prof_dr_duden_salutation_and_address_block() -> None:
    prof_f = ContactPerson(
        full_name="Anna Schmidt",
        last_name="Schmidt",
        titles=["Prof.", "Dr."],
        stated_salutation="Frau",
    )
    prof_m = ContactPerson(
        full_name="Max Müller",
        last_name="Müller",
        titles=["Prof.", "Dr."],
        stated_salutation="Herr",
    )
    # Address block keeps BOTH abbreviated titles + Herrn/Frau
    assert format_address_recipient("DFKI GmbH", prof_f) == [
        "DFKI GmbH",
        "Frau Prof. Dr. Anna Schmidt",
    ]
    assert format_address_recipient("RPTU", prof_m) == [
        "RPTU",
        "Herrn Prof. Dr. Max Müller",
    ]
    # Briefanrede spells out Professor/Professorin and DROPS Dr.!
    assert build_salutation(prof_f, language="de", tone="sie") == (
        "Sehr geehrte Frau Professorin Schmidt,"
    )
    assert build_salutation(prof_m, language="de", tone="sie") == (
        "Sehr geehrter Herr Professor Müller,"
    )


def test_dr_only_salutation() -> None:
    dr_f = ContactPerson(
        full_name="Clara Weber",
        last_name="Weber",
        titles=["Dr."],
        stated_salutation="Frau",
    )
    assert build_salutation(dr_f, language="de", tone="sie") == "Sehr geehrte Frau Dr. Weber,"


def test_unknown_gender_never_guesses_herr_or_frau() -> None:
    neutral = ContactPerson(
        full_name="Alex Schmidt",
        last_name="Schmidt",
        titles=[],
        stated_salutation="unknown",
    )
    sal = build_salutation(neutral, language="de", tone="sie")
    assert sal == "Guten Tag Alex Schmidt,"
    assert "Herr" not in sal and "Frau" not in sal
    assert build_salutation(None, language="de", tone="sie") == "Sehr geehrte Damen und Herren,"


def test_du_and_english_salutations_and_closings() -> None:
    person = ContactPerson(full_name="Lisa Becker", last_name="Becker", titles=["Dr."])
    assert build_salutation(person, language="de", tone="du") == "Hallo Lisa,"
    assert build_salutation(None, language="de", tone="du") == "Hallo liebes Recruiting-Team,"
    assert build_salutation(person, language="en", tone="english_formal") == "Dear Dr. Becker,"
    assert build_salutation(None, language="en", tone="english_formal") == "Dear Hiring Team,"

    # German closings NEVER take a trailing comma!
    assert build_closing(language="de", tone="sie") == "Mit freundlichen Grüßen"
    assert build_closing(language="de", tone="du") == "Viele Grüße"
    assert build_closing(language="en", tone="english_formal") == "Kind regards,"
    assert build_closing(language="en", tone="english_casual") == "Best regards,"
