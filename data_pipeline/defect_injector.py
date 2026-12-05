"""Programmatic defect injector mirroring `linter.py` for auto-gradable eval & critique data.

Used in Week 3 (`eval/eval_set/flawed_30.jsonl`) and Week 7-8 synthetic data generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(slots=True)
class InjectedDefectResult:
    flawed_text: str
    injected_codes: list[str]
    descriptions: list[str]


def inject_defects(text: str, defect_codes: list[str]) -> InjectedDefectResult:
    """Apply deterministic German-application defects to a clean letter or CV."""
    flawed = text
    applied: list[str] = []
    descriptions: list[str] = []

    for code in defect_codes:
        if code == "CLICHE_DETECTED":
            flawed = (
                "Hiermit bewerbe ich mich auf Ihre Stelle. Mit großem Interesse habe ich "
                "Ihre Stellenausschreibung gelesen.\n\n" + flawed
            )
            applied.append(code)
            descriptions.append("Injected banned German cliché openers.")

        elif code == "CLOSING_COMMA_ERROR":
            if "Mit freundlichen Grüßen" in flawed and "Mit freundlichen Grüßen," not in flawed:
                flawed = flawed.replace("Mit freundlichen Grüßen", "Mit freundlichen Grüßen,", 1)
            else:
                flawed = flawed.rstrip() + "\n\nMit freundlichen Grüßen,\nMax Mustermann"
            applied.append(code)
            descriptions.append("Added illegal trailing comma after 'Mit freundlichen Grüßen'.")

        elif code == "LOWERCASE_FORMAL_PRONOUN":
            replaced = re.sub(
                r"\b(in|bei|für|mit|über)\s+(Ihnen|Ihrem|Ihre|Ihrer)\b",
                lambda m: f"{m.group(1)} {m.group(2).lower()}",
                flawed,
                count=2,
            )
            if replaced == flawed:
                replaced = (
                    flawed.rstrip()
                    + "\n\nGerne unterstütze ich bei ihnen im Team für ihre Ausschreibung."
                )
            flawed = replaced
            applied.append(code)
            descriptions.append("Lowercased formal German address pronoun ('ihnen'/'ihre').")

        elif code == "PROF_DR_SALUTATION_ERROR":
            flawed = "Sehr geehrte Frau Prof. Dr. Schmidt,\n\n" + flawed
            applied.append(code)
            descriptions.append("Injected wrong abbreviated 'Prof. Dr.' in Briefanrede.")

        elif code == "OUTDATED_LAW_120_240":
            flawed = (
                flawed.rstrip()
                + "\n\nMit meiner Aufenthaltserlaubnis darf ich "
                "120 ganze / 240 halbe Tage im Jahr arbeiten."
            )
            applied.append(code)
            descriptions.append("Injected outdated pre-2024 120/240 student work-day limit.")

        elif code == "XML_OR_META_LEAK":
            flawed = "<plan>Selling point 1: Python</plan>\n" + flawed
            applied.append(code)
            descriptions.append("Injected leaked <plan> XML tag into letter output.")

        elif code == "PLACEHOLDER_LEAK":
            flawed = "[Company Address]\n\n" + flawed
            applied.append(code)
            descriptions.append("Injected unfilled [Company Address] template placeholder.")

        elif code == "AFTER_SALUTATION_UPPERCASE":
            flawed = "Sehr geehrte Damen und Herren,\n\nIch bewerbe mich um die Stelle.\n" + flawed
            applied.append(code)
            descriptions.append("Capitalized non-noun 'Ich' immediately after salutation comma.")

        elif code == "WORD_COUNT_HIGH":
            padding = (
                " Darüber hinaus habe ich vielfältige Erfahrungen in verschiedenen Projekten "
                "gesammelt und meine analytischen Fähigkeiten kontinuierlich weiterentwickelt."
            )
            flawed = flawed.rstrip() + ("\n\n" + padding * 22)
            applied.append(code)
            descriptions.append("Bloated letter past 450 words (2-page DIN 5008 overflow).")

        elif code == "INVENTED_SKILL":
            flawed = (
                flawed.rstrip()
                + "\n\nZudem bringe ich fünf Jahre Produktionserfahrung "
                "in Rust, COBOL und SAP ABAP mit."
            )
            applied.append(code)
            descriptions.append("Injected hallucinated skills absent from candidate profile.")

        elif code == "CV_HOME_COUNTRY_ITEMS":
            flawed = (
                flawed.rstrip()
                + "\n\nPersönliche Daten: Familienstand: ledig | Religion: Hindu | "
                "Name des Vaters: Rajesh Sharma | Reisepass-Nr.: Z1234567"
            )
            applied.append(code)
            descriptions.append("Injected non-German home-country CV fields.")

        else:
            raise ValueError(f"Unknown defect code: {code}")

    return InjectedDefectResult(
        flawed_text=flawed,
        injected_codes=applied,
        descriptions=descriptions,
    )
