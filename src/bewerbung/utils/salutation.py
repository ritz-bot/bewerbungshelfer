"""Deterministic Duden / DIN 5008 salutation, address-block, and closing builders.

Key Duden / DIN 5008 rules enforced in code (never left to an LLM):
1. Address block abbreviates titles: 'Frau Prof. Dr. Anna Schmidt' / 'Herrn Dr. Max Müller'.
2. Briefanrede (salutation): 'Prof.' subsumes 'Dr.' and is written out in full:
   - Prof. (with/without Dr.) -> 'Sehr geehrte Frau Professorin Schmidt,'
   - Dr. only                 -> 'Sehr geehrte Frau Dr. Schmidt,'
3. Gender is NEVER inferred from a first name. If `stated_salutation` is unknown/neutral,
   fall back to 'Guten Tag <Full Name>,' or 'Sehr geehrte Damen und Herren,'.
4. German closings ('Mit freundlichen Grüßen', 'Viele Grüße') have NO trailing comma.
"""

from __future__ import annotations

from bewerbung.parsing.schemas import ContactPerson, ToneRegister


def _has_prof(titles: list[str]) -> bool:
    return any("prof" in t.lower() for t in titles)


def _has_dr(titles: list[str]) -> bool:
    return any("dr" in t.lower() or "doktor" in t.lower() for t in titles)


def _abbreviated_title_prefix(titles: list[str]) -> str:
    parts: list[str] = []
    if _has_prof(titles):
        parts.append("Prof.")
    if _has_dr(titles):
        parts.append("Dr.")
    return " ".join(parts)


def format_address_recipient(
    company: str,
    contact: ContactPerson | None = None,
    *,
    street: str | None = None,
    city_line: str | None = None,
    language: str = "de",
) -> list[str]:
    """Build DIN 5008 recipient address block lines."""
    lines: list[str] = [company.strip()]
    if contact and (contact.full_name or contact.last_name):
        name = (contact.full_name or contact.last_name or "").strip()
        title_str = _abbreviated_title_prefix(contact.titles)
        prefix_parts: list[str] = []
        if contact.stated_salutation == "Herr":
            prefix_parts.append("Herrn")
        elif contact.stated_salutation == "Frau":
            prefix_parts.append("Frau")
        if title_str:
            prefix_parts.append(title_str)
        prefix_parts.append(name)
        lines.append(" ".join(prefix_parts))
    else:
        lines.append("Human Resources" if language == "en" else "Personalabteilung")

    if street:
        lines.append(street.strip())
    if city_line:
        lines.append(city_line.strip())
    return lines


def build_salutation(
    contact: ContactPerson | None = None,
    *,
    language: str = "de",
    tone: ToneRegister = "sie",
) -> str:
    """Build a grammatically and culturally exact salutation without ever guessing gender."""
    if language == "en" or tone in {"english_formal", "english_casual"}:
        if contact and contact.last_name:
            if _has_prof(contact.titles):
                return f"Dear Prof. {contact.last_name.strip()},"
            if _has_dr(contact.titles):
                return f"Dear Dr. {contact.last_name.strip()},"
        if contact and contact.full_name:
            return f"Dear {contact.full_name.strip()},"
        return "Dear Hiring Team,"

    if tone == "du":
        if contact and contact.full_name:
            first_name = contact.full_name.strip().split()[0]
            return f"Hallo {first_name},"
        return "Hallo liebes Recruiting-Team,"

    # German formal 'Sie'
    if contact and contact.last_name and contact.stated_salutation in {"Herr", "Frau"}:
        last = contact.last_name.strip()
        is_frau = contact.stated_salutation == "Frau"
        if _has_prof(contact.titles):
            return (
                f"Sehr geehrte Frau Professorin {last},"
                if is_frau
                else f"Sehr geehrter Herr Professor {last},"
            )
        if _has_dr(contact.titles):
            return (
                f"Sehr geehrte Frau Dr. {last},"
                if is_frau
                else f"Sehr geehrter Herr Dr. {last},"
            )
        return f"Sehr geehrte Frau {last}," if is_frau else f"Sehr geehrter Herr {last},"

    # Gender unstated or neutral: never guess from first name!
    if contact and contact.full_name:
        title_str = _abbreviated_title_prefix(contact.titles)
        full = contact.full_name.strip()
        label = f"{title_str} {full}".strip() if title_str else full
        return f"Guten Tag {label},"

    return "Sehr geehrte Damen und Herren,"


def build_closing(*, language: str = "de", tone: ToneRegister = "sie") -> str:
    """Return exact closing phrase (German closings NEVER take a trailing comma)."""
    if language == "en" or tone in {"english_formal", "english_casual"}:
        return "Best regards," if tone == "english_casual" else "Kind regards,"
    if tone == "du":
        return "Viele Grüße"
    return "Mit freundlichen Grüßen"
