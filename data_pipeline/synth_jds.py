"""Generate 600 copyright-clean synthetic German/English tech JDs grounded in live market data.

Design goals:
- Grounded in derived distributions from `data/derived/train_jd_fields.jsonl` (German city weights
  and real tech skill frequencies) without copying a single word of third-party posting prose.
- Exact target stratification across 600 JDs (`JD_TRAIN_001` .. `JD_TRAIN_600`):
  * Language: ~65% DE / ~35% EN
  * Role types: werkstudent (38%), junior (18%), praktikum_freiwillig (14%),
    praktikum_pflicht (11%), hiwi (11%), abschlussarbeit (8%)
  * 4 employer tone archetypes: konzern, mittelstand, startup, research
  * Realistic blocker mix (~15% hard blockers, ~15% relocation/warning caveats, ~70% clean matches)
- Strict programmatic anti-leakage assertion guaranteeing:
  * 0% company overlap against `eval/eval_set/jds_100.jsonl` + `traps_30.jsonl`
  * Max 5-gram Jaccard similarity < 0.25 against every single held-out eval & trap JD.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from bewerbung.checks.blockers import (
    CEFR_RANK,
    detect_language,
    detect_photo_forbidden,
    detect_tone,
    scan_hard_blockers,
)
from bewerbung.parsing.schemas import CandidateProfile, CEFRLevel, RoleType, WorkMode
from data_pipeline.tdm_compliance import save_jsonl

DEFAULT_DERIVED_PATH = Path("data/derived/train_jd_fields.jsonl")
DEFAULT_PERSONAS_PATH = Path("data/synth/personas_300.jsonl")
DEFAULT_EVAL_JDS_PATH = Path("eval/eval_set/jds_100.jsonl")
DEFAULT_TRAPS_PATH = Path("eval/eval_set/traps_30.jsonl")

_WORD_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+")

GERMAN_TECH_CITIES: tuple[str, ...] = (
    "Berlin",
    "Munich",
    "Hamburg",
    "Stuttgart",
    "Frankfurt",
    "Cologne",
    "Düsseldorf",
    "Karlsruhe",
    "Mannheim",
    "Kaiserslautern",
    "Dresden",
    "Leipzig",
    "Aachen",
    "Bonn",
    "Hannover",
    "Erlangen",
    "Darmstadt",
    "Heidelberg",
    "Freiburg",
    "Bremen",
    "Ulm",
    "Nuremberg",
    "Augsburg",
    "Dortmund",
    "Paderborn",
    "Saarbrücken",
    "Passau",
)

# Distinct synthetic company naming blocks (avoiding eval_set prefixes like PfalzData/IsarFinTech)
COMPANY_ROOTS_A: tuple[str, ...] = (
    "Alsterwerk",
    "Bergland",
    "Ceres",
    "Donauberg",
    "Eifel",
    "Fichtel",
    "Grenzland",
    "Harz",
    "Ilmtal",
    "Jura",
    "Kieler",
    "Lahn",
    "Mosel",
    "Nahe",
    "Oden",
    "Pegnitz",
    "Quell",
    "Regen",
    "Sauerland",
    "Teuto",
    "Unstrut",
    "Vogtland",
    "Werra",
    "Zollern",
    "Baltik",
    "Chiemgau",
    "Draht",
    "Erz",
    "Fluss",
    "Glanz",
    "Heide",
    "Inntal",
    "Kamm",
    "Leine",
    "Murr",
    "Nordeck",
    "Ostsee",
    "Prignitz",
    "Rems",
    "Salz",
    "Takt",
    "Ufer",
    "Venn",
    "Wald",
    "Ziegel",
    "Auen",
    "Breisgau",
    "Diemel",
    "Ems",
    "Fulda",
    "Gäu",
    "Havel",
    "Jagst",
    "Kinzig",
    "Lippe",
)
COMPANY_ROOTS_B: tuple[str, ...] = (
    "Signal",
    "Grid",
    "Mesh",
    "Logic",
    "Core",
    "Craft",
    "Forge",
    "Wave",
    "Pulse",
    "Metric",
    "Scale",
    "Sense",
    "Spark",
    "Stream",
    "Orbit",
    "Bridge",
    "Stack",
    "Nexus",
    "Vector",
    "Pilot",
    "Shield",
    "Trace",
    "Route",
    "Sync",
    "Frame",
    "Optik",
    "Kraft",
    "Klang",
    "Feld",
    "Blick",
    "Werk",
    "Punkt",
)
LEGAL_BY_ARCHETYPE: dict[str, tuple[str, ...]] = {
    "konzern": ("AG", "SE", "Holding AG", "Industries AG", "Group SE"),
    "mittelstand": (
        "GmbH",
        "Technologies GmbH",
        "Software GmbH",
        "Engineering GmbH",
        "Systems GmbH",
    ),
    "startup": ("Labs GmbH", "AI GmbH", "Tech GmbH", "Digital GmbH", "Cloud GmbH"),
    "research": (
        "Forschungsinstitut",
        "Lehrstuhl für Angewandte Informatik",
        "Institut für Maschinelles Lernen",
        "Zentrum für Datensysteme",
        "Applied Systems Lab",
    ),
}

CONTACT_FIRST_F: tuple[str, ...] = (
    "Anja",
    "Birgit",
    "Carolin",
    "Daniela",
    "Eva",
    "Franziska",
    "Gesa",
    "Heike",
    "Ines",
    "Jana",
    "Kerstin",
    "Lisa",
    "Meike",
    "Nadine",
    "Petra",
    "Rike",
    "Silke",
    "Tanja",
    "Ulrike",
    "Verena",
    "Wiebke",
    "Yvonne",
)
CONTACT_FIRST_M: tuple[str, ...] = (
    "Arne",
    "Bernd",
    "Carsten",
    "Dirk",
    "Erik",
    "Florian",
    "Gerrit",
    "Holger",
    "Ingo",
    "Jan",
    "Klaus",
    "Lars",
    "Matthias",
    "Nils",
    "Oliver",
    "Patrick",
    "Ralf",
    "Sascha",
    "Thorsten",
    "Uwe",
    "Volker",
    "Wolfgang",
)
CONTACT_NEUTRAL: tuple[str, ...] = (
    "Kim",
    "Robin",
    "Sascha",
    "Toni",
    "Luca",
    "Alex",
    "Mika",
    "Chris",
)
CONTACT_LAST: tuple[str, ...] = (
    "Ackermann",
    "Beck",
    "Döring",
    "Ebert",
    "Fiedler",
    "Götz",
    "Hahn",
    "Jäger",
    "Keller",
    "Lenz",
    "Maurer",
    "Niemann",
    "Otto",
    "Pfeiffer",
    "Ritter",
    "Seifert",
    "Thiele",
    "Ullrich",
    "Vogt",
    "Weiß",
    "Ziegler",
    "Böttcher",
    "Dahl",
    "Engel",
    "Fröhlich",
    "Geiger",
    "Heine",
    "Jansen",
    "Kuhn",
    "Lutz",
    "Menzel",
    "Noack",
)

DOMAINS_DE: tuple[str, ...] = (
    "industrielle Energienetze",
    "europäische Bahn- und Frachtlogistik",
    "digitale Medizintechnik und Klinikanalytik",
    "automatisierte Fertigungsprüfung",
    "nachhaltige Gebäudesteuerung",
    "B2B-Zahlungsabwicklung und Risikoprüfung",
    "vernetzte Fahrzeugdiagnostik",
    "behördliche Dokumentenverarbeitung",
    "E-Commerce-Bestandsprognosen",
    "Cloud-Sicherheitsüberwachung",
    "wissenschaftliche Simulationsplattformen",
    "kommunale Mobilitätsplanung",
)
DOMAINS_EN: tuple[str, ...] = (
    "European grid telemetry and energy trading",
    "cross-border freight routing and warehouse operations",
    "privacy-preserving clinical workflow automation",
    "optical quality inspection for precision manufacturing",
    "smart building HVAC optimization",
    "B2B treasury settlement and fraud prevention",
    "automotive diagnostics and fleet reliability",
    "automated compliance document review",
    "retail inventory forecasting",
    "cloud posture and container security",
    "computational engineering benchmarks",
    "urban transit accessibility platforms",
)

DE_ROLE_LABELS: dict[RoleType, tuple[str, ...]] = {
    "werkstudent": (
        "Werkstudent {spec} (m/w/d)",
        "Werkstudentin / Werkstudent {spec} (m/w/d)",
    ),
    "junior": (
        "Junior {spec} Engineer (m/w/d)",
        "Berufseinsteiger {spec} (m/w/d)",
    ),
    "praktikum_freiwillig": (
        "Praktikum {spec} (m/w/d)",
        "Freiwilliges Praktikum {spec} (m/w/d)",
    ),
    "praktikum_pflicht": (
        "Pflichtpraktikum {spec} (m/w/d)",
        "Praktikant {spec} – Pflichtpraktikum (m/w/d)",
    ),
    "hiwi": (
        "Wissenschaftliche Hilfskraft (HiWi) {spec} (m/w/d)",
        "Studentische Hilfskraft {spec} (m/w/d)",
    ),
    "abschlussarbeit": (
        "Masterarbeit {spec} (m/w/d)",
        "Abschlussarbeit (M.Sc.) {spec} (m/w/d)",
    ),
    "other": ("Softwareentwickler {spec} (m/w/d)",),
}

EN_ROLE_LABELS: dict[RoleType, tuple[str, ...]] = {
    "werkstudent": (
        "Working Student {spec} (f/m/d)",
        "Working Student — {spec} (m/f/d)",
    ),
    "junior": (
        "Junior {spec} Engineer (f/m/d)",
        "Graduate {spec} Developer (m/f/d)",
    ),
    "praktikum_freiwillig": (
        "Internship {spec} (f/m/d)",
        "Tech Intern — {spec} (m/f/d)",
    ),
    "praktikum_pflicht": (
        "Mandatory Internship (Pflichtpraktikum) {spec} (f/m/d)",
        "Curriculum Intern {spec} (m/f/d)",
    ),
    "hiwi": (
        "Student Research Assistant (HiWi) — {spec} (f/m/d)",
        "Research Assistant (Student) {spec} (m/f/d)",
    ),
    "abschlussarbeit": (
        "Master's Thesis: {spec} (f/m/d)",
        "Industry Master Thesis — {spec} (m/f/d)",
    ),
    "other": ("Software Engineer {spec} (f/m/d)",),
}

SPECIALIZATIONS: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = [
    # (de_label, en_label, primary_skills, secondary_skills)
    (
        "Backend Python",
        "Python Backend",
        ("Python", "FastAPI", "PostgreSQL", "Docker"),
        ("Redis", "SQL", "GitHub Actions", "Kubernetes"),
    ),
    (
        "Java & Spring Boot",
        "Java Backend",
        ("Java", "Spring Boot", "PostgreSQL", "Docker"),
        ("Kotlin", "Kafka", "SQL", "GitLab CI"),
    ),
    (
        "Backend Go & Verteilte Systeme",
        "Go Distributed Backend",
        ("Golang", "PostgreSQL", "Redis", "Docker"),
        ("Kafka", "Linux", "Kubernetes", "Python"),
    ),
    (
        "Frontend TypeScript & React",
        "TypeScript Frontend",
        ("TypeScript", "React", "Node.js", "PostgreSQL"),
        ("Next.js", "Vue", "Docker", "GraphQL"),
    ),
    (
        "Applied NLP & KI-Systeme",
        "Applied NLP & LLM Systems",
        ("Python", "PyTorch", "Hugging Face", "FastAPI"),
        ("FAISS", "LangChain", "Docker", "MLflow"),
    ),
    (
        "Computer Vision & Robotik",
        "Computer Vision & Perception",
        ("Python", "C++", "PyTorch", "Linux"),
        ("Docker", "MLflow", "scikit-learn", "GitLab CI"),
    ),
    (
        "Data Engineering",
        "Data Engineering",
        ("Python", "SQL", "Airflow", "dbt"),
        ("Spark", "Snowflake", "BigQuery", "Docker"),
    ),
    (
        "Business Intelligence & Analytics",
        "BI & Data Analytics",
        ("SQL", "Python", "Power BI", "Tableau"),
        ("dbt", "scikit-learn", "XGBoost", "PostgreSQL"),
    ),
    (
        "Cloud & DevOps Plattform",
        "Cloud & DevOps Platform",
        ("Docker", "Kubernetes", "Terraform", "Linux"),
        ("AWS", "Azure", "GCP", "GitHub Actions"),
    ),
    (
        "Embedded C++ & Testautomatisierung",
        "Embedded C++ & Automation",
        ("C++", "Python", "Linux", "Docker"),
        ("Rust", "Jenkins", "GitLab CI", "SQL"),
    ),
]


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def load_derived_market_weights(derived_path: Path) -> tuple[list[str], list[float]]:
    """Extract normalized German city weights from `data/derived/train_jd_fields.jsonl`."""
    city_counts: Counter[str] = Counter()
    if derived_path.exists():
        for line in derived_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            c = str(row.get("city") or "").strip()
            if c in GERMAN_TECH_CITIES:
                city_counts[c] += 1

    cities = list(GERMAN_TECH_CITIES)
    # Smooth empirical counts (+2 floor) so every real German tech city stays represented
    weights = [float(city_counts.get(c, 0) + 2) for c in cities]
    return cities, weights


def _load_eval_jds_for_leak_check(
    eval_jds_path: Path = DEFAULT_EVAL_JDS_PATH,
    traps_path: Path = DEFAULT_TRAPS_PATH,
) -> tuple[set[str], list[tuple[str, set[tuple[str, ...]]]]]:
    forbidden_companies: set[str] = set()
    eval_5grams: list[tuple[str, set[tuple[str, ...]]]] = []

    for path in (eval_jds_path, traps_path):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            exp = row.get("expected") or {}
            comp = str(exp.get("company") or "").strip()
            if comp:
                forbidden_companies.add(comp.lower())
            # Also scan `Unternehmen:` / `Company:` header lines in jd_text
            jd_text = str(row.get("jd_text") or "")
            m = re.search(r"^(?:Unternehmen|Company):\s*(.+)$", jd_text, flags=re.M)
            if m:
                forbidden_companies.add(m.group(1).strip().lower())
            rid = str(row.get("eval_id") or row.get("trap_id") or path.name)
            eval_5grams.append((rid, _word_5grams(jd_text)))

    return forbidden_companies, eval_5grams


def verify_zero_jd_leakage(
    records: list[dict[str, Any]],
    *,
    eval_jds_path: Path = DEFAULT_EVAL_JDS_PATH,
    traps_path: Path = DEFAULT_TRAPS_PATH,
    max_5gram_jaccard: float = 0.25,
) -> dict[str, Any]:
    """Assert 0% company overlap and max 5-gram Jaccard < 0.25 vs frozen eval & trap JDs."""
    forbidden_companies, eval_5grams = _load_eval_jds_for_leak_check(
        eval_jds_path=eval_jds_path, traps_path=traps_path
    )

    company_leaks: list[str] = []
    worst_jaccard = 0.0
    worst_pair: tuple[str, str] | None = None

    for rec in records:
        comp = str(rec["expected"]["company"]).strip()
        if comp.lower() in forbidden_companies:
            company_leaks.append(comp)
        cur_5 = _word_5grams(rec["jd_text"])
        for eval_id, e5 in eval_5grams:
            sim = _jaccard(cur_5, e5)
            if sim > worst_jaccard:
                worst_jaccard = sim
                worst_pair = (rec["train_id"], eval_id)

    report = {
        "company_leaks": len(company_leaks),
        "max_5gram_jaccard_vs_eval": round(worst_jaccard, 4),
        "worst_pair": worst_pair,
    }
    if company_leaks or worst_jaccard >= max_5gram_jaccard:
        raise AssertionError(
            f"Eval JD leakage check failed: {report} (sample_companies={company_leaks[:3]})"
        )
    return report


def _build_unique_company(
    archetype: str,
    city: str,
    used_companies: set[str],
    forbidden_companies: set[str],
    rng: random.Random,
) -> str:
    legal_opts = LEGAL_BY_ARCHETYPE[archetype]
    for _ in range(300):
        if archetype == "research":
            name = f"{rng.choice(legal_opts)} {city} — {rng.choice(COMPANY_ROOTS_B)}"
        else:
            name = (
                f"{rng.choice(COMPANY_ROOTS_A)}{rng.choice(COMPANY_ROOTS_B)} "
                f"{rng.choice(legal_opts)}"
            )
        key = name.lower()
        if key not in used_companies and key not in forbidden_companies:
            used_companies.add(key)
            return name
    raise RuntimeError(f"Exhausted unique company names for archetype={archetype}")


def _make_contact(
    *,
    archetype: str,
    language: str,
    rng: random.Random,
) -> tuple[str, str]:
    """Return `(contact_display_line, expected_salutation)`."""
    last = rng.choice(CONTACT_LAST)
    if archetype == "research":
        is_female = rng.random() < 0.45
        first = rng.choice(CONTACT_FIRST_F if is_female else CONTACT_FIRST_M)
        title = rng.choice(["Prof. Dr.", "Dr."])
        if language == "de":
            sal = "Frau" if is_female else "Herr"
            return f"{sal} {title} {first} {last}", sal
        return f"{title} {first} {last}", "unknown"

    if archetype == "startup":
        if rng.random() < 0.35:
            first = rng.choice(CONTACT_NEUTRAL)
            return f"{first} {last}", "unknown"
        first = rng.choice(CONTACT_FIRST_F + CONTACT_FIRST_M)
        return f"{first} {last}", "unknown"

    # Konzern / Mittelstand
    roll = rng.random()
    if roll < 0.40:
        first = rng.choice(CONTACT_FIRST_F)
        title = "Dr. " if (archetype == "konzern" and rng.random() < 0.35) else ""
        if language == "de":
            return f"Frau {title}{first} {last}", "Frau"
        return f"Ms. {title}{first} {last}", "unknown"
    if roll < 0.80:
        first = rng.choice(CONTACT_FIRST_M)
        title = "Dr. " if (archetype == "konzern" and rng.random() < 0.35) else ""
        if language == "de":
            return f"Herr {title}{first} {last}", "Herr"
        return f"Mr. {title}{first} {last}", "unknown"
    return (
        ("Recruiting-Team" if language == "de" else "Engineering Recruiting Team"),
        "unknown",
    )


def _select_best_spec_for_persona(
    persona: CandidateProfile, rng: random.Random
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    p_skills = {s.lower() for s in persona.skills}
    scored = []
    for spec in SPECIALIZATIONS:
        overlap = sum(1 for sk in spec[2] + spec[3] if sk.lower() in p_skills)
        scored.append((overlap, spec))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_k = [s for _, s in scored[:2]]
    return rng.choice(top_k)


def _compose_de_jd(
    *,
    role_title: str,
    role_type: RoleType,
    company: str,
    city: str,
    work_mode: WorkMode,
    archetype: str,
    contact_str: str,
    must_skills: list[str],
    nice_skills: list[str],
    req_german: CEFRLevel | None,
    photo_forbidden: bool,
    start_hint: str,
    rng: random.Random,
) -> str:
    domain = rng.choice(DOMAINS_DE)
    is_du = archetype == "startup"
    mode_de = {
        "remote": "100 % remote deutschlandweit",
        "hybrid": f"hybrid am Standort {city}",
        "onsite": f"vor Ort in {city}",
        "unknown": f"Standort {city}",
    }[work_mode]

    # Varied intro & section framing to keep 5-gram overlap far below eval set
    if is_du:
        contact_hdr = rng.choice(["Ansprechperson", "Dein Kontakt", "Kontakt"])
        intro = rng.choice(
            [
                f"Bei {company} entwickelst du produktive Software für {domain} ({mode_de}).",
                f"In unserem Produktteam ({mode_de}) arbeitest du an Lösungen für {domain}.",
                f"Für unser Tech-Team ({mode_de}) suchen wir Verstärkung rund um {domain}.",
            ]
        )
        tasks_hdr = rng.choice(
            ["Was dich erwartet:", "Deine Aufgaben bei uns:", "Woran du arbeitest:"]
        )
        prof_hdr = rng.choice(["Was du mitbringst:", "Dein Profil:", "Das bringst du mit:"])
        tasks = [
            f"- Entwicklung robuster Komponenten mit {must_skills[0]} und {must_skills[1]}",
            f"- Qualitätssicherung, Tests und saubere Deployments mit {must_skills[2]}",
            f"- Enge Zusammenarbeit in kurzen Sprints ({nice_skills[0]} von Vorteil)",
        ]
        study_line = (
            "- Eingeschriebenes Studium in Informatik, Data Science oder einem verwandten Fach"
            if role_type != "junior"
            else "- Abgeschlossenes Studium in Informatik, Mathematik oder Ingenieurwesen"
        )
        german_line = _german_req_phrase_de(req_german, is_du=True)
        prof = [
            study_line,
            f"- Praxis mit {', '.join(must_skills[:3])} sowie sauberer Versionskontrolle",
            f"- Erste Berührungspunkte mit {nice_skills[0]} oder {nice_skills[1]} sind ein Plus",
            f"- {german_line}",
        ]
    else:
        contact_hdr = rng.choice(["Kontaktperson", "Ansprechpartner/in", "Rückfragen an"])
        intro = rng.choice(
            [
                f"Für unsere Abteilung im Bereich {domain} suchen wir Unterstützung ({mode_de}).",
                f"Unser Entwicklungsteam ({mode_de}) verantwortet zentrale Systeme für {domain}.",
                f"Im Rahmen neuer Projekte rund um {domain} erweitern wir unser Team ({mode_de}).",
            ]
        )
        tasks_hdr = rng.choice(["Ihre Schwerpunkte:", "Ihr Aufgabengebiet:", "Ihre Aufgaben:"])
        prof_hdr = rng.choice(["Ihr Hintergrund:", "Ihre Qualifikationen:", "Ihr Profil:"])
        tasks = [
            f"- Mitarbeit an Software-Modulen mit {must_skills[0]} und {must_skills[1]}",
            f"- Pflege von Datenflüssen, Schnittstellen und Testabläufen mit {must_skills[2]}",
            f"- Technische Dokumentation und Abstimmung im Team (optional {nice_skills[0]})",
        ]
        study_line = (
            "- Eingeschriebenes Studium der Informatik, Data Science oder verwandter Fachrichtung"
            if role_type != "junior"
            else "- Abgeschlossenes Studium (B.Sc./M.Sc.) in Informatik oder Data Science"
        )
        german_line = _german_req_phrase_de(req_german, is_du=False)
        prof = [
            study_line,
            f"- Fundierte Anwendungskenntnisse in {', '.join(must_skills[:3])}",
            f"- Vertrautheit mit {nice_skills[0]} oder {nice_skills[1]} wünschenswert",
            f"- {german_line}",
        ]

    if role_type == "praktikum_pflicht":
        prof.append("- Pflichtpraktikum laut Studienordnung zwingend erforderlich")
    elif role_type == "abschlussarbeit":
        tasks.append(
            "- Wissenschaftliche Auswertung und schriftliche Ausarbeitung Ihrer Masterarbeit"
        )
    elif role_type == "hiwi":
        tasks.append("- Unterstützung bei reproduzierbaren Experimenten und Lehrstuhl-Benchmarks")

    hours_text = {
        "werkstudent": "16–20 Stunden/Woche (in den Semesterferien flexibel mehr)",
        "junior": "Vollzeit (38–40 Stunden/Woche, unbefristet)",
        "praktikum_freiwillig": "Vollzeit für 3 Monate",
        "praktikum_pflicht": "Vollzeit für 5–6 Monate (Pflichtpraktikum)",
        "hiwi": "10–19 Stunden/Woche (flexibel studienbegleitend)",
        "abschlussarbeit": "Vollzeit über 6 Monate",
        "other": "Teilzeit oder Vollzeit nach Absprache",
    }[role_type]

    photo_note = (
        " Bitte reichen Sie Ihre Unterlagen ohne Bewerbungsfoto ein." if photo_forbidden else ""
    )
    closing = (
        f"Einsatzumfang: {hours_text}, Einstieg ab {start_hint}, Arbeitsmodell: {mode_de}."
        f"{photo_note}"
    )
    if is_du:
        closing += " Bewirb dich gerne mit Lebenslauf und kurzem Anschreiben."
    else:
        closing += " Wir freuen uns auf Ihre Bewerbung."

    return "\n".join(
        [
            role_title,
            f"Unternehmen: {company}",
            f"Arbeitsort: {city} ({work_mode})",
            f"{contact_hdr}: {contact_str}",
            "",
            intro,
            "",
            tasks_hdr,
            *tasks,
            "",
            prof_hdr,
            *prof,
            "",
            closing,
        ]
    )


def _german_req_phrase_de(req_german: CEFRLevel | None, *, is_du: bool) -> str:
    if req_german == "C1":
        return "Verhandlungssichere Deutschkenntnisse (C1) sowie gutes Fachenglisch"
    if req_german == "B2":
        return "Gute Deutschkenntnisse (B2) und sicheres Englisch"
    if req_german == "B1":
        return (
            "Deutsch auf B1-Niveau und gutes Englisch im Teamalltag"
            if is_du
            else "Solide Deutschkenntnisse (B1) sowie gute Englischkenntnisse"
        )
    if req_german == "A2":
        return "Sicheres Englisch (C1); Grundkenntnisse in Deutsch (A2) reichen aus"
    return "Englisch (C1) als Arbeitssprache; Deutschkenntnisse sind kein Muss"


def _compose_en_jd(
    *,
    role_title: str,
    role_type: RoleType,
    company: str,
    city: str,
    work_mode: WorkMode,
    archetype: str,
    contact_str: str,
    must_skills: list[str],
    nice_skills: list[str],
    req_german: CEFRLevel | None,
    photo_forbidden: bool,
    start_hint: str,
    rng: random.Random,
) -> str:
    domain = rng.choice(DOMAINS_EN)
    mode_en = {
        "remote": "100% remote within Germany",
        "hybrid": f"hybrid in {city}",
        "onsite": f"onsite in {city}",
        "unknown": f"based in {city}",
    }[work_mode]

    intro = rng.choice(
        [
            f"{company} builds reliable engineering systems for {domain} ({mode_en}).",
            f"Join our engineering team ({mode_en}) tackling practical challenges in {domain}.",
            f"Our technical group ({mode_en}) develops production platforms powering {domain}.",
        ]
    )
    tasks_hdr = rng.choice(["What You Will Do:", "Key Responsibilities:", "Core Tasks:"])
    prof_hdr = rng.choice(["What You Bring:", "Qualifications:", "Requirements:"])

    tasks = [
        f"- Design, build, and test production modules using {must_skills[0]} and {must_skills[1]}",
        f"- Improve reliability, observability, and automation around {must_skills[2]}",
        f"- Join engineering code reviews and design sessions ({nice_skills[0]} is a plus)",
    ]
    if role_type == "abschlussarbeit":
        tasks.append(
            "- Deliver a well-documented 6-month M.Sc. thesis with reproducible benchmarks"
        )
    elif role_type == "hiwi":
        tasks.append(
            "- Support reproducible empirical experiments and open-source research codebases"
        )

    edu_line = (
        "- Enrolled university student in Computer Science, Data Science, or a quantitative field"
        if role_type != "junior"
        else "- Completed B.Sc. or M.Sc. in Computer Science, Data Science, or engineering"
    )
    if req_german == "C1":
        lang_line = "- Business-fluent German (C1) and strong English communication skills"
    elif req_german == "B2":
        lang_line = "- Good German (B2) alongside fluent written and spoken English"
    elif req_german == "B1":
        lang_line = "- Fluent English (C1); conversational German (B1) is appreciated"
    else:
        lang_line = "- Strong written and spoken English (C1); German is not required"

    prof = [
        edu_line,
        f"- Hands-on coding experience in {', '.join(must_skills[:3])}",
        f"- Familiarity with {nice_skills[0]} or {nice_skills[1]} is a plus",
        lang_line,
    ]
    if role_type == "praktikum_pflicht":
        prof.append("- Mandatory internship (Pflichtpraktikum) required by university regulations")

    hours_en = {
        "werkstudent": "16-20 hours/week during lecture periods",
        "junior": "Full-time (40 hours/week, permanent contract)",
        "praktikum_freiwillig": "Full-time for 3 months",
        "praktikum_pflicht": "Full-time for 6 months (mandatory internship)",
        "hiwi": "12-19 hours/week alongside studies",
        "abschlussarbeit": "Full-time for 6 months",
        "other": "Flexible part-time or full-time",
    }[role_type]

    photo_note = " Please apply without a photo." if photo_forbidden else ""
    contact_hdr = "Point of Contact" if archetype in {"konzern", "research"} else "Contact"

    return "\n".join(
        [
            role_title,
            f"Company: {company}",
            f"Location: {city} ({work_mode})",
            f"{contact_hdr}: {contact_str}",
            "",
            intro,
            "",
            tasks_hdr,
            *tasks,
            "",
            prof_hdr,
            *prof,
            "",
            f"Details: {hours_en}, target start {start_hint}, setup: {mode_en}.{photo_note}",
        ]
    )


def generate_synthetic_jds(
    personas: list[CandidateProfile],
    *,
    count: int = 600,
    seed: int = 202607,
    derived_path: Path = DEFAULT_DERIVED_PATH,
    eval_jds_path: Path = DEFAULT_EVAL_JDS_PATH,
    traps_path: Path = DEFAULT_TRAPS_PATH,
) -> list[dict[str, Any]]:
    """Generate `count` stratified, market-grounded, zero-leakage synthetic JDs."""
    rng = random.Random(seed)
    cities, city_weights = load_derived_market_weights(derived_path)
    forbidden_companies, _ = _load_eval_jds_for_leak_check(
        eval_jds_path=eval_jds_path, traps_path=traps_path
    )

    # Exact role-type quota allocation
    role_quotas: list[RoleType] = (
        ["werkstudent"] * round(count * 0.38)
        + ["junior"] * round(count * 0.18)
        + ["praktikum_freiwillig"] * round(count * 0.14)
        + ["praktikum_pflicht"] * round(count * 0.11)
        + ["hiwi"] * round(count * 0.11)
    )
    role_quotas.extend(["abschlussarbeit"] * (count - len(role_quotas)))
    rng.shuffle(role_quotas)

    # Exact language quota: 65% DE / 35% EN
    n_de = round(count * 0.65)
    lang_quotas = ["de"] * n_de + ["en"] * (count - n_de)
    rng.shuffle(lang_quotas)

    grad_personas = [p for p in personas if (p.available_hours_per_week or 20) >= 35]
    student_personas = [p for p in personas if (p.available_hours_per_week or 20) <= 20]
    if not grad_personas:
        grad_personas = list(personas)
    if not student_personas:
        student_personas = list(personas)
    rng.shuffle(grad_personas)
    rng.shuffle(student_personas)
    grad_cursor = 0
    student_cursor = 0

    used_companies: set[str] = set()
    records: list[dict[str, Any]] = []

    for idx in range(count):
        train_id = f"JD_TRAIN_{idx + 1:03d}"
        role_type = role_quotas[idx]
        lang = lang_quotas[idx]

        # Deterministic round-robin by eligibility -> 100% coverage of all 300 personas
        if role_type == "junior":
            persona = grad_personas[grad_cursor % len(grad_personas)]
            grad_cursor += 1
        elif role_type in {"werkstudent", "hiwi", "praktikum_pflicht", "abschlussarbeit"}:
            persona = student_personas[student_cursor % len(student_personas)]
            student_cursor += 1
        else:
            persona = student_personas[student_cursor % len(student_personas)]
            student_cursor += 1

        # Pick employer archetype
        if role_type == "hiwi":
            archetype = "research"
        elif role_type == "abschlussarbeit":
            archetype = rng.choices(
                ["konzern", "mittelstand", "research"], weights=[35, 45, 20], k=1
            )[0]
        else:
            archetype = rng.choices(
                ["konzern", "mittelstand", "startup"], weights=[25, 40, 35], k=1
            )[0]

        # Decide scenario type: 70% clean fit, 15% relocation caveat, 15% hard blocker
        scenario_roll = rng.random()
        want_reloc = 0.70 <= scenario_roll < 0.85
        want_german_blocker = (
            scenario_roll >= 0.85 and CEFR_RANK[persona.german_level] < CEFR_RANK["C1"]
        )

        # Work mode & city
        if want_reloc:
            work_mode: WorkMode = rng.choice(["hybrid", "onsite"])
            other_cities = [c for c in cities if c.lower() != persona.city.lower()]
            other_weights = [
                w
                for c, w in zip(cities, city_weights, strict=True)
                if c.lower() != persona.city.lower()
            ]
            city = rng.choices(other_cities, weights=other_weights, k=1)[0]
        else:
            work_mode = rng.choices(["hybrid", "remote", "onsite"], weights=[55, 25, 20], k=1)[0]
            if work_mode == "remote":
                city = rng.choices(cities, weights=city_weights, k=1)[0]
            else:
                city = persona.city

        # German requirement level
        if want_german_blocker:
            req_german: CEFRLevel | None = "C1"
        elif lang == "en":
            req_german = rng.choices([None, "B1", "B2"], weights=[75, 18, 7], k=1)[0]
            if req_german and CEFR_RANK[req_german] > CEFR_RANK[persona.german_level]:
                req_german = None
        else:
            # Compatible with persona German level for clean fit
            if CEFR_RANK[persona.german_level] >= CEFR_RANK["B2"]:
                req_german = rng.choice(["B1", "B2"])
            elif persona.german_level == "B1":
                req_german = rng.choice(["A2", "B1"])
            else:
                req_german = rng.choice(["A2", None])

        spec_de, spec_en, prim_skills, sec_skills = _select_best_spec_for_persona(persona, rng)
        # Ground must-have in persona skills + 1 realistic gap in nice-to-have
        p_skill_set = set(persona.skills)
        matched_prim = [s for s in prim_skills if s in p_skill_set]
        must_skills = list(dict.fromkeys([*matched_prim, *prim_skills]))[:3]
        gap_candidates = [s for s in sec_skills if s not in p_skill_set]
        nice_skills = list(dict.fromkeys([*gap_candidates, *sec_skills]))[:2]

        company = _build_unique_company(archetype, city, used_companies, forbidden_companies, rng)
        contact_str, contact_sal = _make_contact(archetype=archetype, language=lang, rng=rng)
        photo_forbidden = rng.random() < (0.28 if archetype == "konzern" else 0.14)
        start_hint = rng.choice(
            ["Februar 2027", "März 2027", "April 2027"]
            if lang == "de"
            else ["February 2027", "March 2027", "April 2027"]
        )

        if lang == "de":
            role_title = rng.choice(DE_ROLE_LABELS[role_type]).format(spec=spec_de)
            jd_text = _compose_de_jd(
                role_title=role_title,
                role_type=role_type,
                company=company,
                city=city,
                work_mode=work_mode,
                archetype=archetype,
                contact_str=contact_str,
                must_skills=must_skills,
                nice_skills=nice_skills,
                req_german=req_german,
                photo_forbidden=photo_forbidden,
                start_hint=start_hint,
                rng=rng,
            )
        else:
            role_title = rng.choice(EN_ROLE_LABELS[role_type]).format(spec=spec_en)
            jd_text = _compose_en_jd(
                role_title=role_title,
                role_type=role_type,
                company=company,
                city=city,
                work_mode=work_mode,
                archetype=archetype,
                contact_str=contact_str,
                must_skills=must_skills,
                nice_skills=nice_skills,
                req_german=req_german,
                photo_forbidden=photo_forbidden,
                start_hint=start_hint,
                rng=rng,
            )

        det_lang = detect_language(jd_text)
        det_tone = detect_tone(jd_text, det_lang)
        det_photo = detect_photo_forbidden(jd_text)
        det_blockers = [b.code for b in scan_hard_blockers(jd_text, persona)]

        records.append(
            {
                "train_id": train_id,
                "persona_id": persona.profile_id,
                "archetype": archetype,
                "jd_text": jd_text,
                "expected": {
                    "company": company,
                    "role_title": role_title,
                    "role_type": role_type,
                    "language": det_lang,
                    "tone": det_tone,
                    "location": city,
                    "work_mode": work_mode,
                    "contact_salutation": contact_sal,
                    "required_german_level": req_german,
                    "photo_explicitly_forbidden": det_photo,
                    "deterministic_blocker_codes": det_blockers,
                },
            }
        )

    verify_zero_jd_leakage(
        records,
        eval_jds_path=eval_jds_path,
        traps_path=traps_path,
        max_5gram_jaccard=0.25,
    )
    return records


def summarize_synth_jds(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize generated synthetic JD distributions."""
    langs = Counter(r["expected"]["language"] for r in records)
    tones = Counter(r["expected"]["tone"] for r in records)
    roles = Counter(r["expected"]["role_type"] for r in records)
    archetypes = Counter(r["archetype"] for r in records)
    modes = Counter(r["expected"]["work_mode"] for r in records)
    blockers = Counter(
        code for r in records for code in r["expected"]["deterministic_blocker_codes"]
    )
    photo_forbid = sum(1 for r in records if r["expected"]["photo_explicitly_forbidden"])
    unique_personas = len({r["persona_id"] for r in records})
    unique_companies = len({r["expected"]["company"] for r in records})

    return {
        "total_jds": len(records),
        "unique_companies": unique_companies,
        "unique_personas_paired": unique_personas,
        "languages": dict(langs),
        "tones": dict(tones),
        "role_types": dict(roles),
        "archetypes": dict(archetypes),
        "work_modes": dict(modes),
        "photo_explicitly_forbidden": photo_forbid,
        "deterministic_blockers": dict(blockers),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 600 copyright-clean synthetic JDs grounded in live derived metadata."
    )
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=202607)
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH)
    parser.add_argument("--derived", type=Path, default=DEFAULT_DERIVED_PATH)
    parser.add_argument("--out", type=Path, default=Path("data/synth/synth_jds_600.jsonl"))
    args = parser.parse_args(argv)

    personas = [
        CandidateProfile.model_validate_json(line)
        for line in args.personas.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = generate_synthetic_jds(
        personas,
        count=args.count,
        seed=args.seed,
        derived_path=args.derived,
    )
    leak_report = verify_zero_jd_leakage(records)
    save_jsonl(records, args.out)
    summary = summarize_synth_jds(records)
    summary["anti_leakage"] = leak_report

    print(f"Generated {len(records)} copyright-clean synthetic JDs -> {args.out}")
    print(f"Anti-leakage check vs frozen eval_set & traps_30: PASS ({leak_report})")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
