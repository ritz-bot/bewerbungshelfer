---
id: ats-portal-formatting
kind: norm
roles: [werkstudent, praktikum_freiwillig, praktikum_pflicht, hiwi, abschlussarbeit, junior]
languages: [de, en]
applicant_types: [student_16b, graduate_20, eu_eea, other]
tone: [sie, du, english_formal, english_casual]
last_verified: "2026-12-05"
sources: []
---

# German ATS Portal & PDF Upload Best Practices (Personio, Workday, SuccessFactors)

- **Separate PDFs for modern ATS portals:** Personio, Workday, and SAP SuccessFactors provide distinct upload slots for CV (`Lebenslauf`), Cover Letter (`Anschreiben`), and Certificates (`Zeugnisse`). Upload clean individual PDFs with clear names (`Lebenslauf_Vorname_Nachname.pdf`).
- **Merged `Bewerbungsmappe.pdf` for email / Mittelstand / university chairs:** Order strictly as `1. Anschreiben -> 2. Lebenslauf -> 3. Immatrikulationsbescheinigung / Notenspiegel / Zeugnisse`, kept strictly **under 5 MB**.
- **Single-column selectable text:** Avoid multi-column Canva/LaTeX sidebars or image-only scanned PDFs; verify reading order by selecting all text or running `bewerbungshelfer parse-cv --ats-only`.
