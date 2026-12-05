// Vendored offline single-column ATS-safe German/English Lebenslauf (CV) template.
// Uses bundled Inter OFL font and JSON sys_inputs to guarantee clean reading order & zero injection.

#let data = json(bytes(sys.inputs.at("data")))

#let accent = rgb("#1E3A5F")
#let ink = rgb("#0F172A")
#let muted = rgb("#475569")
#let rule_color = rgb("#CBD5E1")

#set document(
  title: data.doc_title,
  author: data.full_name,
)

#set page(
  paper: "a4",
  margin: (left: 18mm, right: 18mm, top: 16mm, bottom: 16mm),
)

#set text(
  font: ("Inter", "Liberation Sans", "DejaVu Sans"),
  size: 9.5pt,
  lang: data.language,
  fill: ink,
)

#set par(leading: 0.56em, spacing: 0.45em, justify: false)

#let section_heading(title) = {
  v(4mm)
  text(size: 10.5pt, weight: "bold", fill: accent)[#upper(title)]
  v(1.2mm)
  line(length: 100%, stroke: 0.7pt + rule_color)
  v(2mm)
}

// --- Clean Single-Column Header ---
#text(size: 17pt, weight: "bold", fill: accent)[#data.full_name]
#v(1.5mm)
#text(size: 8.8pt, fill: muted)[#data.contact_line]
#if data.headline != "" [
  #v(1.5mm)
  #text(size: 9.2pt, fill: ink)[#data.headline]
]
#v(2mm)
#line(length: 100%, stroke: 1pt + accent)

// --- Experience ---
#if data.experience.len() > 0 [
  #section_heading(data.headings.experience)
  #for item in data.experience [
    #grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      [#text(weight: "bold")[#item.role] #text(fill: muted)[ · #item.organization#if item.location != "" [, #item.location]]],
      [#text(size: 8.8pt, fill: muted)[#item.dates]],
    )
    #v(1mm)
    #for bullet in item.bullets [
      #pad(left: 3.5mm)[• #bullet]
    ]
    #v(2.2mm)
  ]
]

// --- Education ---
#if data.education.len() > 0 [
  #section_heading(data.headings.education)
  #for item in data.education [
    #grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      [#text(weight: "bold")[#item.degree #item.field] #text(fill: muted)[ · #item.institution]],
      [#text(size: 8.8pt, fill: muted)[#item.dates]],
    )
    #if item.grade_line != "" [
      #v(0.6mm)
      #text(size: 8.8pt, fill: muted)[#item.grade_line]
    ]
    #v(2mm)
  ]
]

// --- Technical Projects ---
#if data.projects.len() > 0 [
  #section_heading(data.headings.projects)
  #for item in data.projects [
    #grid(
      columns: (1fr, auto),
      align: (left + bottom, right + bottom),
      [#text(weight: "bold")[#item.name]],
      [#text(size: 8.5pt, fill: muted)[#item.tech_line]],
    )
    #v(0.8mm)
    #for bullet in item.bullets [
      #pad(left: 3.5mm)[• #bullet]
    ]
    #if item.url != "" [
      #pad(left: 3.5mm)[#text(size: 8.3pt, fill: muted)[#item.url]]
    ]
    #v(2mm)
  ]
]

// --- Skills & Languages ---
#section_heading(data.headings.skills)
#if data.skills_line != "" [
  #text(weight: "semibold")[#data.labels.tech_skills:] #data.skills_line
  #parbreak()
]
#text(weight: "semibold")[#data.labels.languages:] #data.languages_line
#parbreak()
#if data.availability_line != "" [
  #text(weight: "semibold")[#data.labels.availability:] #data.availability_line
]
