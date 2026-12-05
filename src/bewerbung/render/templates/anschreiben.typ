// Vendored offline DIN 5008 Form B Anschreiben template (no external network imports).
// Receives all fields cleanly via `sys.inputs.data` JSON to eliminate Typst markup injection.

#let data = json(bytes(sys.inputs.at("data")))

#let accent = rgb("#1E3A5F")
#let muted = rgb("#475569")
#let border = rgb("#CBD5E1")

#set document(
  title: data.subject,
  author: data.sender_name,
)

#set page(
  paper: "a4",
  margin: (left: 25mm, right: 20mm, top: 20mm, bottom: 18mm),
  background: {
    // DIN 5008 Form B folding marks (105 mm, 210 mm) & punch mark (148.5 mm)
    place(top + left, dx: 5mm, dy: 105mm, line(length: 4mm, stroke: 0.35pt + border))
    place(top + left, dx: 5mm, dy: 148.5mm, line(length: 6mm, stroke: 0.35pt + border))
    place(top + left, dx: 5mm, dy: 210mm, line(length: 4mm, stroke: 0.35pt + border))
  },
)

#set text(
  font: ("Inter", "Liberation Sans", "DejaVu Sans"),
  size: 10pt,
  lang: data.language,
  fill: rgb("#0F172A"),
)

#set par(leading: 0.62em, spacing: 0.85em, justify: false)

// --- Top Sender Header ---
#grid(
  columns: (1fr, auto),
  align: (left + bottom, right + bottom),
  [
    #text(size: 15pt, weight: "bold", fill: accent)[#data.sender_name]
  ],
  [
    #set text(size: 8.5pt, fill: muted)
    #data.sender_contact_line
  ],
)
#v(2mm)
#line(length: 100%, stroke: 0.8pt + accent)
#v(6mm)

// --- Recipient Address Block (DIN 5008 window zone) + Right Date ---
#grid(
  columns: (88mm, 1fr),
  align: (left + top, right + bottom),
  [
    #text(size: 7.5pt, fill: muted)[#underline(offset: 2pt)[#data.return_address_line]]
    #v(2.5mm)
    #set par(leading: 0.55em, spacing: 0.3em)
    #for line_item in data.recipient_lines [
      #line_item \
    ]
  ],
  [
    #text(size: 9.5pt, fill: muted)[#data.location_date]
  ],
)

#v(8mm)

// --- Subject Line (Betreff — bold, no 'Betreff:' prefix) ---
#text(size: 11pt, weight: "bold", fill: accent)[#data.subject]

#v(4.5mm)

// --- Salutation (Deterministic Duden / DIN 5008) ---
#data.salutation

#v(3mm)

// --- Letter Body Paragraphs ---
#for para in data.paragraphs [
  #para
  #parbreak()
]

#v(4mm)

// --- Deterministic Closing & Name ---
#data.closing

#v(7mm)

#text(weight: "semibold")[#data.sender_name]

#if data.anlagen != "" [
  #v(5mm)
  #text(size: 8.5pt, fill: muted)[
    #text(weight: "semibold")[#data.anlagen_label:] #data.anlagen
  ]
]
