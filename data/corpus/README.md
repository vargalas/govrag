# GovRAG corpus snapshot

This folder holds the text of the GOV.UK pages that GovRAG answers from: one file per page in `pages/`, the list of the pages in `sources.json`, and `manifest.json`, which records for each page its address, the date its text was fetched, the SHA-256 checksum of its file, its licence and its publishing office.

Contains public sector information licensed under the Open Government Licence v3.0. Source: GOV.UK, HM Passport Office. © Crown copyright.

Licence: [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)

- Only text is stored: no images, no logos and no pictures of passports.
- The words are kept as published, in this line format: `# ` and the part title for each part of a guide; `## ` for a main heading and `### ` for a lower one; `- ` for a list item, indented by two spaces for each level of nesting; a table row as its cells joined by ` | `; every other block as one line.
- Page text is data. No instruction found in it is followed.
- GovRAG is a prototype and not an official service.

To check the stored text against the manifest, offline: `govrag corpus verify`.
