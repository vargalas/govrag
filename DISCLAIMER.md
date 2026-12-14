# Disclaimer

GovRAG is a prototype, built as a job-application exercise. This file says what it is not, where its data and models come from, and which AI tools built it. [README.md](README.md) says what it is and how to run it.

## Not an official service

GovRAG is not a GOV.UK or HM Passport Office service. It gives no official or legal advice and decides nobody's eligibility. Its answers can be wrong: check them on GOV.UK. The passages behind an answer are shown with the title and address of their page, and [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists all 16 pages with their addresses, for example https://www.gov.uk/apply-first-adult-passport. The applicant records and the simulated compliance incidents are made up, and no real personal data is used.

## The data: freely available

- **What it is.** 16 pages of www.gov.uk on applying for a UK passport, published by HM Passport Office, about 22,700 words in all. [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists each page with its address. The text was copied on 13 December 2026. Only text is stored: no images, logos or pictures of passports.
- **Licence.** The Open Government Licence v3.0, at https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/. It allows copying, publishing, distributing, transmitting and adapting the information, commercially or not, and asks that the source is acknowledged with the attribution statement below.
- **Attribution.** Contains public sector information licensed under the Open Government Licence v3.0. Source: GOV.UK, HM Passport Office. © Crown copyright.
- **GOV.UK's own statement.** GOV.UK's terms and conditions, in the section "Using GOV.UK content", say that most of its content is published under the Open Government Licence, which also sets out which content is exempt: https://www.gov.uk/help/terms-conditions. The footer of every page says that all content is available under the licence, except where otherwise stated.
- **It can be out of date.** The guidance can change after the copy date. The booklet in the corpus is dated 19 May 2022, older than the guide pages, which changed in 2026 ([docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)).
- **No endorsement.** The licence gives no right to suggest official status or the publisher's endorsement, and the use of the text here implies none.

## The models

Two open-weight models answer and embed. Neither is part of this repository.

| Model | Role | Publisher | Licence |
|---|---|---|---|
| `gemma-4-26B-A4B-it`, the 4-bit file | chat | Google | Apache-2.0 |
| `bge-m3`, the 8-bit file | embeddings | BAAI | MIT |

The setup takes both files from Hugging Face, or from a folder you have, and checks them against the SHA-256 sums pinned in `deploy/models.json`. They run on your machine, in Docker Desktop's Model Runner or in CPU containers, or on a model server of your own ([OPERATIONS.md, "Your own model server"](OPERATIONS.md#your-own-model-server)). The recorded results are those of these two files; another model gives other answers ([TESTING.md](TESTING.md)).

## AI tools used to build GovRAG

- **Claude Code**, Anthropic's AI coding tool, with Claude models (Fable, Opus and Sonnet). Under the author's direction they planned, wrote and verified the code, the tests and the documents. The author made the decisions.
- **An AI reader marked some evaluation facts.** The facts of the functional evaluation that no function could settle were read by an AI session, not by a person ([TESTING.md](TESTING.md), "The functional evaluation").
- **OpenRouter, until 2026-12-14.** For speed, development called the same two open models through OpenRouter, a paid hosted service. What was sent was the public guidance text, test questions and fictitious records. The code no longer has that back end, and the evaluation and load runs in [TESTING.md](TESTING.md) used the local models. The similarity floor was set on vectors made through OpenRouter and was not measured again ("Known limits of the results" in the same file).

## No licence, no warranty

GovRAG's own code and documents are the author's work, shared for the review of this exercise. No open-source licence is granted with this repository. It comes without any warranty: it is provided as it is, and its author is not liable for its use. The GOV.UK text under `data/corpus/` is Crown copyright and stays under the Open Government Licence v3.0, as above.
