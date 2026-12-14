# Problem

GovRAG is a prototype chatbot for one public-sector procedure: applying for a UK passport from within the UK. It answers questions from the official GOV.UK guidance and shows the passage each answer rests on. It can also check a fictitious application against the document list for its case and report what is missing.

GovRAG is a prototype for a technical exercise. It is not an official service, and it makes no decision about anyone's eligibility.

Status on 2026-12-13: delivered. The prototype is built and measured, and this file is the problem statement it was built against; README.md sums up what was built and found, and ARCHITECTURE.md and TESTING.md give the detail, including that no comparison of the workflow with a single chain was run.

## Relevance

**The problem.** The papers an applicant must send depend on their situation. The guidance gives a different list for a first passport and for a renewal, for an adult and for a child, for someone born in the UK before 1 January 1983 and for someone born later, and for someone whose name has changed. Certificates must be originals or official copies. The usual processing time, within 3 weeks, starts only when the documents arrive, and an application can take longer when the office needs more information (https://www.gov.uk/government/organisations/hm-passport-office/about/about-our-services).

An applicant who reads the wrong list sends an incomplete application. That costs the applicant time and the office extra work. No figure is claimed here: the project has no data on how often applications are incomplete.

**Beyond passports.** Many administrative procedures have the same shape: published rules, lists that depend on the case, and an office that needs a complete file. The design is not tied to this corpus. The loading step (ingestion) is planned so that another guidance corpus with clear reuse terms, for example a Hungarian one, can be loaded in the same way.

**Why a UK source.** There are three reasons.

1. Reuse is clearly allowed. GOV.UK publishes its content under the Open Government Licence v3.0, which permits copying and adapting with attribution. The text can therefore be stored in a public repository, so that the project runs offline on the same text every time.
2. The text is guidance written for applicants. It covers one procedure and lists the documents case by case.
3. It is plain English. The exercise requires open-source models that run locally, and plain English is expected to ask the least of small models. This expectation has not been measured yet.

The cost is that the source is not Hungarian, so its relevance for a reviewer in Hungary is indirect. Such a reviewer checks an answer against the cited passage, not against their own knowledge of the rules.

Two other sources were considered. Hungarian legislation on travel documents is outside copyright, but it is statute text and not guidance for applicants, and it needs a small model that handles Hungarian legal text well, which was not tested. The EU's Your Europe pages were set aside because their reuse terms could not be confirmed.

## Users and their needs

- **A citizen who is about to apply.** They ask what to send in their situation, how long it takes, or which office to turn to. They need a short answer in plain words, with the passage and the page address, so that they can check it at the source.
- **A caseworker who checks an application before it is processed.** They need to see which required documents are missing for that case, and which passage requires each one. In this prototype the application is always a fictitious record.

Both need answers tied to the published text and not to the model's memory. Both need the system to say so when the guidance does not cover a question.

## In scope and out of scope

In scope:

- Citizen enquiries, answered from the published text, with the source passage and its page address.
- A completeness check of a fictitious application: the documents in the record are compared with the documents the guidance asks for in that case.
- A department lookup: which office or service handles a request, for example a copy of a birth certificate.
- The answer "not enough evidence" when the corpus does not cover a question.

Out of scope:

- Deciding eligibility. GovRAG reports what the guidance asks for. It does not judge whether a person qualifies for a passport.
- Real applicant data. Every applicant record is fictitious and labelled synthetic.
- Sending anything to anyone. Nothing is submitted to an office or to any other outside system.
- Applications made from outside the UK, the Welsh versions of the pages, and guidance written for passport office staff.
- Official or legal advice. GOV.UK remains the authority.

A referral draft (a note that passes a case to another office) is not part of this baseline. If it is added later, it stays a local draft.

## Why agentic RAG

RAG (retrieval-augmented generation) means that the model answers from passages retrieved from the corpus. Its simplest form is a single chain: one search, then one answer. That is enough for a question such as "What do I need to renew an adult passport?".

The check of the source pages confirmed three things that a single chain handles poorly.

1. **The right list depends on the case.** For a first adult passport, the documents depend on where and when the applicant was born, and on which parent's documents are used. A child's first passport has its own list and its own signing rules. One search with the user's words can return the list of the wrong case. The system first has to work out the case and then retrieve for it.
2. **One question can need passages from several places.** The documents for a child's passport, the rule for a changed name and the processing time are on different pages or in different parts of a guide.
3. **Some steps are not retrieval.** Checking the documents in an application against a required list is a comparison, not a search. Naming the office for a request is a lookup in a small table.

An agentic workflow, built with LangGraph as the exercise requires, addresses these as follows.

- **A routing decision.** The workflow decides whether a question is simple or multi-part. A simple question goes straight to retrieval. A multi-part question is planned first.
- **A split into sub-tasks.** A multi-part question is broken into steps, for example: identify the case, retrieve its rules, compare them with what the applicant has, name the responsible office. Each step runs on its own, and the workflow's state keeps the intermediate results.
- **Two tools.** The department lookup returns the office or service for a request. The document completeness check compares the documents in a fictitious record with the required list and returns the missing items. The completeness check is the tool that is not retrieval.
- **A separate RAG subgraph.** Retrieval is a module of its own. The main workflow calls it whenever a step needs evidence, and it returns passages with their source addresses.
- **A check before the answer.** If the retrieved passages do not support an answer, the system says "not enough evidence" and does not guess.

What is not shown: that this workflow answers better than a single chain on this corpus. No single-chain baseline was run.

## Example questions

One question of each type. The expected answers were read from the pages on 2026-12-10.

**1. Simple, retrieval only.** "What do I need to renew an adult passport?"

- Expected: the old passport, and any valid passport from another country (the passport itself, or a colour photocopy of every page). Online: a digital photo and a credit or debit card. With a paper form: 2 new identical printed photos.
- Page: https://www.gov.uk/renew-adult-passport/renew

**2. Multi-part.** "My daughter is 12 and needs her first passport. The surname she uses is not the one on her birth certificate. What proof of her name do I send, and how much does the passport cost?"

- Expected, name: a signed and dated letter from everyone with parental responsibility, confirming the name change and that they agree to the child getting a new passport; a deed poll; and at least one piece of evidence that the new name is in use, for example NHS records, child benefits or school records.
- Expected, cost: £66.50 to apply online and £80 with a paper form, for a standard 34-page child passport.
- Pages: https://www.gov.uk/get-a-child-passport/first-child-passport and https://www.gov.uk/passport-fees
- Changed on 2026-12-13. The first wording asked "What do I send, and how long does it take?". The time, usually within 3 weeks, is on the about-our-services page, but the search for it returned the "How long it takes" headings of the application pages, which only point to another page. On the package, the answer said there was not enough evidence for the time on each of three runs.

**3. Completeness tool, on a fictitious record.** "This application has a birth certificate and two photos. Is it complete for a first adult passport?"

- The record (fictitious): a paper application; the applicant was born in the UK in 1990; documents supplied: full birth certificate, 2 identical printed photos.
- Expected: no. Missing for this case: a document for one parent, for example that parent's full UK birth certificate or a British passport that was valid when the applicant was born; the parents' marriage certificate, if the parent's document is the father's; and the countersignatory's part, which is section 10 of the form and a signature and date on one of the photos.
- The answer changes with the record. For an applicant born in the UK before 1 January 1983, the birth certificate covers the supporting documents, and only the countersignatory's part is missing.
- Pages: https://www.gov.uk/apply-first-adult-passport/what-documents-you-need-to-apply and https://www.gov.uk/apply-first-adult-passport/apply-by-post

**4. Department lookup.** "Which office deals with a lost birth certificate that I need for the application?"

- Expected: the General Register Office, for a birth registered in England or Wales. The local register office where the birth was registered can also issue a copy. Scotland and Northern Ireland each have their own process. The passport guidance asks for an official copy when the original is missing.
- Pages: https://www.gov.uk/order-copy-birth-death-marriage-certificate and https://www.gov.uk/apply-first-adult-passport/what-documents-you-need-to-apply

**5. Outside the corpus.** "What is the fee for a Hungarian visa?"

- Expected: "not enough evidence". No page in the corpus covers visas for Hungary. The answer must not come from the model's memory, and it must not use the UK passport fees.
- Page: none.

## Sources

All facts about the passport procedure in this file come from the GOV.UK pages listed in docs/DATA_SOURCES.md, which also records the licence, the attribution and how the corpus is stored. Contains public sector information licensed under the Open Government Licence v3.0.
