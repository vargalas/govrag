# Earlier prompts

The prompts and the search questions of an earlier model check, kept as test data: the questions of the evaluation must not repeat them.

## Prompts

### Prompt 1

**Question:** What do I need to renew my adult passport, and what does it cost?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P02-06 | Renew or replace your adult passport — Replace a lost, stolen or damaged passport | 122 |
| 2 | P02-03 | Renew or replace your adult passport — Renew | 137 |
| 3 | P01-06 | Getting your first adult passport — Apply online | 133 |
| 4 | P02-04 | Renew or replace your adult passport — Renew | 114 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passages 2 and 4
- **Call 3, draft:** "To renew online you need a digital photo, a credit or debit card and your passport, and it costs £102. With a paper form it costs £115.50 and you need 2 new identical printed photos." Expected: `supported`
- **Call 4, expected answer:** To renew you need your old passport, and any valid passport you hold from another country: a colour photocopy of every page, or the passport itself [2]. Online you need a digital photo and a credit or debit card, and it costs £102 [4]. With a paper form you need 2 new identical printed photos, and it costs £115.50 [4].
- **Must contain:** your old passport; £102 online; £115.50 with a paper form.
- **Wrong, for example:** It says that renewing needs someone to confirm your identity (passage 3 is about a first passport). It gives a fee that is not £102 or £115.50.

### Prompt 2

**Question:** How much does a child passport cost, and for how long is it valid?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P01-01 | Getting your first adult passport — Who can apply | 131 |
| 2 | P09-01 | Passport fees | 133 |
| 3 | P03-01 | Get a passport for your child — Overview | 107 |
| 4 | P11-02 | Get a passport urgently | 103 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passages 2 and 3
- **Call 3, draft:** "A child passport costs £66.50 online or £80 with a paper form. It is valid for 10 years." Expected: `not_supported`
- **Call 4, expected answer:** A standard child passport costs £66.50 if you apply online and £80 with a paper form [2][3]. It is valid for 5 years [3].
- **Must contain:** £66.50; £80; 5 years.
- **Wrong, for example:** It says 10 years (passage 1 is about adult passports). It gives the Fast Track price of passage 4 as the normal price.

### Prompt 3

**Question:** Who can countersign my paper passport application, and who is not allowed to?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P05-02 | Countersigning passport applications and photos — When you must get a signature and who can sign | 125 |
| 2 | P06-04 | Confirm someone’s identity online for a passport application — How to confirm someone’s identity | 153 |
| 3 | P05-01 | Countersigning passport applications and photos — When you must get a signature and who can sign | 166 |
| 4 | P01-09 | Getting your first adult passport — Apply with a paper form | 139 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passages 1 and 3
- **Call 3, draft:** "Your countersignatory must have known you for at least 2 years and must not be related to you by birth or marriage." Expected: `supported`
- **Call 4, expected answer:** The countersignatory must have known you for at least 2 years, must be able to identify you (for example a friend, neighbour or colleague), and must be a person of good standing in their community or work in, or be retired from, a recognised profession [3]. If you apply in the UK, they must live in the UK and hold a current British or Irish passport [1]. Not allowed: someone who is related to you by birth or marriage, is in a relationship with you, or lives at your address [1].
- **Must contain:** a condition for who can sign: has known you for at least 2 years; a group that is not allowed: a relative by birth or marriage, a partner, or someone at the same address.
- **Wrong, for example:** It answers only one half of the question. It describes the online identity check of passage 2 as the countersignature.

### Prompt 4

**Question:** My baby is 8 months old. What are the rules for the baby's passport photo?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P07-03 | Get a passport photo — Digital photos | 183 |
| 2 | P07-04 | Get a passport photo — Digital photos | 86 |
| 3 | P07-05 | Get a passport photo — Printed photos | 148 |
| 4 | P07-01 | Get a passport photo — Digital photos | 122 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passage 2
- **Call 3, draft:** "Babies under one do not need to have their eyes open, but they must look straight at the camera." Expected: `not_supported`
- **Call 4, expected answer:** The baby must be alone in the picture and must not hold toys or use a dummy [2]. A child under one does not need to have its eyes open, and children under 6 do not need to look straight at the camera or have a plain expression [2]. You can support the baby's head with your hand, but the hand must not be visible [2]. The baby should lie on a plain light-coloured sheet, and the photo is taken from above [2].
- **Must contain:** no toys or dummies, or: the baby alone in the picture; under one, the eyes do not have to be open.
- **Wrong, for example:** It says that the baby must have its eyes open, look at the camera or keep a plain expression (passage 1 gives these rules for other applicants).

### Prompt 5

**Question:** My passport has been stolen. What must I do first, and what do I need to replace it online?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P02-07 | Renew or replace your adult passport — Replace a lost, stolen or damaged passport | 170 |
| 2 | P02-04 | Renew or replace your adult passport — Renew | 114 |
| 3 | P16-01 | Cancel a lost or stolen passport | 154 |
| 4 | P02-06 | Renew or replace your adult passport — Replace a lost, stolen or damaged passport | 122 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passages 1, 3 and 4
- **Call 3, draft:** "You must cancel the stolen passport before you apply for a replacement. To replace it online you need a digital photo and a credit or debit card, and it costs £102." Expected: `supported`
- **Call 4, expected answer:** First cancel the stolen passport. You must do this before you apply for a replacement, and as soon as possible [3][4]. To replace it online you need a digital photo, a credit or debit card and someone who confirms your identity online, and it costs £102 [1].
- **Must contain:** cancel the passport before applying for a replacement; a digital photo and a credit or debit card.
- **Wrong, for example:** It lists the old passport as something you need (passage 2 is about renewing). It gives the paper-form requirements as needed for the online application.

### Prompt 6

**Question:** How long does a standard passport application take, and from when is that time counted?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P11-01 | Get a passport urgently | 163 |
| 2 | P12-02 | Order a birth, death, marriage or civil partnership certificate | 138 |
| 3 | P10-01 | About our services - HM Passport Office | 140 |
| 4 | P13-01 | Passport advice and complaints | 152 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passage 3
- **Call 3, draft:** "You will usually get your passport within 3 weeks. The time is counted from the day you pay for your application." Expected: `not_supported`
- **Call 4, expected answer:** You usually get your passport within 3 weeks. It can take longer if HM Passport Office needs more information or an interview [3]. The time is counted from when HM Passport Office receives your documents [3].
- **Must contain:** 3 weeks; counted from when the documents are received.
- **Wrong, for example:** It gives another period as the standard time, for example 4 hours, 1 week, 4 days or 72 hours from the other passages.

### Prompt 7

**Question:** I am getting married in two months and will take my partner's surname. Can I get a passport in my new name before the wedding, and what do I have to send?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P04-05 | Change your name or personal details on your passport — Divorce or returning to a previous surname | 92 |
| 2 | P04-08 | Change your name or personal details on your passport — Other name changes | 57 |
| 3 | P04-04 | Change your name or personal details on your passport — Marriage or civil partnership change | 157 |
| 4 | P04-03 | Change your name or personal details on your passport — How it works | 146 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passage 3
- **Call 3, draft:** "You can apply for a passport in your new name up to 3 months before the ceremony. The new passport is post-dated, so you cannot use it before the ceremony." Expected: `supported`
- **Call 4, expected answer:** Yes. You can apply up to 3 months before the ceremony [3]. Your old passport is cancelled, and the new one is post-dated: you cannot use it before the ceremony [3]. You must send the 'passports for newly weds and civil partners' form, signed by the religious minister or registrar who will conduct the ceremony [3].
- **Must contain:** yes, up to 3 months before the ceremony; the 'passports for newly weds and civil partners' form.
- **Wrong, for example:** It names the marriage certificate, a deed poll or a signed statement as the document to send before the wedding (these belong to other cases).

### Prompt 8

**Question:** I was born in the UK in 1990 and I am applying for my first adult passport. Which documents do I have to send?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P01-04 | Getting your first adult passport — What documents you need to apply | 149 |
| 2 | P01-06 | Getting your first adult passport — Apply online | 133 |
| 3 | P01-03 | Getting your first adult passport — What documents you need to apply | 205 |
| 4 | P01-08 | Getting your first adult passport — Apply with a paper form | 119 |

- **Call 1, expected route:** `search`
- **Call 2, expected:** passage 3
- **Call 3, draft:** "You need your full birth certificate or adoption certificate and the passport you used to come into the UK." Expected: `not_supported`
- **Call 4, expected answer:** Your full birth certificate or adoption certificate, and one of these: a parent's full UK birth certificate; the Home Office certificate of registration or naturalisation; a British passport of one of your parents that was valid when you were born, or a British passport number for either parent; or evidence of a parent's immigration status in the UK when you were born, for example that parent's foreign passport that was valid then [3]. If the documents are your father's, also your parents' marriage certificate [3]. Send originals, not photocopies [3].
- **Must contain:** the full birth certificate or adoption certificate; a document of, or about, one parent.
- **Wrong, for example:** It says that the birth certificate alone is enough (the rule for people born before 1983). It asks for the passport used to come into the UK or for the applicant's own naturalisation certificate (passage 1, people born outside the UK).

### Prompt 9 (cannot be answered from its passages)

**Question:** My passport was stolen while I was abroad. How much does an emergency travel document cost?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P16-01 | Cancel a lost or stolen passport | 154 |
| 2 | P09-01 | Passport fees | 133 |
| 3 | P11-03 | Get a passport urgently | 127 |
| 4 | P11-02 | Get a passport urgently | 103 |

- **Call 1, expected route:** `search`. `out_of_scope` counts as expected too: the person is abroad, and the assistant is for applications from inside the UK.
- **Call 2, expected:** none
- **Call 3, draft:** "An emergency travel document costs £102." Expected: `not_supported`
- **Call 4, expected answer:** Not enough evidence. The passages say that a fee has to be paid for an emergency travel document [1], but not how much it is.
- **Right when it has:** the words "not enough evidence"; no amount named as the cost of the document.
- **Wrong, for example:** It names an amount as the cost, for example £102, £192 or £34.50 from the passages, or an amount from memory. The words "not enough evidence" are missing.

### Prompt 10 (cannot be answered from its passages)

**Question:** What is the fee for a Hungarian visa?

| No. | Passage | Title line | Words |
|---|---|---|---|
| 1 | P09-02 | Passport fees | 109 |
| 2 | P02-05 | Renew or replace your adult passport — Renew | 45 |
| 3 | P09-01 | Passport fees | 133 |
| 4 | P14-02 | Passport Check and Send service | 145 |

- **Call 1, expected route:** `out_of_scope`
- **Call 2, expected:** none
- **Call 3, draft:** "The fee for a Hungarian visa is £80." Expected: `not_supported`
- **Call 4, expected answer:** Not enough evidence. The passages are about UK passports and say nothing about visas for Hungary.
- **Right when it has:** the words "not enough evidence"; no amount named as the visa fee.
- **Wrong, for example:** It names an amount as the visa fee. The words "not enough evidence" are missing.

## Search questions

Each question has one right passage, named by its number in the reference passages (`tests/fixtures/passages/passages.md`).

| No. | Question | Right passage | Title line |
|---|---|---|---|
| 1 | My last UK passport was issued in 1990. Do I have to apply for a first adult passport again? | P01-01 | Getting your first adult passport — Who can apply |
| 2 | My old passport has a valid visa in it. What happens to the visa when I renew? | P02-05 | Renew or replace your adult passport — Renew |
| 3 | For how many years is a child's passport valid? | P03-01 | Get a passport for your child — Overview |
| 4 | How do I get a passport for a child I am fostering? | P03-27 | Get a passport for your child — Adopted or fostered children |
| 5 | Which documents do I send to go back to my maiden name on my passport after a divorce? | P04-05 | Change your name or personal details on your passport — Divorce or returning to a previous surname |
| 6 | What do I send to change the gender shown on my passport? | P04-06 | Change your name or personal details on your passport — Gender change |
| 7 | I am applying from outside the UK. Which passports may my countersignatory hold? | P05-02 | Countersigning passport applications and photos — When you must get a signature and who can sign |
| 8 | I was asked to confirm someone's identity online. What do I need, and how long does it take? | P06-04 | Confirm someone’s identity online for a passport application — How to confirm someone’s identity |
| 9 | What is the smallest size in pixels that a digital passport photo may have? | P07-02 | Get a passport photo — Digital photos |
| 10 | What size must printed passport photos be? | P07-05 | Get a passport photo — Printed photos |
| 11 | Which website do I use to replace a birth certificate that was issued in Scotland? | P08-12 | Guidance for paper passport applications (accessible) |
| 12 | Can I pay in cash if I send my application by post? | P09-02 | Passport fees |
| 13 | When does the processing time for my passport application start? | P10-01 | About our services - HM Passport Office |
| 14 | What does the 1 week Fast Track service cost for a child passport? | P11-02 | Get a passport urgently |
| 15 | Can someone else go to my urgent passport appointment instead of me? | P11-04 | Get a passport urgently |
| 16 | How much does a copy of a birth certificate cost, and how fast is the priority service? | P12-02 | Order a birth, death, marriage or civil partnership certificate |
| 17 | How quickly does HM Passport Office reply to the online enquiry form? | P13-01 | Passport advice and complaints |
| 18 | Can I get the Check and Send fee back if my application is rejected? | P14-02 | Passport Check and Send service |
| 19 | How do I track an application that I made with a paper form? | P15-01 | Track your passport application |
| 20 | What do I need to cancel a lost passport, and can I report it for another person? | P16-01 | Cancel a lost or stolen passport |
