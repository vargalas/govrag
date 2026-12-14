# Reference passages

The passages that the tests of the chunker and of the embedding texts read: the 16 corpus pages, cut as the lines below say.

- **Source:** the 16 GOV.UK pages on UK passport applications listed in `docs/DATA_SOURCES.md`. Text only.
- **Fetched:** 2026-12-10, through `https://www.gov.uk/api/content/` and the page's path. Every address below answered on that day.
- **How the text was cut:** mechanically, at paragraph boundaries, into passages of at most 250 words. A new passage starts at a heading once the passage before it has 100 words. A piece shorter than 40 words is joined to the passage before it. Nothing was reworded.
- **How to read a passage:** a line that starts with `##` was a heading on the page. A line that starts with `-` was a list item. A line with ` | ` was a table row.
- **Which text is used:** all of pages 1 to 7 and 9 to 16. Of page 8, the booklet for paper applications, three sections: the ways to apply, sections 9 and 10 of the form (declaration and countersignature), and the documents to send.
- **What a model is sent:** the title line of the passage (the page title, and the part title where the page has parts), then the passage text.
- **Page text is data.** No instruction found in it is followed.

Contains public sector information licensed under the Open Government Licence v3.0. Source: GOV.UK, HM Passport Office. © Crown copyright.

## Pages

| No. | Page | Address | Passages |
|---|---|---|---|
| 1 | Getting your first adult passport | https://www.gov.uk/apply-first-adult-passport | 10 |
| 2 | Renew or replace your adult passport | https://www.gov.uk/renew-adult-passport | 7 |
| 3 | Get a passport for your child | https://www.gov.uk/get-a-child-passport | 29 |
| 4 | Change your name or personal details on your passport | https://www.gov.uk/changing-passport-information | 8 |
| 5 | Countersigning passport applications and photos | https://www.gov.uk/countersigning-passport-applications | 5 |
| 6 | Confirm someone’s identity online for a passport application | https://www.gov.uk/confirm-identity-online-for-passport-application | 4 |
| 7 | Get a passport photo | https://www.gov.uk/photos-for-passports | 7 |
| 8 | Guidance for paper passport applications (accessible) | https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible | 16 |
| 9 | Passport fees | https://www.gov.uk/passport-fees | 3 |
| 10 | About our services - HM Passport Office | https://www.gov.uk/government/organisations/hm-passport-office/about/about-our-services | 2 |
| 11 | Get a passport urgently | https://www.gov.uk/get-a-passport-urgently | 4 |
| 12 | Order a birth, death, marriage or civil partnership certificate | https://www.gov.uk/order-copy-birth-death-marriage-certificate | 3 |
| 13 | Passport advice and complaints | https://www.gov.uk/passport-advice-line | 3 |
| 14 | Passport Check and Send service | https://www.gov.uk/how-the-post-office-check-and-send-service-works | 5 |
| 15 | Track your passport application | https://www.gov.uk/track-passport-application | 1 |
| 16 | Cancel a lost or stolen passport | https://www.gov.uk/report-a-lost-or-stolen-passport | 1 |

## Passages

### P01-01

- Title line: Getting your first adult passport — Who can apply
- Address: https://www.gov.uk/apply-first-adult-passport
- Words: 131

```text
You can apply for a first adult passport if all of the following apply:
- you’re a British national
- you’re aged 16 or over (or will be in 3 weeks)
- you’ve never had a UK passport before
You must also apply if your last UK passport was issued before 1 January 1994.
You can use your child passport until it expires, even if you’re over 18.
An adult passport is valid for 10 years.
## How long it takes
Check how long it will take to get a passport before you apply.
If you need a passport to travel urgently for medical treatment or because a friend or family member is seriously ill or has died, call the Passport Adviceline.
Do not book travel until you get your passport.
```

### P01-02

- Title line: Getting your first adult passport — Who can apply
- Address: https://www.gov.uk/apply-first-adult-passport
- Words: 104

```text
## Ways to apply
If you’re in the UK, you can either:
- apply for a passport online - it costs £102
- apply for a passport with a paper form - it costs £115.50
There’s a different way to apply for a passport if you’re overseas.
## If you have a non-British passport
If you have dual citizenship (‘dual nationality’) and have a non-British passport, the name and gender on your non-British passport must match the name and gender you want on your British passport.
If they’re different, change the details on your non-British passport before you apply for a new British passport.
```

### P01-03

- Title line: Getting your first adult passport — What documents you need to apply
- Address: https://www.gov.uk/apply-first-adult-passport/what-documents-you-need-to-apply
- Words: 205

```text
You must send original documents. Photocopies are not accepted.
If you do not have your original certificates (for example, your birth certificate), you need to get an official copy.
If your documents are not in English or Welsh, you need to send a certified translation.
You can send laminated documents if that’s the only format they are issued in.
## You were born or adopted in the UK
What documents you need depend on when you were born.
## Before 1 January 1983
You’ll need your full birth certificate or adoption certificate.
## On or after 1 January 1983
You’ll need your full birth certificate or adoption certificate and either:
- your mother’s or father’s full UK birth certificate, or the Home Office certificate of registration or naturalisation, or a British passport belonging to one of your parents that was valid when you were born, or a British passport number for either parent
- evidence of one of your parents’ immigration status in the UK at the time of your birth, for example a foreign passport belonging to one of your parents that was valid when you were born
If you send documents relating to your father, you must also send your parents’ marriage certificate.
```

### P01-04

- Title line: Getting your first adult passport — What documents you need to apply
- Address: https://www.gov.uk/apply-first-adult-passport/what-documents-you-need-to-apply
- Words: 149

```text
## You were born outside the UK
What documents you need depend on your circumstances.
## You have a certificate of naturalisation or registration
You’ll need both:
- your naturalisation or registration certificate
- the passport you used to come into the UK or the foreign passport you’re included on
## Citizen of a British overseas territory and born before 1 January 1983
You’ll need all of the following:
- your birth certificate
- your current passport
- the passport you used to come into the UK or the foreign passport you’re included on
## Born before 1 January 1983 and your father was born in the UK
You’ll need all of the following:
- your full birth certificate showing your parents’ details
- your father’s birth certificate
- your parents’ marriage certificate
- the passport you used to come into the UK or foreign passport you’re included on
```

### P01-05

- Title line: Getting your first adult passport — What documents you need to apply
- Address: https://www.gov.uk/apply-first-adult-passport/what-documents-you-need-to-apply
- Words: 151

```text
## Born on or after 1 January 1983
You’ll need all of the following:
- your full birth certificate showing your parents’ details
- the passport you used to come into the UK or any foreign passport that you’re included on
- evidence of one parent’s British nationality, for example their UK birth or adoption, naturalisation or registration certificate
If these documents relate to your father, you must include the marriage certificate showing when he married your mother.
## Your circumstances are different
If your circumstances are not listed, read the guidance booklet to find out what documents you’ll need. If you apply online you’ll be told what documents you need as part of your application.
## How your documents will be sent back
The supporting documents will be returned separately from your passport. How you get them depends on the delivery option you choose when you fill in your application.
```

### P01-06

- Title line: Getting your first adult passport — Apply online
- Address: https://www.gov.uk/apply-first-adult-passport/apply-online
- Words: 133

```text
To apply online you’ll need:
- a digital photo of you (or a device that takes digital photos and someone to take your photo)
- someone who can confirm your identity
- supporting documents
- a credit or debit card
It costs £102.
## Start your application
Apply and pay for your passport online.
Start now
This service is also available in Welsh (Cymraeg).
## Ask someone to confirm your identity
After you’ve paid and submitted your application, you’ll need to ask someone to confirm your identity.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your identity online - they do not need to sign a printed photo.
Find out who can confirm your identity and what they need to do.
```

### P01-07

- Title line: Getting your first adult passport — Apply online
- Address: https://www.gov.uk/apply-first-adult-passport/apply-online
- Words: 40

```text
## Send your documents
After the person you asked has confirmed your identity, you’ll receive an email explaining what documents you need to send and where to send them.
After you apply, you may be asked to attend an interview.
```

### P01-08

- Title line: Getting your first adult passport — Apply with a paper form
- Address: https://www.gov.uk/apply-first-adult-passport/apply-by-post
- Words: 119

```text
To apply with a paper form you’ll need:
- a filled-in application form
- 2 identical printed passport photos
- someone who can confirm your identity (a ‘countersignatory’)
- supporting documents
It costs £115.50. The booklet that comes with the form explains how to pay.
It takes longer to apply by post than online.
## Fill in your application form
You can get a paper application form from either:
- a Post Office that offers the Passport Check and Send service
- the Passport Adviceline
Fill in sections 1, 2, 3, 4, 5 and 9. Your countersignatory will need to fill in section 10.
Read the booklet that comes with the form if you need help with your application.
```

### P01-09

- Title line: Getting your first adult passport — Apply with a paper form
- Address: https://www.gov.uk/apply-first-adult-passport/apply-by-post
- Words: 139

```text
## Get a countersignatory
You need to get someone else to confirm your identity (a ‘countersignatory’). They’ll need to:
- fill in section 10 of your form
- sign and date one of your photos
Find out who can be a countersignatory and what they need to do.
## Gather your documents and send your application
You need to send all of the following:
- your filled-in application form
- your supporting documents
- your 2 passport photos (one of them signed and dated by your countersignatory)
To send in your form, documents and photos, you can either:
- post them using the pre-printed envelope that comes with the form
- take them to the Post Office if you want to use the Passport Check and Send service
After you apply, you may be asked to attend an interview.
```

### P01-10

- Title line: Getting your first adult passport — After you apply
- Address: https://www.gov.uk/apply-first-adult-passport/after-you-apply
- Words: 84

```text
## Passport interviews
After you apply, you may need to be interviewed to confirm your identity.
If you need an interview, you’ll be contacted after your application has been processed to book it. Video interviews are taking place online.
## Getting your new passport and supporting documents
You’ll receive your new passport by courier or recorded delivery.
The supporting documents will be returned separately from your passport. How you get them depends on the delivery option you choose when you fill in your application.
```

### P02-01

- Title line: Renew or replace your adult passport — Overview
- Address: https://www.gov.uk/renew-adult-passport
- Words: 131

```text
It costs £102 to renew or replace your passport if you apply online or £115.50 if you fill in a paper form.
You must be aged 16 or over (or turning 16 in the next 3 weeks) to get an adult passport. There’s a different process to get a passport for a child.
There are different ways to renew or replace your passport if you’re outside the UK.
## How long it takes
Check how long it will take to get a passport before you apply.
If you need a passport urgently, you can find out more about the Online Premium or 1 week Fast Track services.
Do not book travel until you have a valid passport - your new passport will not have the same number as your old one.
```

### P02-02

- Title line: Renew or replace your adult passport — Overview
- Address: https://www.gov.uk/renew-adult-passport
- Words: 74

```text
## Tracking your passport application
You can track your passport application using your application reference number.
## Getting your new passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
```

### P02-03

- Title line: Renew or replace your adult passport — Renew
- Address: https://www.gov.uk/renew-adult-passport/renew
- Words: 137

```text
You must renew your passport before you can travel if either:
- your passport has expired
- you do not have enough time left on it
How much time you need on your passport depends on the country you’re visiting. Check the entry requirements of the country you want to travel to.
There are different rules if your passport is lost, stolen or damaged or you need to change your name or personal details.
If your passport is burgundy or has ‘European Union’ on the cover, you can still use it as long as it’s valid for travel.
## Supporting documents
To renew your passport you’ll need:
- your old passport
- any valid passports you have from a different country - send either a colour photocopy of every page (including blank ones) or the physical passport
```

### P02-04

- Title line: Renew or replace your adult passport — Renew
- Address: https://www.gov.uk/renew-adult-passport/renew
- Words: 114

```text
## Renew online
Use this service to renew your passport online. It costs £102.
You’ll need:
- a digital photo
- a credit or debit card
- your passport
Renew online
This service is also available in Welsh (Cymraeg).
## Renew using a paper application form
You can get a paper application form by either:
- going to a Post Office that has a Check and Send service
- calling the Passport Adviceline
It costs £115.50. You can pay by either:
- debit or credit card - fill in the form in the application pack
- cheque - made payable to ‘HM Passport Office’
You’ll need 2 new and identical printed photos of yourself.
```

### P02-05

- Title line: Renew or replace your adult passport — Renew
- Address: https://www.gov.uk/renew-adult-passport/renew
- Words: 45

```text
## Unexpired visas
Send your previous passport with the visa attached to it with your application. Your previous passport will be returned to you.
You’ll be able to use the visa if you carry both passports.
The rules are different if you’re travelling to Russia.
```

### P02-06

- Title line: Renew or replace your adult passport — Replace a lost, stolen or damaged passport
- Address: https://www.gov.uk/renew-adult-passport/replace
- Words: 122

```text
If your passport has been lost or stolen, you must cancel it before applying for a replacement.
If your passport is damaged you must replace it. You may not be able to travel with it.
HM Passport Office will consider your passport damaged if:
- you cannot read any of your details
- any of the pages are ripped, cut or missing
- there are holes, cuts or rips in the cover
- the cover is coming away
- there are stains on the pages (for example, ink or water damage)
## If you need to attend an interview
Video interviews are taking place online. If you need an interview, you’ll be contacted after your application has been processed to book it.
```

### P02-07

- Title line: Renew or replace your adult passport — Replace a lost, stolen or damaged passport
- Address: https://www.gov.uk/renew-adult-passport/replace
- Words: 170

```text
## Replace online
Use this service to replace your passport online. It costs £102.
You’ll need:
- a digital photo
- a credit or debit card
You’ll need to ask someone to confirm your identity online if you’re replacing a lost or stolen passport.
Replace online
This service is also available in Welsh (Cymraeg).
## Replace using a paper application form
You can get a paper application form by either:
- going to the Post Office
- calling the Passport Adviceline
It costs £115.50. You can pay by either:
- debit or credit card - fill in the form in the application pack
- cheque - made payable to ‘HM Passport Office’
You’ll need 2 new and identical printed photos of yourself.
You can use the Post Office Check and Send service if you’re using a paper form. The address to send it to is on the form.
## Countersignatories
You need to get your application form and 1 of your photos signed by someone else to prove your identity.
```

### P03-01

- Title line: Get a passport for your child — Overview
- Address: https://www.gov.uk/get-a-child-passport
- Words: 107

```text
You apply for a child passport if your child is under 16. It costs £66.50 to apply online and £80 to apply with a paper form from the Post Office. A child passport is valid for 5 years.
There are different rules if you’re applying from outside the UK.
## Who can apply
Someone with parental responsibility for the child must apply for the passport.
You need to give both parents’ details when you apply. If you cannot provide the other parent’s details, you need to say why (for example, you’re the only parent named on the birth certificate or you adopted the child on your own).
```

### P03-02

- Title line: Get a passport for your child — Overview
- Address: https://www.gov.uk/get-a-child-passport
- Words: 209

```text
## How long it takes
Check how long it will take to get a passport before you apply.
If you need a passport urgently, you can find out more about the Online Premium or 1 week Fast Track services.
Do not book travel until you have a valid passport.
## What you should apply for
Situation | Action
Your child is under 16 and has never had a British passport | Apply for a first child passport
Your child is under 16 and has a British passport | Renew your child’s passport
Your child is under 16 and their British passport has been lost or stolen | Apply to replace a lost or stolen passport
Your child is under 16 and their British passport is damaged | Apply to replace a damaged passport
Your child is under 16 and has a British passport but some of their details have changed | Apply for a new passport
Your child is over 16 (or will be in 3 weeks) and had a British child passport | Follow the process for renewing or replacing an adult passport
Your child is over 16 (or will be in 3 weeks) and has never had a British passport | Apply for a first adult passport
```

### P03-03

- Title line: Get a passport for your child — Apply for a first child passport
- Address: https://www.gov.uk/get-a-child-passport/first-child-passport
- Words: 157

```text
If your child has never had a British passport you must apply for a first child passport.
Your child must have British nationality to be eligible for a British passport.
## Apply online
It costs £66.50.
To apply online you’ll need:
- a digital photo of your child (or a device that takes digital photos)
- supporting documents
- a credit or debit card
## Start application
Apply and pay for the passport online.
Start now
This service is also available in Welsh (Cymraeg).
## Ask someone to confirm your child’s identity
After you’ve paid and submitted the application, you’ll need to ask someone to confirm your child’s identity.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your child’s identity online - they do not need to sign a printed photo.
Find out who can confirm your child’s identity and what they need to do.
```

### P03-04

- Title line: Get a passport for your child — Apply for a first child passport
- Address: https://www.gov.uk/get-a-child-passport/first-child-passport
- Words: 149

```text
## Apply by post
It costs £80.
You can apply by post by either:
- getting a paper form from a Post Office that offers the Passport Check and Send service
- contacting the Passport Adviceline to get a form posted to you
Fill in sections 1, 2, 3, 4, 5 and 9 of the form. Your child needs to sign section 6 if they’re 12 or over. You need to get someone else, known as your ‘countersignatory’, to fill in section 10 and certify your child’s photo.
Read the booklet that comes with the form if you need help with your application.
To send in your application, you can either:
- post your form, photos and documents using the pre-printed envelope that comes with the form
- take your form, photos and documents to the Post Office if you want to use the Passport Check and Send service
```

### P03-05

- Title line: Get a passport for your child — Apply for a first child passport
- Address: https://www.gov.uk/get-a-child-passport/first-child-passport
- Words: 142

```text
## Signing the application
Someone with parental responsibility must sign the form.
If your child is 12 to 15 they need to sign the form too.
## Supporting documents
You must send original documents or official copies of certificates. Photocopies are not accepted, even ‘certified copies’.
If your documents are not in English or Welsh, you’ll need to send certified translations as well as the originals.
You cannot send laminated documents.
## If the name on the passport does not match what’s on the birth certificate
You must send:
- a signed and dated letter from everyone with parental responsibility confirming the name change and that they agree to the child getting a new passport
- a deed poll
- at least one piece of evidence that shows the new name being used, for example NHS records, child benefits or school records
```

### P03-06

- Title line: Get a passport for your child — Apply for a first child passport
- Address: https://www.gov.uk/get-a-child-passport/first-child-passport
- Words: 125

```text
## What documents to provide if you apply online
If you apply online, you’ll be told what documents you need to provide.
## What documents to send if you apply by post
If you apply by post, you must send:
- 2 new photos of your child
- the child’s full birth or adoption certificate (the one with parent’s details on it)
- proof that your child has British nationality (for example a British registration certificate, parent’s passport details or parent’s birth certificates)
- any valid passports from a different country belonging to the child
- any court orders relating to the child (for example, that describe parental responsibility or residency arrangements)
Read the guidance notes to find out which documents you need to send.
```

### P03-07

- Title line: Get a passport for your child — Apply for a first child passport
- Address: https://www.gov.uk/get-a-child-passport/first-child-passport
- Words: 109

```text
## Choose how you want your documents sent back
Your documents will be sent back to you by normal post, but you can pay an extra £5 to get them sent by secure delivery. Choose this service on your application if you want to use it.
## Getting your passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
You can track your passport application.
```

### P03-08

- Title line: Get a passport for your child — Renew a child passport
- Address: https://www.gov.uk/get-a-child-passport/renew-a-child-passport
- Words: 149

```text
You can apply to renew a child passport online or by post.
If your child’s passport has expired, you must renew it before they can travel.
Do not book travel until you have a valid passport - the new passport will not have the same number as the old one.
If your child’s name or other personal details have changed, you cannot renew their passport. You must apply for a new passport instead.
## Renewing a passport before it expires
How much time your child needs left on their passport depends on the country they’re visiting. Check the entry requirements of the country they’re travelling to.
Time left on your child’s old passport will not be added to their new one.
If your child’s passport is burgundy or has ‘European Union’ on the cover, they can still use it as long as it has enough time left on it.
```

### P03-09

- Title line: Get a passport for your child — Renew a child passport
- Address: https://www.gov.uk/get-a-child-passport/renew-a-child-passport
- Words: 115

```text
## Supporting documents
To renew your child’s passport you’ll need:
- your child’s old passport
- any valid passports from a different country your child has - send either a colour photocopy of each page (including blank ones) or the physical passport
- any court orders relating to the child (for example, that describe parental responsibility or residency arrangements)
You’ll also need either digital or printed photos of your child.
## Renew online
It costs £66.50. You can pay with a credit or debit card.
You’ll need:
- a digital photo of your child (or a device that takes digital photos)
- the supporting documents
Renew online
This service is also available in Welsh (Cymraeg).
```

### P03-10

- Title line: Get a passport for your child — Renew a child passport
- Address: https://www.gov.uk/get-a-child-passport/renew-a-child-passport
- Words: 243

```text
## Ask someone to confirm your child’s identity
If your child is under 12, you’ll need to ask someone to confirm their identity after you’ve submitted the application.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your child’s identity online - they do not need to sign a printed photo.
Find out who can confirm your child’s identity and what they need to do.
## Renew by post
It costs £80.
You need to fill in a paper application form. You can get a paper form by either:
- going to a Post Office that has a Passport Check and Send service
- calling the Passport Adviceline
Fill in sections 1, 2, 3, 4, and 9 of the form. Your child needs to sign section 6 if they’re 12 or over.
If your child is under 12 or cannot be recognised from their old passport photo you’ll need to get someone else, known as a ‘countersignatory’, to:
- fill in section 10
- countersign the form and certify the child’s photo
Read the booklet that comes with the form if you need help with your application.
To send your application you can either:
- post your form, photos and documents using the pre-printed envelope that comes with the form
- take your form, photos and documents to the Post Office if you want to use the Passport Check and Send service
```

### P03-11

- Title line: Get a passport for your child — Renew a child passport
- Address: https://www.gov.uk/get-a-child-passport/renew-a-child-passport
- Words: 119

```text
## Signing the application
Someone with parental responsibility must sign the form.
If your child is 12 to 15 they need to sign the form too.
## Countersigning the application
If your child is under 12, you’ll need to get their application and one of their photos countersigned.
If your child is 12 or over, you only need to do this if they cannot be recognised from the photo in their current passport.
## Choose how you want your documents sent back
Your documents will be sent back to you by normal post, but you can pay an extra £5 to get them sent by secure delivery. Choose this service on your application if you want to use it.
```

### P03-12

- Title line: Get a passport for your child — Renew a child passport
- Address: https://www.gov.uk/get-a-child-passport/renew-a-child-passport
- Words: 63

```text
## Getting your passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
You can track your passport application.
```

### P03-13

- Title line: Get a passport for your child — Replace a lost or stolen child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-lost-stolen-or-damaged-child-passport
- Words: 141

```text
If your child’s passport has been lost or stolen, you can apply for a replacement.
You must cancel a lost or stolen passport as soon as possible. This will reduce the risk of anyone else using it.
## Supporting documents
To replace your child’s passport, you’ll need:
- any valid passports from a different country your child might have
- any court orders relating to the child (for example, that describe parental responsibility or residency arrangements)
You’ll also need either digital or printed photos of your child.
## Apply online
You can apply for a replacement child passport online.
It costs £66.50. You can pay with a credit or debit card.
You’ll need:
- a digital photo of your child (or a device that takes digital photos)
- any supporting documents
Apply online
This service is also available in Welsh (Cymraeg).
```

### P03-14

- Title line: Get a passport for your child — Replace a lost or stolen child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-lost-stolen-or-damaged-child-passport
- Words: 196

```text
## Ask someone to confirm your child’s identity
You’ll need to ask someone to confirm your child’s identity.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your child’s identity online - they do not need to sign a printed photo.
Find out who can confirm your child’s identity and what they need to do.
## Apply by post
It costs £80.
You can apply by post by either:
- getting a paper form from a Post Office that offers the Passport Check and Send service
- contacting the Passport Adviceline to get a form posted to you
Fill in sections 1, 2, 3, 4, 9 and 10 of the form. Your child needs to sign section 6 if they’re 12 or over.
You’ll need 2 new printed photos of your child. Follow the rules for printed passport photos.
To send in your application, you can either:
- post your form, photos and documents using the pre-printed envelope that comes with the form
- take your form, photos and documents to the Post Office if you want to use the Passport Check and Send service
```

### P03-15

- Title line: Get a passport for your child — Replace a lost or stolen child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-lost-stolen-or-damaged-child-passport
- Words: 104

```text
## Signing the application
Someone with parental responsibility must sign the form.
If your child is 12 to 15 they need to sign the form too.
## Countersigning the application
You must get the application form and one of your child’s photos countersigned.
Read the booklet that comes with the form if you need help with your application.
## Choose how you want your documents sent back
Your documents will be sent back to you by normal post, but you can pay an extra £5 to get them sent by secure delivery. Choose this service on your application if you want to use it.
```

### P03-16

- Title line: Get a passport for your child — Replace a lost or stolen child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-lost-stolen-or-damaged-child-passport
- Words: 63

```text
## Getting your passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
You can track your passport application.
```

### P03-17

- Title line: Get a passport for your child — Replace a damaged child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-damaged-child-passport
- Words: 140

```text
If your child’s passport is damaged, you’ll need to apply for a replacement.
You can apply online or by post.
## Supporting documents
You must send all of the following with your application:
- the damaged passport
- a letter from someone with parental responsibility explaining how the damage happened (if you apply by post)
- any valid passports from a different country your child might have
- any court orders relating to the child (for example, that describe parental responsibility or residency arrangements)
You’ll also need either digital or printed photos of your child.
## Apply online
It costs £66.50. You can pay with a credit or debit card.
You’ll need:
- a digital photo of your child (or a device that takes digital photos)
- the supporting documents
Apply online
This service is also available in Welsh (Cymraeg).
```

### P03-18

- Title line: Get a passport for your child — Replace a damaged child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-damaged-child-passport
- Words: 186

```text
## Ask someone to confirm your child’s identity
If your child is under 12, you’ll need to ask someone to confirm your child’s identity.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your child’s identity online - they do not need to sign a printed photo.
Find out who can confirm your child’s identity and what they need to do.
## Apply by post
It costs £80.
You can apply by post by either:
- getting a paper form from a Post Office that offers the Passport Check and Send service
- contacting the Passport Adviceline to get a form posted to you
Fill in sections 1, 2, 3, 4, 9 and 10 of the form. Your child needs to sign section 6 if they’re 12 or over.
To send in your application, you can either:
- post your form, photos and documents using the pre-printed envelope that comes with the form
- take your form, photos and documents to the Post Office if you want to use the Passport Check and Send service
```

### P03-19

- Title line: Get a passport for your child — Replace a damaged child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-damaged-child-passport
- Words: 104

```text
## Signing the application
Someone with parental responsibility must sign the form.
If your child is 12 to 15 they need to sign the form too.
## Countersigning the application
You must get the application form and one of your child’s photos countersigned.
Read the booklet that comes with the form if you need help with your application.
## Choose how you want your documents sent back
Your documents will be sent back to you by normal post, but you can pay an extra £5 to get them sent by secure delivery. Choose this service on your application if you want to use it.
```

### P03-20

- Title line: Get a passport for your child — Replace a damaged child passport
- Address: https://www.gov.uk/get-a-child-passport/replace-a-damaged-child-passport
- Words: 63

```text
## Getting your passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
You can track your passport application.
```

### P03-21

- Title line: Get a passport for your child — Change the name or personal details on a child passport
- Address: https://www.gov.uk/get-a-child-passport/change-name-or-personal-details-on-a-child-passport
- Words: 106

```text
Your child will need to get a new passport if they’ve changed their name.
Fill in the passport application with the name that you want printed on the passport.
Contact the Passport Adviceline if you’re changing any other personal details on a child passport. This could include date of birth, place of birth or national status.
## Apply online
You can apply for a new child passport online.
It costs £66.50.
You’ll need a digital photo of your child (or a device that takes digital photos).
You’ll be told where to send your supporting documents when you apply.
This service is also available in Welsh (Cymraeg).
```

### P03-22

- Title line: Get a passport for your child — Change the name or personal details on a child passport
- Address: https://www.gov.uk/get-a-child-passport/change-name-or-personal-details-on-a-child-passport
- Words: 240

```text
## Ask someone to confirm your child’s identity
If your child is under 12, you’ll need to ask someone to confirm their identity after you’ve submitted the application.
Let the person know that they’ll receive an email from HM Passport Office telling them what to do. They’ll confirm your child’s identity online - they do not need to sign a printed photo.
Find out who can confirm your child’s identity and what they need to do.
## Apply by post
It costs £80.
You can apply by post by either:
- getting a paper form from a Post Office that offers the Passport Check and Send service
- contacting the Passport Adviceline to get a form posted to you
Fill in sections 1, 2, 3, 4 and 9 of the form. Your child needs to sign section 6 if they’re 12 or over.
If your child is 11 or under or cannot be recognised from their old passport photo you’ll need to get someone else, known as a ‘countersignatory’, to fill in section 10 and certify your child’s photo.
Read the booklet that comes with the form if you need help with your application.
To send in your application, you can either:
- post your form, photos and documents using the pre-printed envelope that comes with the form
- take your form, photos and documents to the Post Office if you want to use the Passport Check and Send service
```

### P03-23

- Title line: Get a passport for your child — Change the name or personal details on a child passport
- Address: https://www.gov.uk/get-a-child-passport/change-name-or-personal-details-on-a-child-passport
- Words: 136

```text
## Signing the application
Someone with parental responsibility must sign the form.
If your child is 12 to 15 they need to sign the form too.
## Supporting documents
You must send:
- the old passport
- a deed poll or similar document about the name change
- at least one piece of evidence that shows the new name being used, for example NHS records, child benefits or school records
- written consent from everyone with parental responsibility
- 2 new photos of your child if you apply by post
## Choose how you want your documents sent back
Your documents will be sent back to you by normal post, but you can pay an extra £5 to get them sent by secure delivery. Choose this service on your application if you want to use it.
```

### P03-24

- Title line: Get a passport for your child — Change the name or personal details on a child passport
- Address: https://www.gov.uk/get-a-child-passport/change-name-or-personal-details-on-a-child-passport
- Words: 63

```text
## Getting your passport
Your new passport will be sent to you by courier or Royal Mail. They’ll either:
- post it through your letterbox
- hand it to you if you’re home
- leave a card or post you a letter saying how you can get it (it will not say the package is your passport)
You can track your passport application.
```

### P03-25

- Title line: Get a passport for your child — Adopted or fostered children
- Address: https://www.gov.uk/get-a-child-passport/adopted-fostered-children
- Words: 148

```text
## If your child was adopted in the UK
Your child can get a British passport if either adoptive parent is British and was usually living in the UK (‘habitually resident’) when you adopted your child.
You must send your child’s adoption certificate showing the British parent’s details.
You must also send one of the following:
- the British passport details for either parent
- a UK birth certificate for either parent
- a Home Office certificate of registration or naturalisation for either parent
## If you’re sending a parent’s British passport details
You must use details from a parent’s passport that was valid on the day your child was born. It can be current or expired.
You only need to send the:
- passport number
- the full name used on the passport
- the parent’s date of birth
You do not need to post the passport.
```

### P03-26

- Title line: Get a passport for your child — Adopted or fostered children
- Address: https://www.gov.uk/get-a-child-passport/adopted-fostered-children
- Words: 165

```text
## If your child was adopted overseas
## Adopted before 1 June 2003
Your child does not automatically qualify for a British passport - even if one of the parents is a British citizen.
The adoption may be recognised for parental responsibility purposes, but not for nationality purposes, depending on the country the adoption took place in.
## Adopted on or after 1 June 2003
Your child can get a British passport if either parent is British and the British parent was usually living (‘habitually resident’) in the UK when the child was adopted.
Only adoptions conducted under the Hague Convention are recognised for nationality purposes. You must send the child’s full Hague Convention adoption certificate showing the parents’ details.
You must also send evidence of the British parent’s nationality status, such as a British passport issued before the date of adoption - put the passport number on your application.
If you do not have a British passport, there are other documents you can send.
```

### P03-27

- Title line: Get a passport for your child — Adopted or fostered children
- Address: https://www.gov.uk/get-a-child-passport/adopted-fostered-children
- Words: 53

```text
## Foster children and children in care
You must contact the Passport Adviceline if you want a passport for a child who’s in care. This includes a child you’re fostering.
## Get help
Contact the Passport Adviceline if you are not sure what documents you need or if your circumstances are more complicated.
```

### P03-28

- Title line: Get a passport for your child — Surrogacy and sperm donation
- Address: https://www.gov.uk/get-a-child-passport/surrogacy-and-sperm-donation
- Words: 161

```text
## Children born through surrogacy
As well as your other documents, you need to send:
- a letter giving details of your surrogacy arrangement
- evidence of your surrogacy treatment, such as a letter from the clinic where it took place
- proof that your child has a claim to British nationality
- proof of your identity (for example, your passport or birth certificate)
- proof of your marriage or civil partnership (if this is relevant to your application)
If you’ve been granted a parental order, you also need to send:
- the parental order (if you have it)
- your child’s birth certificate, issued after the parental order was granted
If you’ve not been granted a parental order and your child was born in the UK you can send their full UK birth certificate instead.
If you’ve not been granted a parental order and your child was born outside the UK, there are special rules about applying for a passport.
```

### P03-29

- Title line: Get a passport for your child — Surrogacy and sperm donation
- Address: https://www.gov.uk/get-a-child-passport/surrogacy-and-sperm-donation
- Words: 72

```text
## Sperm donation
If your child was conceived through sperm donation and born in the UK, you need to send their birth certificate when you apply. You do not need to say they were conceived through sperm donation.
There are different rules if they were born in another country.
## Get help
Contact the Passport Adviceline if you are not sure what documents you need or if your circumstances are more complicated.
```

### P04-01

- Title line: Change your name or personal details on your passport — How it works
- Address: https://www.gov.uk/changing-passport-information
- Words: 171

```text
You’ll need to get a new passport to travel abroad or prove your identity if you change any of the following:
- your name
- your gender
- your appearance, if you cannot be recognised from your passport photo any more (for example, you’ve had plastic surgery)
The name on your passport must match the one you use when you book your travel.
You’ll be sent a new 10 year passport. Time left on your old passport will not be added to your new one.
## When you do not need a new passport
You do not need to get a new passport if you:
- change your address or contact details
- get a new job
- change your appearance slightly - for example, dye your hair or grow a beard
- change your marital status (divorce, marry or form a civil partnership) but keep your name
- change your title, for example, doctor or professor
- become a national of another country as well as the UK
- emigrate
```

### P04-02

- Title line: Change your name or personal details on your passport — How it works
- Address: https://www.gov.uk/changing-passport-information
- Words: 120

```text
## How long it takes
Check how long it will take to get a passport before you apply.
If you need a passport urgently, you can find out more about the Online Premium or 1 week Fast Track services.
Do not book travel until you have a valid passport - your new passport will not have the same number as your old one.
## If you have a non-British passport
If you have dual citizenship (‘dual nationality’) and have a non-British passport, the name and gender on your non-British passport must match the name and gender you want on your British passport.
If they’re different, change the details on your non-British passport before you apply for a new British passport.
```

### P04-03

- Title line: Change your name or personal details on your passport — How it works
- Address: https://www.gov.uk/changing-passport-information
- Words: 146

```text
## Apply online
You can apply for a new passport online. It costs £102.
Start now
This service is also available in Welsh (Cymraeg).
## Apply using a paper application form
You can get a paper application form by either:
- going to a Post Office that has a Check and Send service
- calling the Passport Adviceline
It costs £115.50.
Fill in and sign your passport application using the name that you want to see printed on your passport.
## Countersignatures
You must get a countersignature if your appearance has changed and you cannot be recognised from your existing passport.
You do not need a countersignature if you’re changing your name or adding a title.
## Unexpired visas
Unexpired visas in your old passport may become invalid if you change your name. Check with the embassy or consulate of the country that issued the visa.
```

### P04-04

- Title line: Change your name or personal details on your passport — Marriage or civil partnership change
- Address: https://www.gov.uk/changing-passport-information/name-marriage-and-civil-partnership
- Words: 157

```text
You can get a new passport in your new name either before or after the ceremony.
The name on your passport must match the one you use when you book your travel.
## Get a new passport after the ceremony
Send your marriage or civil partnership certificate when you apply for a passport in your new name - this includes double-barrelled names.
## Get a new passport before the ceremony
You can apply for a passport in your new name up to 3 months before your marriage or civil partnership ceremony.
Your old passport will be cancelled. Your new passport is ‘post-dated’ - you cannot use it before the ceremony.
Some countries will not issue visas for post-dated passports - check with the country’s embassy or consulate.
You must send a ‘passports for newly weds and civil partners’ form with your documents. It must be signed by the religious minister or registrar who will conduct the ceremony.
```

### P04-05

- Title line: Change your name or personal details on your passport — Divorce or returning to a previous surname
- Address: https://www.gov.uk/changing-passport-information/divorce-or-returning-to-a-previous-surname
- Words: 92

```text
When you apply, you also need to send:
- your birth certificate
- a statement signed by you saying you’ve gone back to a previous surname (for example your maiden name) ‘for all purposes’ - that is, you will not use your married or civil partnership name at all
- a document that shows you’re using your new name (for example a payslip, or a letter from your local council)
- a marriage or civil partnership certificate showing both names - if you do not have it you can order a copy
```

### P04-06

- Title line: Change your name or personal details on your passport — Gender change
- Address: https://www.gov.uk/changing-passport-information/gender
- Words: 116

```text
Send one of the following when you apply for a passport:
- a Gender Recognition Certificate
- a new birth or adoption certificate showing your acquired gender
- a letter from your doctor or medical consultant confirming your change of gender is likely to be permanent
If you’re sending a letter from your doctor or medical consultant and you’re changing your name, you’ll also need to supply both of the following:
- evidence of your change of name (such as a deed poll)
- evidence that you’re using your new name (for example a payslip, or a letter from your local council)
Read the information about passports for transgender and transsexual people if you need help.
```

### P04-07

- Title line: Change your name or personal details on your passport — Titles and small changes to forenames
- Address: https://www.gov.uk/changing-passport-information/name-divorce-deed-poll-forenames-title
- Words: 147

```text
You can:
- change the spelling of your name slightly - for example, Jane to Jayne
- change the order of your forenames
- remove middle names
Send 2 documents that show you’re using your new name. These can include a:
- letter from a local council or government department
- driving licence
- bank statement
- baptism or confirmation certificate
## Titles you can use on your passport
You can include:
- professional titles - for example, doctor, judge, minister of religion, professor, QC, or JP if you’re a magistrate
- honours or military decorations
Put the details in the ‘other title’ box of your application and send evidence of your title.
Your title will be on the ‘observations’ page of your passport - it will not be part of your name, except if it’s a title of nobility, for example knight, dame or a lord.
```

### P04-08

- Title line: Change your name or personal details on your passport — Other name changes
- Address: https://www.gov.uk/changing-passport-information/names-dont-match-official-documents
- Words: 57

```text
You can change your name on your passport with one of the following documents:
- a deed poll
- a statutory declaration
- an affidavit
Send it with both:
- proof of any previous name changes you’ve made
- evidence that you’re using your new name (for example a payslip or a letter from your local council)
```

### P05-01

- Title line: Countersigning passport applications and photos — When you must get a signature and who can sign
- Address: https://www.gov.uk/countersigning-passport-applications
- Words: 166

```text
Some paper passport applications and photos must be signed by someone else (the ‘countersignatory’) to prove the identity of the person applying.
You must get your paper form and one of your 2 print photos signed if you’re applying for a:
- first adult passport
- first child passport
- replacement for a lost, stolen or damaged passport
- renewal of a passport for a child aged 11 or under
- renewal of a passport if your appearance has changed and you cannot be recognised from your existing passport
## Who can sign your form and photo
Your countersignatory must:
- have known you (or the adult who signed the form if the passport is for a child under 16) for at least 2 years
- be able to identify you, for example they’re a friend, neighbour or colleague (not just someone who knows you professionally)
- be ‘a person of good standing in their community’ or work in (or be retired from) a recognised profession
```

### P05-02

- Title line: Countersigning passport applications and photos — When you must get a signature and who can sign
- Address: https://www.gov.uk/countersigning-passport-applications
- Words: 125

```text
## Who cannot be your countersignatory
You cannot ask someone to countersign your passport if you’re:
- related to them by birth or marriage
- in a relationship with or live at the same address as them
## If you’re applying in the UK
Your countersignatory must:
- live in the UK
- have a current British or Irish passport
## If you’re applying outside the UK
Your countersignatory must have a current British, Irish or other EU, US or Commonwealth passport.
If they have a US, Commonwealth, or non-British or non-Irish EU passport, you must include with your application a colour photocopy of the page with their photograph on it.
Your application will be processed faster if they have a British or Irish passport.
```

### P05-03

- Title line: Countersigning passport applications and photos — When you must get a signature and who can sign
- Address: https://www.gov.uk/countersigning-passport-applications
- Words: 172

```text
## What the countersignatory must do with your form
After you’ve filled in the form, your countersignatory must check the details are correct and sign it.
By signing it they are confirming that:
- they’ve known you for more than 2 years
- you’re who you claim to be
- as far as they know, all the information you’ve put on the form is true
Your countersignatory must put their passport number on the form.
## What your countersignatory must write on your photo
Your countersignatory should write the following on the back of one photo:
‘I certify that this is a true likeness of [title and full name of adult or child who is getting the passport].’
They must add their signature and the date under the statement.
You do not have to sign or date the photos yourself.
## What the countersignatory can expect
Your countersignatory may be contacted by HM Passport Office for more information. Your application may be delayed if they’re not available, for example they’re on holiday.
```

### P05-04

- Title line: Countersigning passport applications and photos — Accepted occupations for countersignatories
- Address: https://www.gov.uk/countersigning-passport-applications/accepted-occupations-for-countersignatories
- Words: 243

```text
Your countersignatory must either:
- work in (or be retired from) a recognised profession
- be ‘a person of good standing in their community’
## Recognised professions
Examples of recognised professions include:
- accountant
- airline pilot
- articled clerk of a limited company
- assurance agent of recognised company
- bank or building society official
- barrister
- chairman or director of a limited company
- chiropodist
- commissioner for oaths
- councillor, for example local or county
- civil servant (permanent)
- dentist
- director, manager or personnel officer of a VAT-registered company
- engineer with professional qualifications
- financial services intermediary, for example a stockbroker or insurance broker
- fire service official
- funeral director
- insurance agent (full time) of a recognised company
- journalist
- Justice of the Peace
- legal secretary (fellow or associate member of the Institute of Legal Secretaries and PAs)
- licensee of a public house
- local government officer
- manager or personnel officer of a limited company
- member, associate or fellow of a professional body
- Member of Parliament
- Merchant Navy officer
- minister of a recognised religion (including Christian Science)
- nurse (RGN or RMN)
- officer of the armed services
- optician
- paralegal (certified paralegal, qualified paralegal or associate member of the Institute of Paralegals)
- person with honours, for example an OBE or MBE
- pharmacist
- photographer (professional)
- police officer
- Post Office official
```

### P05-05

- Title line: Countersigning passport applications and photos — Accepted occupations for countersignatories
- Address: https://www.gov.uk/countersigning-passport-applications/accepted-occupations-for-countersignatories
- Words: 136

```text
- president or secretary of a recognised organisation
- Salvation Army officer
- social worker
- solicitor
- surveyor
- teacher or lecturer
- trade union officer
- travel agent (qualified)
- valuer or auctioneer (fellow or associate members of the incorporated society)
- Warrant Officers and Chief Petty Officers
## Professions that are not accepted
Your countersignatory cannot:
- work for HM Passport Office
- be a doctor, unless they state that they know you well (for example they’re a good friend) and that they recognise you easily from your photo
You’ll be asked to find someone else if your countersignatory does not meet the requirements.
It’s a criminal offence to make a false declaration on a passport application.
## If you’re not sure who to ask to be your countersignatory
Call the Passport Adviceline.
```

### P06-01

- Title line: Confirm someone’s identity online for a passport application — Who can confirm someone’s identity
- Address: https://www.gov.uk/confirm-identity-online-for-passport-application
- Words: 249

```text
You’ll get an email from HM Passport Office if someone applying for a passport has asked you to confirm their identity.
You need to follow a different process if you’ve been asked to sign printed photos (called ‘countersigning’).
You can only confirm someone’s identity if you:
- are 18 or over
- live in the UK
- have a current UK or Irish passport
- have known the person applying for at least 2 years (this is the adult making the application if the passport is for a child under 16)
- know the person applying as a friend, neighbour or colleague (not just someone who knows you professionally)
You must work in (or be retired from) a ‘recognised profession’. For example:
- accountant
- airline pilot
- articled clerk of a limited company
- assurance agent of recognised company
- bank or building society official
- barrister
- chairman or director of a limited company
- chiropodist
- commissioner for oaths
- councillor, for example local or county
- civil servant (permanent)
- dentist
- director, manager or personnel officer of a VAT-registered company
- engineer with professional qualifications
- financial services intermediary, for example a stockbroker or insurance broker
- fire service official
- funeral director
- insurance agent (full time) of a recognised company
- journalist
- Justice of the Peace
- legal secretary (fellow or associate member of the Institute of Legal Secretaries and PAs)
- licensee of a public house
- local government officer
```

### P06-02

- Title line: Confirm someone’s identity online for a passport application — Who can confirm someone’s identity
- Address: https://www.gov.uk/confirm-identity-online-for-passport-application
- Words: 134

```text
- manager or personnel officer of a limited company
- member, associate or fellow of a professional body
- Member of Parliament
- Merchant Navy officer
- minister of a recognised religion (including Christian Science)
- nurse (RGN or RMN)
- officer of the armed services
- optician
- paralegal (certified paralegal, qualified paralegal or associate member of the Institute of Paralegals)
- person with honours, for example an OBE or MBE
- pharmacist
- photographer (professional)
- police officer
- Post Office official
- president or secretary of a recognised organisation
- Salvation Army officer
- social worker
- solicitor
- surveyor
- teacher or lecturer
- trade union officer
- travel agent (qualified)
- valuer or auctioneer (fellow or associate members of the incorporated society)
- Warrant Officers and Chief Petty Officers
```

### P06-03

- Title line: Confirm someone’s identity online for a passport application — Who can confirm someone’s identity
- Address: https://www.gov.uk/confirm-identity-online-for-passport-application
- Words: 74

```text
## Who cannot confirm someone’s identity
You cannot confirm someone’s identity if:
- you’re related by birth or marriage
- you’re in a relationship with them or live together
- you work for HM Passport Office
- you work for UK Visas and Immigration (UKVI) on British citizenship or right of abode applications
- you’re a doctor - unless you know the person who has asked you well (for example, you’re a good friend)
```

### P06-04

- Title line: Confirm someone’s identity online for a passport application — How to confirm someone’s identity
- Address: https://www.gov.uk/confirm-identity-online-for-passport-application/how-to-confirm-someones-identity
- Words: 153

```text
You’ll get an email from HM Passport Office if someone has asked you to confirm their identity.
You should confirm their identity as soon as possible after receiving the email. The applicant cannot get their passport until their identity has been confirmed.
## What you’ll need
You’ll need:
- the reference number from the email you received
- your passport details
You’ll need to know:
- the date of birth and address of the person applying for a passport
- where the child was born and their parent’s names and years of birth (if you’re confirming a child’s identity)
## What to do
Follow the instructions in the email. You’ll be asked to confirm some basic information about the person who nominated you (for example their address).
You’ll also be shown a photo and asked to confirm if that’s the person the passport is for.
It should take about 10 minutes.
Start now
```

### P07-01

- Title line: Get a passport photo — Digital photos
- Address: https://www.gov.uk/photos-for-passports
- Words: 122

```text
You need a digital photo to apply for a passport online.
You must get a new photo when you get a new passport, even if your appearance has not changed.
Your photo must have been taken in the last month.
Your application will be delayed if your photos do not meet the rules.
You can get help with your passport photos if you’re disabled.
## How to get a digital photo
You can get a digital photo either:
- from a photo booth or shop before applying for your passport
- by taking one using your own device during your passport application
Photos from a booth or shop are more likely to be approved than a photo taken using your own device.
```

### P07-02

- Title line: Get a passport photo — Digital photos
- Address: https://www.gov.uk/photos-for-passports
- Words: 128

```text
## Get a photo with a code from a photo booth or shop
Before starting your application, get a digital passport photo from a photo booth or shop. Choose the option to get a code with your photos.
You’ll be asked to enter the photo code during your passport application and your digital photo will be added to your application.
## Take a photo using your own device
You’ll need someone to help you take a photo during your application.
## Rules for digital photos
## The quality of your digital photo
Your photo must be:
- clear and in focus
- in colour
- unaltered by computer software
- at least 600 pixels wide and 750 pixels tall
- at least 50KB and no more than 10MB
```

### P07-03

- Title line: Get a passport photo — Digital photos
- Address: https://www.gov.uk/photos-for-passports
- Words: 183

```text
## What your digital photo must show
The digital photo must:
- contain no other objects or people
- be taken against a plain light-coloured background
- be in clear contrast to the background
- not have ‘red eye’
If you’re using a photo taken on your own device, include your head, shoulders and upper body. Do not crop your photo - it will be done for you.
In your photo you must:
- be facing forwards and looking straight at the camera
- have a plain expression and your mouth closed
- have your eyes open and visible
- not have hair in front of your eyes
- not have a head covering (unless it’s for religious or medical reasons)
- not have anything covering your face
- not have any shadows on your face or behind you
Do not wear glasses in your photo unless you have to do so. If you must wear glasses, they cannot be sunglasses or tinted glasses, and you must make sure your eyes are not covered by the frames or any glare, reflection or shadow.
```

### P07-04

- Title line: Get a passport photo — Digital photos
- Address: https://www.gov.uk/photos-for-passports
- Words: 86

```text
## Photos of babies and children
Children must be on their own in the picture. Babies must not be holding toys or using dummies.
Children under 6 do not have to be looking directly at the camera or have a plain expression.
Children under one do not have to have their eyes open. You can support their head with your hand, but your hand must not be visible in the photo.
Children under one should lie on a plain light-coloured sheet. Take the photo from above.
```

### P07-05

- Title line: Get a passport photo — Printed photos
- Address: https://www.gov.uk/photos-for-passports/photo-requirements
- Words: 148

```text
You need 2 identical printed photos if you are applying for a passport using a paper form.
You need digital photos to apply for a passport online.
You must get a new photo when you get a new passport, even if your appearance has not changed.
Your photo must have been taken in the last month.
Your application will be delayed if your photos do not meet the rules.
You can get help with your passport photos if you’re disabled.
## The size of your printed photos
You need to provide 2 identical photos.
They must:
- measure 45 millimetres (mm) high by 35mm wide (the standard size used in photo booths in the UK)
- not be a cut down version of a larger picture
If you use a photo booth outside the UK, check it can give you photos that measure 45mm high by 35mm wide.
```

### P07-06

- Title line: Get a passport photo — Printed photos
- Address: https://www.gov.uk/photos-for-passports/photo-requirements
- Words: 207

```text
## The size of your image
The image of you - from the crown of your head to your chin - must be between 29mm and 34mm high.
## The quality of your printed photos
Your photos must be:
- printed to a professional standard
- clear and in focus
- in colour on plain white photographic paper with no border
- without any creases or tears
- unmarked on both sides (unless a photo needs to be countersigned)
- unaltered by computer software
## What your printed photos must show
Your photos must:
- be a close-up of your full head and upper shoulders
- contain no other objects or people
- be taken against a plain cream or light grey background
- be in clear contrast to the background
- not have ‘red eye’
In your photo, you must:
- be facing forwards and looking straight at the camera
- have a plain expression and your mouth closed
- have your eyes open and visible
- not have hair in front of your eyes
- not have a head covering (unless it’s for religious or medical reasons)
- not have anything covering your face
- not have any shadows on your face or behind you
```

### P07-07

- Title line: Get a passport photo — Printed photos
- Address: https://www.gov.uk/photos-for-passports/photo-requirements
- Words: 142

```text
Do not wear glasses in your photo unless you have to do so. If you must wear glasses, they cannot be sunglasses or tinted glasses, and you must make sure your eyes are not covered by the frames or any glare, reflection or shadow.
## Photos of babies and children
Children must be on their own in the picture. Babies must not be holding toys or using dummies.
Children under 6 do not have to be looking directly at the camera or have a plain expression.
Children under one do not have to have their eyes open. You can support their head with your hand, but your hand must not be visible in the photo.
## Posting your photos
When sending your application, your photos must be:
- separated from each other
- left loose and not attached to your application form
```

### P08-01

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 163

```text
## Before you apply for a passport
## Ways to apply for a passport
Please don’t book travel until you’ve received your new passport, as we can’t accept responsibility for any travel that you book. To avoid delays, we’ll need a fully completed form, 2 suitable photos, the right documents and fee.
## Online
Visit www.gov.uk/apply-renew-passport. It’s cheaper and easier to apply online. We’ll tell you what details you need to complete and what documents you need to send us. You don’t need to read these guidance notes.
## Post Office Digital Check & Send Service
Visit: www.gov.uk/how-the-post-office-check-and-send-service-works (selected branches only and additional fee applies, see passport fee section). They will take your photo, fill in the application online and submit it for you. They’ll send your old passport (if you have one) or documents to HM Passport Office by Royal Mail Special Delivery (this is included in the additional fee, which is charged by the Post Office). For more information visit: www.postoffice.co.uk
```

### P08-02

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 101

```text
## Post Office Paper Check & Send Service
Visit www.gov.uk/how-the-post-office-check-and-send-service-works (additional fee applies, see passport fee section). The Post Office will check your application form, your supporting documents, 2 photos, and your fee. The Post Office will then send us your application by Royal Mail Special Delivery Guaranteed (this is included in the additional fee, which is charged by the Post Office). For more information visit: www.postoffice.co.uk
## Post
Use the envelope that came with your pack to send us your fully completed application form, supporting documents, 2 photos, and your fee. You must attach the correct postage to your envelope.
```

### P08-03

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 134

```text
## By appointment to get a passport quickly
Visit www.gov.uk/get-a-passport-urgently. You may be able to get a passport using the 1-day Premium service (usually within 4 hours, although this could be the next day if the office is due to close) or 1-week Fast Track service. You will need to book and pay for an appointment online and go to a passport office with a fully completed application form, 2 photos and the right supporting documents. Alternatively you might be able to renew your passport urgently online.
If you live outside the UK, you apply in a different way.
Visiting the UK and want to apply when you’re there?
Additional support is available for anyone who has a disability. Find out more about the services we offer and how to access them at www.gov.uk/passport-services-disabled
```

### P08-04

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 106

```text
## Section 9: Declaration
- Before you fill in and sign the declaration, read the form again to make sure that the information you have given is correct.
- Fill in this section if you are 16 or over and are applying for:
- your own passport
- a passport for the child named in section 2
- someone who cannot sign, and you are signing on their behalf.
- Read points 1 to 9 in the declaration section of the form before you sign and date the form
- If you are applying for a child, give your full name and relationship to the child
```

### P08-05

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 249

```text
## People applying aged 16 and over
If you are 16 and over, or you will turn 16 within 3 weeks, sign the declaration yourself. You don’t need permission from a person with parental responsibility. Your ‘adult’ passport can’t be issued before you turn 16.
For applicants with a learning disability who cannot understand the consequences of signing the declaration in section 9, someone with parental responsibility should give their permission. Please use section 8 of the form to explain why the applicant cannot sign the declaration.
## Parental responsibility
A child under 16 must have permission from a person with parental responsibility.
The mother automatically has parental responsibility for her child from birth, and can give permission, providing the court has not taken parental responsibility away.
The father can give permission if he:
- was married to the mother at the time of the child’s birth (or, for those living in Scotland, when the mother became pregnant)
- was married to the mother at any time after the child’s birth
- has a parental responsibility order or agreement (which must be sent with the application)
- has a child arrangements order which grants parental responsibility (this must be sent with the application), or
- is named on the birth certificate (this must be sent with the application) and the birth was jointly registered on or after:
- 15 April 2002 in Northern Ireland
- 1 December 2003 in England and Wales, or
- 4 May 2006 in Scotland
```

### P08-06

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 217

```text
For children born to female same-sex partners who conceived through sperm donation, the second female parent can give permission if she:
- was married or in a civil partnership at the time of the child’s conception and consented to the conception
- has a parental responsibility order or agreement (which must be sent with the application)
- has a child arrangements order which grants parental responsibility (this must be sent with the application), or
- is named on the birth certificate (this must be sent with the application) and the birth was jointly registered on or after:
- 15 April 2002 in Northern Ireland
- 1 December 2003 in England and Wales, or
- 4 May 2006 in Scotland
If the child’s parent is under 16, they can sign the declaration on behalf of the child.
If a child has been adopted, either adoptive parent can give permission.
If parents are divorced, a child arrangements order or maintenance order will not automatically take away the parent’s parental responsibility.
If a child has been born of a surrogacy arrangement, either parent named on the parental order or birth certificate can give permission. If the application is made before the parental order is granted, the rules are more complex. Please contact us for guidance if this applies to you.
```

### P08-07

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 229

```text
Step-parents (adults who enter into a marriage or civil partnership with someone who is already defined as a parent as explained above) can give permission, only if they have parental responsibility by a parental responsibility order, a child arrangements order giving parental responsibility or parental responsibility agreement.
If the child is in care or is living with foster parents, we will need permission from the local authority before we can issue a passport to the child. For separate guidance notes for social services, please visit www.gov.uk/ government/publications.
If the court has made an order about who the child should live with, or about the child having a passport, this must be sent in with the application. If someone has made an objection to the child having the passport, we may refuse to issue the passport.
If an adult is acting as a parent in a situation other than one described in this section, please explain the circumstances in a letter with your application. We will also need documentary proof of your responsibility for the child.
If we have already issued a passport to a child after an application has been made by one parent, the other parent or anyone else with parental responsibility cannot apply for a separate passport for that child.
If you cannot sign the application form:
- get someone else to sign on your behalf, and
```

### P08-08

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 240

```text
- tell us in section 8 and include a covering letter to explain why you cannot sign. This is normally done by the person filling in the application form on your behalf. Your passport will note that the holder does not have to sign.
- For more advice or if the person with parental responsibility is not able to give permission please see ways to contact us.
## Section 10: Countersignature
## Countersignatories
A ‘countersignatory’ will need to fill in this section if you are applying:
- for a first British passport
- to replace a lost, stolen or damaged passport
- renew a child passport (if the child is aged 11 or under)
- to renew a passport (adult, or child aged 12 to 15 years) if you cannot be recognised from the photograph in your current passport
- to extend a passport
A countersignatory is someone who can confirm your identity. They need to confirm that, to the best of their knowledge, the details you have given in your application are correct, and they must also confirm that the photo is of you.
For child applications (aged under 16) it is also to confirm that they have known, for at least 2 years, the adult who signed the declaration in section 9 of the application form. They must also confirm that the person has parental responsibility for the child and confirm the child’s photo is a true likeness.
```

### P08-09

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 241

```text
## The countersignatory must:
- have known you personally for at least 2 years (for example, a friend, neighbour or colleague, and not someone who is related to you or only knows you professionally)
- be a professional person (please see occupations for countersignatories
- live in the UK, and
- hold a British or Irish passport which has not run out.
## The countersignatory needs to:
- read through the completed application form to make sure the information is accurate
- fill in section 10 of the form, giving their passport number, and then sign the box
- give their full address and contact details. This can be a business address or home address, but should be one that we can contact them at. The countersignatory can give an email address on a separate piece of paper if this is more convenient.
- for an adult application, ‘certify’ one (not both) of your photos by writing on the reverse “I certify that this is a true likeness of ——————, [signature], [Date]”
- for a child application (under 16), confirm that they have known the adult who signed the declaration in section 9 of the form for at least 2 years, and certify one photo (giving the child’s full name) by writing on the reverse “I certify that this is a true likeness of ——————, [signature], [Date]”
- put their initials next to any mistakes they may make in section 10.
```

### P08-10

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 131

```text
## The countersignatory must not:
- be related to you by birth or marriage (including in-laws or partners of family members)
- be in a personal relationship with you
- live at your address, or
- work for us at HM Passport Office.
## What we do with the details of the countersignatory
As part of our work we will check that the countersignatory is genuine. This may include checking their passport and other records to confirm their identity and their profession or professional qualification.
Please make sure that your countersignatory knows that we may contact them and carry out these checks.
We may ask you to provide another application form with a different countersignatory if we are not satisfied with your choice of countersignatory or if we cannot contact them.
```

### P08-11

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 227

```text
## Documents you need to send us, including photos
## All applications need:
2 recent identical photos (which meet photo guidelines – see photo guidance)
Your last British passport or any valid passports that were issued in another country.
## There are different documents required for different applicants:
Documents for applications for a first British passport
Documents for applications for a renewal, replacement, changes and extensions
Documents for applicants born or adopted overseas
Documents for applicants whose name has changed
- Send us original or replacement documents. Unless stated, we do not accept photocopies or documents that have been laminated. If you were born in the UK, documents must have been issued by the General Register Office for England and Wales or Scotland or Northern Ireland, or the local registration service.
- If you need to send a UK birth certificate and were born on or after 01/01/1983: it must be a full birth certificate. (This is the one that contains the details of both you and your parents.)
- If any document you are providing is in a language other than English or Welsh, also provide an official translation. This must be signed and stamped by a translator who is a member of a recognised professional organisation to prove it is genuine.
- We can’t accept damaged documents. You’ll need to send us a replacement document.
```

### P08-12

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 224

```text
## Replacement certificates
- To get copies of birth, marriage or death certificates issued in England or Wales, go to www.gov.uk/bmdcertificates
- To replace documents issued in Northern Ireland, go to www.nidirect.gov.uk and for Scotland go to www.nrscotland.gov.uk
- To replace documents issued abroad, get advice from the relevant embassy or consulate of that country.
We may contact you for more information if you don’t provide original documents.
Once we have considered your application, we may still need to ask you for more information.
## Additional documents required for a first British passport application
## Is this application for the applicant’s first British passport?
If ‘yes’, send:
- Born before 01/01/83 – your birth/adoption certificate
- Born on or after 01/01/83 – Your ‘full’ birth certificate or adoption certificate that shows your parent’s details (the ‘short’ version which is issued for free by the registrar is not acceptable).
- If you have naturalised or registered as a British citizen – your certificate of naturalisation or registration and the passport that you used to come into the UK and any foreign passport you hold or are included on. A ‘full’ birth/adoption certificate that shows parents details for applicants under 16 or a court order granting parental responsibility (if any are in place). Applicants 16 and over don’t normally need to give us their birth/adoption certificate.
```

### P08-13

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 157

```text
## Was the applicant born or adopted in the UK?
If ‘yes’, send:
## Evidence of applicant’s parents’ claim to British nationality at the time of applicant’s birth This could be:
- Parents’ British passport number (provided at section 4 of the application form). Or
- Full birth certificate of parent(s)*. Or
- Certificate of registration or naturalisation
*If the applicant was born before 01/01/83 parent’s details are not required on the birth certificate. If making a claim through the father you will also need to provide a marriage certificate to the mother.
Or
## Evidence of applicants’ parent’s immigration status in the UK at the time of applicant’s birth. This could be:
- Parents’ passport at the time of applicant’s birth
- If fathers passport, the marriage certificate between applicant’s mother and father is needed.
- Unique Application Number if parents were granted Indefinite Leave to Remain (ILR) under the EU Settlement Scheme (see section 8)
```

### P08-14

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 126

```text
## Was the applicant born or adopted overseas?
See additional questions for applicants born or adopted overseas.
## Has the applicant’s name changed since the issue of the birth/adoption or registration/naturalisation certificate?
Check Change of Name table to find out what evidence you need to send us.
## If the application is for a child, are there any parental responsibility orders or court orders in place?
If ‘yes’, send:
- Court order
- Parental responsibility orders or evidence of agreement
Note: The person signing section 9 on the form must have parental responsibility.
## Is the applicant or the person signing section 9 unable to sign the declaration?
If ‘yes’, then:
- A letter from the person who signs the form to explain the reasons why
```

### P08-15

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 102

```text
## Additional documents required for renewal, replacement, changes and extension applications
## Has the applicant ever held a British passport?
If ‘yes’, send:
- British passport
- British Overseas Territories Citizen passport
- British National or British Subject passport
- British passport that has been handwritten (you will also need to send us your birth certificate and complete the form for a first British passport)
- Damaged British passport (and tell us why it’s damaged at section 8 on the form)
If your passport has been lost or stolen provide as much detail about the loss at section 3c on the form.
```

### P08-16

- Title line: Guidance for paper passport applications (accessible)
- Address: https://www.gov.uk/government/publications/applying-for-a-passport/guidance-for-paper-passport-applications-accessible
- Words: 111

```text
## Has the applicant’s name changed since the issue of their British passport?
Check change of name table to find out what evidence you need to send us.
## If the application is for a child, are there any parental responsibility orders or court orders in place?
If ‘yes’, send:
- Court orders
- Parental responsibility orders or evidence of agreement
NOTE: the person who signs the declaration on the form must have parental responsibility for the child.
## Is the applicant or the person signing section 9 unable to sign the declaration?
If ‘yes’, send:
- A letter from the person who signs the form to explain the reasons why
```

### P09-01

- Title line: Passport fees
- Address: https://www.gov.uk/passport-fees
- Words: 133

```text
How much your passport costs depends on how you apply for it.
You cannot get a refund if you cancel your application or you’re not entitled to a passport.
| Apply online | Apply by paper form
Adult (16 and over) standard 34-page passport | £102 | £115.50
Adult (16 and over) 54-page frequent traveller passport | £116 | £129.50
Child (under 16) standard 34-page passport | £66.50 | £80
Child (under 16) 54-page frequent traveller passport | £80.50 | £94
Passport for people born on or before 2 September 1929 | Free | Free
You’ll pay a different fee if you apply for a passport from another country.
If you need to get a passport urgently, it costs more.
You can pay extra to use the Post Office’s Check and Send service.
```

### P09-02

- Title line: Passport fees
- Address: https://www.gov.uk/passport-fees
- Words: 109

```text
## How to pay
Depending on how you apply, you can pay by:
- debit or credit card
- cash
- cheque or postal order (payable to the correct organisation, and write the application barcode numbers on the back)
| Debit or credit card accepted | Cheque or postal order | Cash
Apply using the Post Office Passport Check and Send service | Yes | Only postal order - payable to ‘Post Office Ltd’ | Yes
Apply by post | Yes - complete the form in the application pack | Cheque or postal order payable to ‘HM Passport Office’ | No
Apply online | Yes | No | No
```

### P09-03

- Title line: Passport fees
- Address: https://www.gov.uk/passport-fees
- Words: 135

```text
## Fees for returning supporting documents
Your supporting documents (for example birth certificates) will be sent back to you free of charge by normal second class post.
It usually costs an extra £5 if you want your documents sent back by secure delivery. Choose this option on your application if you want to use it.
## If you were born on or before 2 September 1929
You can get or renew a British passport for free if you’re a British national and you were born on or before 2 September 1929. You can also use the Post Office Check and Send service for free and get free secure delivery.
You must pay a fee if you need to get a passport urgently or if you want a frequent traveller passport (54 pages instead of 34).
```

### P10-01

- Title line: About our services - HM Passport Office
- Address: https://www.gov.uk/government/organisations/hm-passport-office/about/about-our-services
- Words: 140

```text
## Processing times in the UK
You’ll usually get your passport within 3 weeks.
It may take longer than 3 weeks if we need more information, or we need to interview you. We’ll tell you this within 3 weeks.
There are different turnaround times if you’re applying from another country.
Do not book travel until you have a valid passport - your new passport will not have the same number as your old one.
## When your application processing time starts
The processing time starts from when we receive your documents.
## How to apply
Apply online to use the standard service.
You can also apply with a paper form from a post office. This costs an extra £16.00.
If you need a passport urgently, you can find out more about the Online Premium or 1 week Fast Track services.
```

### P10-02

- Title line: About our services - HM Passport Office
- Address: https://www.gov.uk/government/organisations/hm-passport-office/about/about-our-services
- Words: 49

```text
## Urgent travel for compassionate reasons
If you need a passport to travel urgently for medical treatment, because a friend or family member is seriously ill or has died, or for urgent government business, call the Passport Adviceline.
## If you’ve already applied
You can track your passport application.
```

### P11-01

- Title line: Get a passport urgently
- Address: https://www.gov.uk/get-a-passport-urgently
- Words: 163

```text
You can pay to get a passport urgently if you think the standard service will take too long.
Use this online service to apply, pay and book an appointment at a passport office.
You can book an appointment up to 3 weeks in advance.
Passport office appointments last up to 10 minutes.
If you need to travel urgently for medical treatment, on government business, or because a friend or family member is seriously ill or has died, call the Passport Adviceline instead.
## Ways to apply
There are 2 ways to apply for an urgent passport.
## 1 day premium
The earliest you can get an appointment is 2 days after you apply.
You’ll need to hand in your old passport at your appointment. Your new passport will be ready to collect from the passport office 4 hours after your appointment.
You can only use this service to renew an adult passport.
It costs £239.50 (or £253.50 for a 54-page frequent traveller passport).
```

### P11-02

- Title line: Get a passport urgently
- Address: https://www.gov.uk/get-a-passport-urgently
- Words: 103

```text
## 1 week fast track
The earliest you can get an appointment is the next day after you apply.
Your new passport will be delivered to you by courier 1 week after your appointment.
You can use this service to:
- renew a passport
- change personal details on your passport (for example your name, place of birth or gender)
- replace a lost, stolen or damaged passport
- get a child passport
It costs:
- £192 for an adult passport (or £206 for a 54-page frequent traveller passport)
- £156.50 for a child passport (or £170.50 for a 54-page frequent traveller passport)
```

### P11-03

- Title line: Get a passport urgently
- Address: https://www.gov.uk/get-a-passport-urgently
- Words: 127

```text
## Apply online
You’ll be asked some questions to work out what services you’re eligible for. You can then book an appointment, apply and pay.
You’ll need:
- your old passport (if you have one)
- a digital photo of you
- a credit or debit card
Start now
## When you cannot apply
You cannot use this service if:
- you’re applying for a first adult passport - use the standard service instead
- you’re outside the UK - apply for an emergency travel document instead
If you’ve already applied for a passport and have not received it yet, do not pay for an urgent passport. You will not get your passport sooner and you will be charged a £34.50 admin fee for each additional application.
```

### P11-04

- Title line: Get a passport urgently
- Address: https://www.gov.uk/get-a-passport-urgently
- Words: 218

```text
## Change or cancel your appointment
To change your appointment, follow the guidance in your confirmation email.
It’s free if your appointment is more than 48 hours away. If your appointment is less than 48 hours away, you’ll need to cancel it instead and book again.
To cancel your appointment and get a refund, call the Passport Adviceline. You’ll be charged a £34.50 admin fee if your appointment is less than 48 hours away.
If you miss your appointment, you will not get a refund. You’ll have to book and pay again.
## Send someone in your place
You can ask someone else to go to your appointment for you.
They’ll need to bring your application reference number, which starts with ‘PEX’. You’ll find this on your confirmation email and in any text messages you get about your appointment.
If you used the 1 day premium service, they’ll also need to bring:
- your old passport
- a signed and dated letter from you, naming them and giving them permission to collect the new passport
- their ID, for example a passport or driving licence
If you used the 1 week fast track service, they’ll also need to bring:
- your old passport (if you have one)
- any documents you were told to bring in the service
```

### P12-01

- Title line: Order a birth, death, marriage or civil partnership certificate
- Address: https://www.gov.uk/order-copy-birth-death-marriage-certificate
- Words: 116

```text
You need to register on the General Register Office (GRO) website to get a copy of a birth, adoption, death, marriage or civil partnership certificate in England and Wales.
It takes around 10 minutes and you’ll need a debit or credit card.
You can also use this service to:
- research your family tree (order with the GRO index reference number)
- support a passport application
If you’re ordering a certificate for a passport application, you can get it sent to HM Passport Office (HMPO). You’ll need your application reference number (usually starting ‘PEX’) and the address HMPO provided.
There’s a different process for getting certificates in Scotland and getting certificates in Northern Ireland.
Start now
```

### P12-02

- Title line: Order a birth, death, marriage or civil partnership certificate
- Address: https://www.gov.uk/order-copy-birth-death-marriage-certificate
- Words: 138

```text
## Certificate fees
Certificates cost £12.50 and are sent 4 days after you apply.
If you do not have a GRO index reference number, you’ll have to pay £3.50 extra for each search. Certificates are sent 15 working days after you apply.
If you need the certificate sooner, you can use the priority service for £38.50. It’ll be sent the next working day if you order by 4pm.
Extra copies are the same price.
## Get help ordering a certificate
Contact the General Register Office for help ordering a certificate or questions about an order.
You can use the online form to contact the GRO or contact them by telephone.
General Register Office  Telephone: 0300 123 1837  Textphone: 18001 0300 123 1837 Monday to Friday, 8am to 6pm  Find out about call charges
General Register Office PO Box 2 Southport PR8 2JD
```

### P12-03

- Title line: Order a birth, death, marriage or civil partnership certificate
- Address: https://www.gov.uk/order-copy-birth-death-marriage-certificate
- Words: 177

```text
## Other ways to apply
## Ordering by phone
To order certificates by phone, call the General Register Office.
General Register Office Telephone: 0300 123 1837 Text relay: 18001 0300 123 1837 Monday to Friday, 8am to 6pm  Find out about call charges
## Ordering by post
To order certificates by post, fill in the relevant GRO certificate application and send it to the address on the form.
## Ordering from a local register office
You can also order certificates from the local register office where the birth, death or marriage was registered.
## Registration of births or deaths abroad
If you’ve registered a birth or death with the Foreign, Commonwealth and Development Office (FCDO) Overseas Registration Unit, you cannot get a copy from the GRO until the November of the following year.
If you need a copy sooner, email the name of the registered person, the registration date and reference number to the Overseas Registration Unit.
Overseas Registration Unit Overseas.RegistrationUnit@fcdo.gov.uk
You’ll get a reply telling you how to get your copy and the cost - usually £50 plus courier fees.
```

### P13-01

- Title line: Passport advice and complaints
- Address: https://www.gov.uk/passport-advice-line
- Words: 152

```text
Contact HM Passport Office (HMPO) for advice or complaints about British passports issued in the UK.
There are different ways to contact HMPO depending on your circumstances.
For questions about visas or immigration, contact UK Visas and Immigration.
## If you’re waiting for your new passport
You can get an update by tracking your passport application. You’ll need your application reference number.
You can also check how long passport applications usually take.
## If you need advice
For general advice, you can:
- speak to an advisor online using web chat
- use the online enquiry form - you’ll get a reply within 72 hours
- contact HMPO by phone or post
Passport Adviceline Telephone: 0300 222 0000 From outside the UK: +44 (0)300 222 0000 Text relay: 18001 0300 222 0000 Monday to Friday, 8am to 8pm Saturday, Sunday and UK bank holidays, 9am to 5:30pm Find out about call charges
HM Passport Office PO Box 767 Southport PR8 9PW
```

### P13-02

- Title line: Passport advice and complaints
- Address: https://www.gov.uk/passport-advice-line
- Words: 139

```text
## If you need a passport urgently
You can pay to use the Fast Track or Online Premium services to get a passport, if you think the standard service will take too long.
If you’ve already applied for a passport and have not received it, do not apply again using the Fast Track or Online Premium services. You will not get your passport sooner or get a refund.
Call the Passport Adviceline if you need to travel urgently because:
- you need medical treatment
- a friend or family member is seriously ill or has died
- you’re working for, or are representing, the government
Passport Adviceline Telephone: 0300 222 0000 From outside the UK: +44 (0)300 222 0000 Text relay: 18001 0300 222 0000 Monday to Friday, 8am to 8pm Saturday, Sunday and UK bank holidays, 9am to 5:30pm Find out about call charges
```

### P13-03

- Title line: Passport advice and complaints
- Address: https://www.gov.uk/passport-advice-line
- Words: 108

```text
## To make a complaint
To make a complaint, you can either:
- use the online enquiry form - you’ll get a reply within 15 days
- contact HMPO by post
HM Passport Office PO Box 767 Southport PR8 9PW
Find out more about how to make a complaint.
## More information
Find more information about how to:
- renew or replace an adult UK passport
- apply for your first adult passport
- get a passport for a child
- pay for your passport and how much it costs
- use the passport Check & Send service
- apply for or renew your UK passport if you’re outside the UK
```

### P14-01

- Title line: Passport Check and Send service
- Address: https://www.gov.uk/how-the-post-office-check-and-send-service-works
- Words: 100

```text
Some Post Offices can check your passport application - called ‘Check and Send’. It’s less likely that your application will be rejected if you use Check and Send.
Look up a Post Office that offers the Check and Send service. From the drop down list, choose:
- ‘Passport Check and Send - digital’ if you want Post Office staff to take your photo and help you fill out your application online
- ‘Passport Check and Send - paper’ if you’re applying with a paper form
To get help or make a complaint about the service, contact HM Passport Office (HMPO).
```

### P14-02

- Title line: Passport Check and Send service
- Address: https://www.gov.uk/how-the-post-office-check-and-send-service-works
- Words: 145

```text
## How much it costs
Digital Check and Send includes the cost of the photo. It costs £16.00 on top of the passport application fee.
Paper Check and Send does not include the cost of the photo. It costs £16.00 on top of the passport application fee and the cost of your photos.
The Check and Send service is free if you qualify for a free passport.
## How to pay
You can pay using:
- cash
- credit or debit card
- postal order (payable to ‘Post Office Limited’)
## Getting a refund
You can only get a refund if HM Passport Office sends you a letter to say that the Post Office made a mistake with your application. The letter will tell you how you can ask the Post Office for a refund.
You cannot get a refund if your application is rejected.
```

### P14-03

- Title line: Passport Check and Send service
- Address: https://www.gov.uk/how-the-post-office-check-and-send-service-works
- Words: 157

```text
## Making a digital application
The Post Office will take your photo and help you to fill in your application online. What you need to bring depends on what type of application you’re making.
## If you’re renewing or replacing a passport
You must bring your old passport to the Post Office if you still have it.
If you’ve changed your name, you’ll also need to bring proof of your new name (like a marriage certificate).
If your passport is lost, you’ll also need the name and email address of someone who can confirm your identity.
## If you’re applying for your first adult passport
You will need to give the email address of someone who can confirm your identity.
You’ll also need your parents’ details, including their:
- names, dates and places of birth
- nationality
- UK passport details, if they have them
- details of their marriage or civil partnership, if they had one
```

### P14-04

- Title line: Passport Check and Send service
- Address: https://www.gov.uk/how-the-post-office-check-and-send-service-works
- Words: 115

```text
## If you’re applying for someone under 16
You’ll need to give both of their parents’ details, including their:
- names, dates and places of birth
- nationality
- UK passport details, if they have them
- details of their marriage or civil partnership, if they had one
If you cannot provide both parent’s details, you need to say why (for example, you’re the only parent named on the birth certificate or you adopted the child on your own).
You’ll also need the email address of someone who can confirm the child’s identity unless you’re renewing a passport for a child who is 12 or over and you have the child’s old passport with you.
```

### P14-05

- Title line: Passport Check and Send service
- Address: https://www.gov.uk/how-the-post-office-check-and-send-service-works
- Words: 137

```text
## What happens next
You’ll get email and text updates from HM Passport Office at each stage of the application process, and you can track it online.
Using the Check and Send service does not guarantee your passport application will be successful.
## Making a paper application
You should take your completed paper application form, photos and any supporting documents to the Post Office.
The Post Office Check and Send service will check you’ve:
- filled in the right sections of the paper form
- got the right supporting documents (including photos)
- paid the right fee
They will send your application to HM Passport Office by Special Delivery.
Using Check and Send is usually faster than posting your own application. HM Passport Office may still need to contact either you or your countersignatory to check details.
```

### P15-01

- Title line: Track your passport application
- Address: https://www.gov.uk/track-passport-application
- Words: 193

```text
How you track your passport application depends on how you applied for it.
## If you applied online with a digital photo
You can track your application immediately if you applied online and your application reference begins with ‘PEX’.
## If you applied at the Post Office using the Digital Check and Send service
After applying at a Post Office branch you can track your application.
You used this service if:
- the Post Office took your photo for you
- your application reference begins with ‘POD’
## If you filled in a paper form
Call the Passport Adviceline to track your application if you applied for your passport:
- by filling in a paper form
- at the Post Office using Check and Send
When you call, select option 1 and enter either the:
- 10-digit barcode number from your application form
- 9-digit number on your receipt if you applied at the Post Office
Passport Adviceline  Telephone: 0300 222 0000 From outside the UK: +44 (0)300 222 0000 Textphone: 18001 0300 222 0222  Monday to Friday, 8am to 8pm  Saturday, Sunday and UK bank holidays, 9am to 5:30pm  Find out about call charges
```

### P16-01

- Title line: Cancel a lost or stolen passport
- Address: https://www.gov.uk/report-a-lost-or-stolen-passport
- Words: 154

```text
You must cancel a lost or stolen passport as soon as possible.
This will reduce the risk of anyone else using your passport or your identity.
You can report a lost or stolen passport for someone else if they cannot do it themselves.
## Cancel a passport
You’ll need a phone number to use this service.
If you have a photocopy or photo of the lost or stolen passport, you can use it to help you answer questions about the passport.
Start now
## If you’re abroad and need to travel urgently
You might be able to apply for an emergency travel document. You’ll need to pay a fee.
If you apply for an emergency travel document, you do not need to cancel your passport now. You’ll cancel it as part of your application for the emergency travel document.
## If you need help to cancel a passport
Contact HM Passport Office for help.
```
