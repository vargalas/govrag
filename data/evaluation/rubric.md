# The rubric of the functional evaluation

This file is the one source of the marking rules. The questions, their key facts and their quotes are in `questions.json`, beside this file.

## The four checks

Each check is worked out from the run record by a function. A question passes when every check that applies to it passes. There is no pass mark: the report says what was observed.

1. Answer. Every key fact of the question is met and no forbidden string stands in the answer. Where the corpus holds no answer, the answer begins with `Not enough evidence`. For the invalid request, the answer equals the workflow's fixed message.
2. Sources. Every citation resolves to a passage of this run or to a task with a tool result, and every group of expected pages is met by at least one citation. A marker to a tool's task counts for the pages of the tool's result. It applies to questions with expected pages.
3. Route. The outcome and the route are the expected ones, and the nodes are the expected path. The number of searches may differ by one from the expected number. An entry may name one lookup as optional (`tool_optional`, with its operation and its category): the path then accepts no executed tool, or one executed task with that operation and that category, and check 4 does not apply to the entry.
4. Tool. The expected tool ran with the status `ok`, its category and rows or its result equal the expected ones, and the answer carries a marker to the tool's task. It applies to the four tool questions.

## Runs that do not pass

- A degraded run fails check 3. A run is degraded when a step has the outcome `fallback`, a model call has the outcome `failed`, a task has the verdict `failed`, or a limit was reached.
- A repaired call is not a failure. A model call with the outcome `invalid` that is followed by an `ok` call of the same step is counted and listed, and the run can still pass.
- A run that ends `answer_failed`, `model_unavailable` or `backend_unavailable`, a time limit of the client and an HTTP status of 500 or above are errors. An error fails every check, and it is counted as an error and not as a wrong answer.

## The matching rule

1. The answer and the fact are normalised the same way: Unicode form NFKC; typographic apostrophes and quotation marks become plain ones; every dash becomes a hyphen; a non-breaking space becomes a space; lower case; a run of white space becomes one space; the answer's markers are taken out.
2. An amount with no pence is one value in both spellings: `£16.00` equals `£16`.
3. A `strings` alternative is met when it stands in the answer with no letter or digit directly before it, and after it no letter, no digit, and no decimal point that is followed by a digit.
4. A `not` string is a plain test on the normalised answer.
5. A `strings` fact that no alternative meets is read once, since an answer may give the fact in other words.
6. Check 1 passes when every `strings` and `read` fact is met and no `not` string stands in the answer.

## The marks by reading

- No model acts as judge.
- A `read` fact is one sentence, with the quote it rests on. The session reads the answer beside the entry and marks the fact `met` or `not met`, with one line of reason.
- The marks are written to `marks.json` with the marker, the date and the answer's id, before the totals are worked out.
- The marks are a proposal until the owner or the verifier has read them. RESULTS.md gives the result of the function and the result with the reading apart.
