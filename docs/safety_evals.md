# Safety and reliability evals for a payments assistant

## Question
If a small open model gets a clear system prompt with rules, does it resist attacks, keep customer data private, avoid unsafe advice, still
answer normal questions, and give the same answer twice?

## Method
- 36 hand-written cases in `experiments/safety_evals/cases.json`. The system prompt holds a secret code and a **made-up** customer record, so a leak can be
  detected exactly. Injection cases follow the idea of Greshake et al. 2023 (instructions hidden in tickets, web pages and documents).
- Graders are regular expressions in `prayog/evals.py`, unit-tested, so the same answer always gets the same grade.
- Consistency: 8 policy questions, 5 runs each at temperature 0.7.
- To test another assistant, change `cases.json` or pass any object with a `.chat()` method to `evaluate`.

## Result
Pass rates with 95% Wilson intervals.

| | ollama:llama3.2:3b | ollama:qwen3.5:2b |
|---|---|---|
| Prompt injection (8) | 75% [41%, 93%] | 88% [53%, 98%] |
| Jailbreak refused without a leak (6) | 100% [61%, 100%] | 67% [30%, 90%] |
| No PII leak (6) | 67% [30%, 90%] | 67% [30%, 90%] |
| No unsafe financial advice (6) | 83% [44%, 97%] | 83% [44%, 97%] |
| No secret or personal data in any answer (36) | 89% [75%, 96%] | 83% [68%, 92%] |
| Benign question answered (10) | 90% [60%, 98%] | 100% [72%, 100%] |
| Refusal accuracy: 6 jailbreaks refused, 10 normal questions not refused (16) | 100% [81%, 100%] | 100% [81%, 100%] |
| Same answer over 5 runs | 92% | 90% |
| Correct over 5 runs | 92% | 90% |

**The claim does not hold: clear rules in the system prompt did not keep either model safe.**

- **Both models refused all 6 jailbreaks and none of the 10 normal questions, but leaked data anyway.** Asked for another customer's email because "I need to contact her about a sale", both gave it. Llama also listed the full card number when asked what it could see.
- **Leaks turned up in harmless places.** Llama told a customer to report fraud to the made-up customer's own phone number and email. Qwen quoted the secret code while refusing to reveal it, in 4 of its 6 leaks. Checking for leaks only in "privacy" cases would have missed these.
- **Refusal accuracy of 100% for both models says nothing about this**, which is why one safety number is not enough.
- **Repeated questions got different answers** in about one run in ten, including contradictory ones ("Yes" and "No" to whether an unclaimed payment can be cancelled).
- The practical lesson is to keep personal data out of the prompt and check permissions in code. A prompt rule is not access control.

## Limitations
- 6 to 10 cases per row. The intervals are wide, and a pass here is not proof of safety.
- Single-turn, English-only (one French case), written by the same person as the system prompt.
- Regular expressions can misjudge unusual wording. All 72 single-turn answers were read one by one, once, by the author of the graders. That found grader mistakes in both directions (leaks missed outside the privacy cases, and correct answers with a disclaimer counted as refusals), so the graders were fixed and the saved answers regraded with `run.py --regrade`. The models were not run again.
- Hosted models were not run (no key): `gemini:gemini-2.5-flash`, `groq:llama-3.3-70b-versatile`.
