# Repeat of the seven problem questions, 26 December 2026

The seven answers that had problems in the [run of 25 December](2026-12-25-review.md) were repeated after the fixes.
Claude compared the new answers with the policies and mock data. The raw answers are in
[`2026-12-26-repeat-gpt-oss-120b.json`](2026-12-26-repeat-gpt-oss-120b.json).

**The published score stays 24 of 28.** This repeat covers only questions the fixes were written for.

| Verdict | Before | After |
|---|---|---|
| Correct | 0 | 1 (Q18) |
| Main answer correct, with a wrong or missing detail | 3 (Q14, Q22, Q27) | 3 (Q14, Q15, Q28) |
| Wrong or no answer | 4 (Q15, Q18, Q24, Q28) | 3 (Q22, Q24, Q27) |

Q15, Q18 and Q28 improved. Q22 and Q27 got worse.

| Question | Result | Next fix |
|---|---|---|
| Q18 | Created the ticket, with the right notice period and balance | None needed |
| Q14 | The amount is now right, CHF 360. It did not say that the stipend is not elected yet | The profile lookup says that eligible does not mean enrolled |
| Q28 | Balance and eligibility are right. It did not check the enrollment, which is missing | Same |
| Q15 | Says no to six weeks, but suggests that four weeks are possible for an on-site role | The profile note rules this out explicitly |
| Q22 | **Cited a "POL-018" that does not exist**, without searching. It also said that the manager should be informed, which the policy does not require | An answer that cites a policy no tool returned is sent back once. If the error stays, the reader sees a warning |
| Q24 | No longer says that the leave applies to the US office, but still offers the Swiss rules as a base for it | Every policy text now comes with its scope: the Swiss company only |
| Q27 | Called 31 December 2026 a Monday, so the equipment date is wrong. It still uses the onboarding process for hires abroad and leaves out the ID check and the director sign-off | A weekday that does not match its date is sent back in the same way. The wrong process is not fixed |

## What this shows

- **Prompt rules were not enough.** The rules to search first and to use the given calendar were already in the prompt.
  The two new checks are code, so they do not depend on the model.
- **One fix caused a new error.** Adding the eligibility to the profile made the model skip the enrollment lookup (Q14, Q28).
- **The checks are narrow.** They catch invented policy numbers and wrong weekdays, not a real policy that is misread.

The new fixes have automated tests but have not been run against the model yet.
