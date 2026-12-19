# Which critic finds the planted bugs? (git-agent#35)

2026-12-18. `experiments/critic_trial.py <setup> --repeat 3`, run one setup after another (never in
parallel), as trials (`~/ai-env/evals/trials/critic-<setup>/`, outside the report). 17 `review`
tasks (the 5 old ones and 12 added today, a planted bug each), 3 runs per task = 51 runs per setup,
production sampling, graded as README "Grading" says; the judge is `[judge]` (gpt-oss:120b on
defiant) in every run.

Setups: **today** = `[critic]` (node m2max, key `critic` = qwen3.6:35b-mlx, think off, 4096 tokens);
**brainiac** = the judge's node and model (ultra128, `gpt-oss:120b`, think on, 4096 tokens) as
critic; **+** = the same with the rewritten instruction (`NEW_REVIEW` in the script: six bug
classes to check one by one, cite the line and quote the code, "No issues found." only after all
classes were checked).

| setup | found of 51 | mean score | false claims (per run) | seconds per task (incl. judge) |
|---|---|---|---|---|
| today (qwen3.6 on m2max, current prompt) | 27 (53%) | 0.45 | 18 (0.35) | 16 |
| today + new prompt | 23 (45%) | 0.37 | 44 (0.86) | 21 |
| brainiac (gpt-oss:120b on defiant, current prompt) | 49 (96%) | 0.87 | 18 (0.35) | 29 |
| brainiac + new prompt | 47 (92%) | 0.87 | 15 (0.29) | 25 |

Per task (found of 3): today missed `pendingtoolcall-oneshot` and `conversationrecord-copy` every
time and found the others 1 to 3 of 3; brainiac missed only `buildscore-stage-order` once or
twice and `conversationrecord-copy` (0 of 3 with the new prompt, 2 of 3 with the old).

## Reading

- The gap between the models is large and well outside the noise (27 vs 49 of 51; per task
  brainiac is 3 of 3 on 15 of 17). Brainiac as critic is clearly better.
- The rewritten prompt does not help: with the m2max critic it finds fewer (23 vs 27, within
  noise) and makes more than twice the false claims (the checklist invites inventing a problem per
  class); with brainiac it is a wash (47 vs 49, 15 vs 18 false claims). Not a measurable
  improvement either way, so keep the short prompt.
- Caveats: the grade counts a cited line within 3 of the planted one or the quoted planted code
  and the judge's "found", which is generous; the judge is the same model as the brainiac critic
  (a possible self-preference when it decides "described in other words" and counts false claims);
  all bugs are one-line plants in files under 100 lines, so this says little about large diffs
  (git-agent's critics see a diff, the eval a whole file); 17 tasks and 3 runs is enough for the
  two-model gap, not for a 2-point difference between prompts.

## Recommendation

Move critic 1 (correctness, `CRITIC1_SYSTEM`) to brainiac on defiant with the current prompt.
Leave `CRITIC1_SYSTEM`/`CRITIC2_SYSTEM` text as they are. Cost: about 29 s instead of 16 s a
call, and it shares defiant's brainiac slots (4 per model) with chat; the call goes through the
node gate at background priority.
