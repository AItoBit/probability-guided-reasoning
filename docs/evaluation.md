# Evaluating recorded predictions

`pgr evaluate` compares a logged PGR run with two voting baselines on the
same questions. It reuses the same complete paths for both votes. No model
or network connection is needed.

Save these two synthetic records as `file.jsonl`, one question per line.

```jsonl
{"gold":"A","pgr":"A","pgr_tokens":12,"paths":[{"answer":"B","tokens":20,"confidence":0.1,"path_probability":0.2},{"answer":"B","tokens":10,"confidence":0.2,"path_probability":0.1},{"answer":"A","tokens":15,"confidence":0.9,"path_probability":0.8}]}
{"gold":"C","pgr":"C","pgr_tokens":9,"paths":[{"answer":"B","tokens":16,"confidence":0.2,"path_probability":0.3},{"answer":"A","tokens":14,"confidence":0.3,"path_probability":0.1}]}
```

```sh
pgr evaluate file.jsonl
```

In the first question, B wins by count, but A wins by confidence because
its weight of 0.9 exceeds the combined weight of 0.3 for B. In the second,
neither vote can choose C. The expected summary is shown below.

| Method | Accuracy | Generated tokens per question |
| --- | ---: | ---: |
| `majority` | 0% | 37.5 |
| `cw_sc` | 50% | 37.5 |
| `pgr` | 100% | 10.5 |

## Fields

| Field | Required value |
| --- | --- |
| `gold` | Nonempty string with the reference answer. |
| `pgr` | Predicted answer string, or `null` for an abstention. |
| `pgr_tokens` | Nonnegative integer counting all generated tokens, including quick answers, retries, discarded paths and forced completions. |
| `paths` | Nonempty list of full sampled paths, in sampling order. |
| `paths[].answer` | Parsed final answer string, or `null` if parsing failed. |
| `paths[].tokens` | Nonnegative integer counting generated tokens for this path, including any forced completion. |
| `paths[].confidence` | Self-verification probability P(Yes) from asking whether the final answer is correct. Used for confidence-weighted self-consistency (CW-SC). |
| `paths[].path_probability` | PGR Path Probability at the end of the full path. Used for calibration analysis only. |

Both probabilities must be numbers in [0, 1]. Use a consistent grading rule
to normalize all answer strings before logging. The scorer compares them
exactly, including case and whitespace. It requires a record for each
question, including failures.

## Reading the results

- Each method reports `correct`, `abstentions`, `accuracy` as a fraction,
  `total_tokens` and `tokens_per_question`. Abstentions count as errors.
  The votes skip null answers but charge their tokens. Ties favor the
  earliest emitted answer. A vote abstains if no answer has positive weight.
- `calibration` reports `confidence_ece` and `path_probability_ece` across
  all full paths. Expected calibration error (ECE) groups scores into ten
  equal-width bins, each including its left endpoint and the last including
  1. Each bin contributes the absolute difference between its mean score
  and observed accuracy, weighted by its share of paths. Null answers are
  incorrect. Lower ECE indicates better calibration on this sample.
- `gold_absent` counts questions where no full path emitted the reference.
  `pgr_correct_without_vote` counts how often PGR succeeded on that subset.

The built-in `pgr benchmark` command samples complete paths for both votes,
then runs PGR independently on each question. A correct answer absent from
the baseline paths could still be present in a PGR path. To check for
recovery within a single run, compare the predicted answer with each
`final_answer` in the `pgr solve` output.

Use uncut paths for the voting baselines. Logging only paths accepted by
the controller introduces selection bias. For a fixed-budget comparison,
match the model, questions, sampling settings and path budget when
collecting predictions. This scorer aggregates the supplied records and
cannot verify those conditions or reconstruct interrupted paths.
