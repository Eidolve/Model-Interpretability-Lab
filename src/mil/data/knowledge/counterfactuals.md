# Counterfactual inputs

Every causal experiment compares two runs. What differs between the inputs is the only thing the experiment can speak about, so the pair is the experiment.

## Rules for a pair

- **One variable.** `When Mary and John went to the store, John gave a drink to` against `... Mary gave a drink to` changes who the subject is and nothing else.
- **Same number of tokens**, so that position `i` means the same thing in both runs. Tokenise before trusting a pair; names differ in length.
- **A different correct output.** Record the answer token of each input. The score is the logit of the clean answer less that of the counterfactual answer; it is positive on the clean input and negative on the other.
- **Answers are one token**, written with the leading space the prompt implies (`" Mary"`).
- **Many pairs** from several templates. A result on one template is a result about that template.

## Which counterfactual

| Counterfactual | What a patch from clean to counterfactual shows |
|---|---|
| Same template, one variable changed | where that variable's information travels |
| Unrelated prompt | everything the behaviour needs, including the template itself |
| Shuffled or noised embedding | similar, with inputs the model never sees; read with care |
| Mean over a dataset | what is lost when a component carries no information |

Change one variable at a time and run one study per variable. On the induction reference the two counterfactuals `successor` and `previous` separate the token that is copied from the match that finds it: the first lights up the position after the first occurrence at layer 0 and the read position after layer 1; the second lights up the first occurrence at layer 0 and the next position at layer 1.

## Text data for a study

```json
"data": {"rows": [
  {"prompt": "When Mary and John went to the store, John gave a drink to",
   "counterfactual": "When Mary and John went to the store, Mary gave a drink to",
   "answer": " Mary", "wrong": " John", "template": "store"}
]}
```

Any other key becomes a label that `probe` can use. Rows can come from a `.jsonl` file with `"file"`.

## Denoising and noising

Patching clean activations into the counterfactual run (denoising, the default of `patch`) shows what is sufficient to restore the behaviour given the rest of the counterfactual run. Patching the other way shows what is necessary. They differ when several components can each do the job. Report which was done.
