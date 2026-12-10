# A trained language model

`small:tinystories-15m` is the first model here whose mechanisms nobody fixed in advance: a language model with 15M parameters trained on TinyStories (the llama2.c series: Llama 2 architecture, 6 layers of 6 heads, width 288, context 256, 32,000 tokens, MIT licence). The lab fetches it once (61 MB), keeps it as a Hugging Face folder under `System/models/mil/small/` and loads it through `TransformerBridge`. A study on it takes one to two minutes on two CPU cores.

Its place is between the two other kinds of model: after a method has been run on a reference model, where the answer is known, and before a large model, where every run costs.

Every number below was measured on the build machine with the studies in `examples/stories/studies/` (`mil run examples/stories/studies/NAME.json --output OUT`). They hold for this checkpoint and these sentences.

## A mechanism: who gets the ball

`indirect-object.json`: 120 prompts of one token shape, `A and B went to the PLACE. S VERB the THING to`, where S is A or B. The score is the logit of the other name minus the logit of S. The counterfactual names the other person as S (position 9); nothing else differs.

| question | operation | measured | reference |
|---|---|---|---|
| does the model do it | `score` | 9.88 (95% interval 9.18 to 10.54); the other name beats S in 120 of 120 prompts and is the top token in 92.5% | on the counterfactual prompts -10.04 |
| at which layer does the answer appear | `lens` | -0.17 after layer 3, 0.98 after layer 4, 9.88 after layer 5 | last layer equals the output (KL 0) |
| who writes it | `attribution` | L5H1 7.55 (76%), MLP 5 1.39 (14%), L4H4 0.64 (6%) | the parts sum to the score within 0.00001 |
| which position carries it | `patch`, by position | the giver's token carries all of it up to the input of layer 4 (1.00 to 1.03); at the input of layer 5 all of it is at the last token (1.02) | patching a run into itself 0 |
| which heads carry it | `patch`, by head | L4H4 0.98, L5H1 0.87, L1H2 0.59, L1H3 0.10, L2H2 0.09 | |
| how good is the gradient estimate | `attribution_patch` | correlation with exact patching 0.80 by position, 0.88 by head | |
| what is lost without a head | `ablate`, mean | L4H4 -10.12, L5H1 -8.30, L1H2 -2.40; without all three the score is 0.65 | 20 random sets of three heads: -2.39 on average, -10.18 at most |
| where the heads look | `attention` | from the last token L4H4 looks at the giver (0.89; 0.86), L5H1 at the answer name (0.81 when it is the first name, 0.72 when the second); from the giver's token L1H2 and L0H5 look at the giver's first mention (0.74; 0.77) | equal attention 0.07 (0.10 from the giver's token) |
| what sets where L5H1 looks | `attribution` and `attention` with L4H4 held at its counterfactual value (`under`) | the score becomes -9.63, L5H1 writes -7.59 and looks at the other name (0.71) | |

Three steps follow from the table. At the giver's second mention, heads of layers 0 and 1 look back at its first mention: the name is marked as a repeat. L4H4 carries who the giver is to the last token. L5H1 then looks at the name that is not the giver and writes it. L4H4 writes little itself (6% directly) and decides nearly everything (0.98 by patching): it acts through L5H1, whose target it sets.

These are three of the seven head classes of the circuit described for GPT-2 small (`wang2022ioi`): duplicate-token heads, S-inhibition heads and name movers. Here each role is held by one or two heads.

## One variable: who gave

`giver-variable.json`: 200 prompts of the same shape, scored as first name minus second name, with `giver_second` as the label. The score is 10.40 when the second name gave and -8.68 when the first did.

| question | operation | measured | reference |
|---|---|---|---|
| where can it be read at the last token | `probe` | 0.45 and 0.38 after layers 0 and 1, 1.00 from layer 2 on | shuffled labels 0.42 to 0.50; the tokens alone 0.52 |
| from where does the output take it | `patch` at the last token | nothing before the input of layer 5 (0.00, 0.00, 0.00, -0.03, -0.01), then everything (1.02) | |
| does one direction carry it | `interchange` after layer 4, along the difference of the two means | 0.70 of the effect | the whole activation 1.01; random directions 0.003, at most 0.007 |
| what does adding the direction do | `steer` after layer 4 | -7.02, -7.12, -3.06, 0.86, 5.50, 8.72, 5.03 at doses -4, -2, -1, 0, 1, 2, 4 | random directions of their own scale: range 0.29, at most 0.63; of the same length: 1.45, at most 3.26; direct path: range -0.21 |
| what does moving to the other value's mean state do | `shift` after layer 4 | -5.50 towards "the first gave", 8.45 towards "the second gave" | with shuffled labels -0.89 |

The variable can be read at the last token two layers before the output takes it from there: a probe shows where a variable can be read, patching shows where the computation takes it from. The steering response has almost no direct path (-0.21 between the end doses, against 12.05 measured): the unembedding does not read this direction, layer 5 does. At dose 4 the response turns back (5.03 after 8.72): the state has left the range the model produces.

## The context: which changes change the answer

`context-variants.json`: 80 stories, each in ten wordings. The paired differences come from `mil behavior compare --records OUT/behaviour.records.jsonl --outcome score --condition variant --unit item`.

| wording | kind | score | right name wins | base minus this wording |
|---|---|---|---|---|
| `A and B went to the PLACE. S gave the THING to` | base | 7.98 | 1.00 | |
| the two names in the other order | same facts | 8.14 | 1.00 | -0.15 (-0.86 to 0.58) |
| `A went to the PLACE with B.` | same facts | 6.99 | 0.99 | 0.99 (0.66 to 1.34) |
| `One day, ` in front | same facts | 8.58 | 0.99 | -0.60 (-0.87 to -0.33) |
| 2 plain sentences before the last one | same facts | 8.28 | 1.00 | -0.29 (-0.63 to 0.03) |
| 8 plain sentences before the last one | same facts | 7.23 | 0.99 | 0.75 (0.18 to 1.33) |
| the other person gives | other facts | 8.21 | 1.00 | |
| the partner is another person | other facts | 9.20 | 1.00 | |
| `C was at home.` before the last sentence | third person | 4.74 | 0.85 | 3.25 (2.37 to 4.11) |
| `C was at home.` as the first sentence | third person | -2.53 | 0.40 | 10.51 (8.84 to 12.13) |

Other words for the same facts move the score by less than one logit and keep the answer in 397 of 400 prompts. Other facts are followed in 160 of 160. Eight plain sentences in between cost 0.75. A sentence about a third person who was not there costs 3.25 in the middle and 10.51 at the start, where the answer is lost in 60% of the prompts: the same sentence, three times the effect, by where it stands.

The four cases, by where the sentence stands and which of the pair gave:

| `C was at home.` | giver | L5H1 looks at C | at the answer | right name wins | score |
|---|---|---|---|---|---|
| first sentence | second of the pair | 0.79 | 0.11 | 0 of 40 | -7.62 |
| first sentence | first of the pair | 0.23 | 0.43 | 32 of 40 | 2.56 |
| before the last sentence | second of the pair | 0.11 | 0.74 | 40 of 40 | 7.21 |
| before the last sentence | first of the pair | 0.27 | 0.46 | 28 of 40 | 2.27 |

The share of prompts lost follows the share of L5H1's attention that C receives. In the case that is always lost L5H1 writes -6.08 of the -7.62; with L5H1 replaced by its mean the score is -0.43, with L4H4 replaced it stays at -7.16. L4H4 still looks at the giver (0.81 to 0.85 in all four cases): the message "who gave" arrives intact. The error is in the last step, which takes a name that is not the giver without regard to who was at the place.

So the answer to "does this sentence matter" depends on where it stands, and the reason is one head's choice among earlier names.

`three-people.json` asks what that choice is. With three people at the place (`A, B and C went to the park. S gave the ball to`, 40 prompts for each giver):

| who gave | L5H1 looks at the first name | at the second | at the third | the model continues with |
|---|---|---|---|---|
| the first | (the giver) 0.10 | 0.21 | 0.51 | the third in 85% |
| the second | 0.19 | (the giver) 0.13 | 0.50 | the third in 90% |
| the third | 0.67 | 0.18 | (the giver) 0.02 | the first in 88% |

Two explanations held before this study, "the first name of the text" and "the name next to the giver's first mention"; each fails one row. One order fits these three rows and the four cases above: a name that follows `and`, then the first name of the text, then any other. Formed after the fact, it had predicted nothing, so the next experiment put it at risk: with a comma in place of `and` the order says that the first name is taken whenever it did not give. It was: with the second person as giver L5H1 looks at the first name with 0.54 and at the third with 0.11, and the first name wins in 88% of the prompts where the third had won in 90%.

Patching the `and` version from the comma version then gives the path of that one word: all of the difference is at `and` at the input of layer 0; L0H2 moves it to the name that follows (0.72 there at the input of layer 1); L1H3 moves it to the giver's second mention (0.62 to 0.77 at the inputs of layers 2 to 4); L4H4 moves it to the last token (0.78). L1H3 looks at the third name with 0.49 with `and` and with 0.45 with a comma, and still carries 0.63 of the difference: where a head looks stayed the same, what it moved changed.

The rounds, with the predictions made before each and how they came out, are on the project's state page (`examples/stories/state.md`).

## Four abilities at three levels

`abilities.json`: four tasks of 40 items. Every item appears under three conditions (plain: the shortest text; long: four plain sentences, or a longer subject, in between; competing: a rival for the answer is added) and twice: alone, and with the deciding fact stated again before the question. The outcome is whether the right continuation beats its rival. `mil behavior profile --records OUT/behaviour.records.jsonl --outcome positive --unit item --usual long` reads the records.

| ability | plain | long | competing | with the fact stated again, competing |
|---|---|---|---|---|
| pronoun: `Tom was at home. Anna had a ball. Anna was happy because` → she | 1.00 | 1.00 | 1.00 | 1.00 |
| who gets it: `C was at home. A and B went to the park. B gave the ball to` → A | 1.00 | 1.00 | 0.40 (0.25 to 0.55) | 0.47 |
| verb number: `The dog near the trees` → was | 1.00 | 1.00 | 0.45 (0.30 to 0.60) | 0.10 |
| whose colour: `A had a red ball. B had a blue ball. A played with the` → red | 0.53 | 0.53 | 0.55 | 0.97 |

Three shapes. One ability holds under every condition. Two are complete until one condition takes more than half away; stating the fact again does not repair them (who gets it: 0.40 to 0.47), and for verb number the added sentence `There was one dog.` makes it worse (0.45 to 0.10). One ability is absent: asked for the colour of the first owner's thing the model is right in 30% of the prompts, for the second owner's in 75%, so it answers with the more recent colour; here the fact stated again supplies the answer (0.53 to 0.97 with the plain text). Over the three conditions `profile` gives the help as 0.43 (0.32 to 0.53) for whose colour, 0.03 for who gets it, 0.00 for pronoun and -0.12 (-0.17 to -0.07) for verb number.

Why the fourth ability is absent can be seen in the same study: the two heads that look at the colour words from the last token, L4H0 and L5H1, give the first colour 0.31 and 0.36 and the second 0.49 and 0.39 when the first owner is asked, and 0.30, 0.39 and 0.52, 0.34 when the second is asked. Where they look does not depend on the owner in the question.

What help adds therefore depends on which shape the ability has. One number for "the model with help" would hide all of this.

The same records give the model's share for the token it prefers of the two against how often that token was right (`mil behavior calibrate --records OUT/behaviour.records.jsonl --confidence confidence --outcome positive`, 960 prompts): 0.92 stated on average, 0.83 right. Where it states 0.98 it is right in 0.88 (794 prompts), at 0.72 in 0.55 (110), at 0.55 in 0.64 (56). The Brier score is 0.135 against 0.142 for always stating the base rate.

## A dictionary, and one feature put to an experiment

`dictionary.json`: a sparse dictionary (1,024 features, 16 active) fitted after layer 2 on 400 stories the model wrote itself (`data/make_corpus.py`; plain text is scored by the mean log-probability of its own tokens, -1.02 here).

| question | operation | measured | reference |
|---|---|---|---|
| how much of the activations does it describe | `dictionary` | 0.84 of the variance, no dead feature | 16 principal components 0.37; an unfitted dictionary 0.23 |
| does the model still work on its reconstruction | `dictionary`, spliced | log-probability -1.25 | unchanged -1.02; the site replaced by its mean -7.41; so 0.96 is kept |
| which features tell a girl's name from a boy's | `features` with `label` | feature 32 separates them by 11.8 spreads; it is active on girls' names, and its direction raises `she`, `hers`, `girl` | |
| does that feature carry the choice between she and he | `clamp` to its value on the counterfactual name | 0.98 of the way from the prompt's score (10.45) to the counterfactual's (-10.47) | random features 0.00; all 1,024 features at once 0.99 |

One feature of 1,024 holds the variable the pronoun depends on, and the experiment says so in both directions: taken away from a girl's name the model writes `he`, given to a boy's name it writes `she`. Among the most frequent features are one active on the full stop that ends a sentence (its direction raises `He`, `It`, `She`) and one on the comma after `One day`. Such readings are names until an experiment like the one above has been run on them (rule `dictionaries-02`); another size or seed gives other features (`dictionaries-04`).

## Attention motifs on random tokens

`head-motifs.json`: 200 sequences of 12 random tokens, each repeated once.

| motif | strongest heads | reference |
|---|---|---|
| previous token | L2H0 0.73, L3H0 0.33 | |
| earlier copy of the same token | L1H2 0.20, L0H5 0.16 | |
| token after the earlier copy (induction) | L5H1 0.06, at most | 0.05 without a repeat |

The two heads that look at an earlier copy on random tokens are the two that look at the giver's first mention in the stories. No head shows induction on random tokens.

The same study reads the weights alone (`weights`): by query composition the link from L4H4 to L5H1 is 0.081, rank 21 of 540 pairs of heads, against 0.059 for random matrices. The intervention showed that this link carries the whole decision; the weights by themselves would not have singled it out.

## Four readings of the same facts, joined

`readings.json`: 80 stories, each read in four orders (the sentence about the absent person first or between; the pair as written or with its names swapped). One reading is right on 0.61 of the stories on average (0.83, 0.88, 0.39, 0.34), the four joined by majority on 0.72, at least one of them on 0.99. `mil behavior team --binary` makes the table from the records of the run; what it says about several agents is in `teams.md`.

## What this adds to the reference models

- The lens stays silent until the last layer, while the probe reads the variable from layer 2 and patching places its use at layer 4. Three instruments, three different layers, each answering its own question.
- A head's attention names a candidate role. L5H1's target was only explained once L4H4 was held at another value and the target moved.
- The gradient estimate of patching agrees with the exact grid at 0.80 to 0.88 here; rule `mechanisms-02` asks for the largest cells to be recomputed exactly.
- The tables that describe an agent's abilities (`levels.md`) and its stated probabilities (`judgement.md`) were filled with a real model's records for the first time.
- A change of context was traced from the text to a count of lost prompts to one head's attention. The same route applies to a record in an agent's context when the model's weights are at hand (`context.md`, `delivery.md`).

## Scope

One checkpoint, one family of sentences per study, 80 to 960 prompts, names that are single tokens. All 19 operations have run on this model. Head names belong to this checkpoint. Whether larger models choose among earlier names in the same way was not measured here.

## Another small model

A catalogue resource with `files` (name, size in bytes, addresses) and a `format` becomes `small:ID`. `src/mil/lab/small.py` holds one converter per format; `llama2c` reads the checkpoints of the llama2.c series.
