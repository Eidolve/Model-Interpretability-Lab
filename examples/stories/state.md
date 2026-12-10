# State of the project

Rewrite this page when a round ends. It is what a later session, another agent or a person continues from.

## Goal
How the story model chooses the name after `... gave the ball to`, which changes of the text make that choice fail, and what the same instruments show about the rest of the model.

## How the work is done
A person and the agent work together. The person sets the goal and judges at decision points; the agent brings options, their costs and its own choice.

## Known
Each item with the result that established it (study, task, number, reference).

1. The model names the person who did not give: score 9.88 (9.18 to 10.54), 120 of 120 prompts; on the counterfactual -10.04 (`indirect-object`, `behaviour`).
2. Three steps carry it. L1H2 and L0H5 look from the giver's second mention at its first (0.74, 0.77; equal attention 0.10). L4H4 looks from the last token at the giver (0.89) and carries who gave: patching 0.98, direct share 6%. L5H1 looks at the other name (0.81) and writes it: direct share 76%. Without the three heads the score is 0.65; random sets of three heads cost 2.39 on average (`indirect-object`: `at-giver`, `looks-second`, `route`, `direct`, `together`).
3. L4H4 sets where L5H1 looks: held at its counterfactual value, the score is -9.63 and L5H1 looks at the other name with 0.71 (`indirect-object`: `held`, `looks-held`).
4. "Who gave" can be read at the last token from layer 2 (probe 1.00; shuffled labels 0.5) and is taken from there only after layer 4 (patching at the last token: 0.00 before the input of layer 5) (`giver-variable`: `read`, `used`).
5. Other words for the same facts move the score by less than one logit, 397 of 400 answers stay; other facts are followed in 160 of 160; eight plain sentences in between cost 0.75 (`context-variants`, `behaviour`).
6. One sentence about a person who was not at the place changes the answer in 15% of the prompts when it stands before the last sentence and in 60% when it stands first. The share lost follows L5H1's attention to that person (0.11 to 0.79); L4H4 still looks at the giver (0.81 to 0.85) (`context-variants`: `looks-...`, `direct-lost`, `without-lost`).
7. Of four abilities, pronoun holds under every condition (1.00); who gets it and verb number are 1.00 until a rival is present (0.40, 0.45); whose colour is absent (0.53) and is supplied by the fact stated again (0.97) (`abilities`, with `mil behavior profile`).
8. One dictionary feature of 1,024 after layer 2 carries the choice between she and he: 0.98 of the way when set to its counterfactual value; random features 0.00, all features 0.99 (`dictionary`: `who`, `one`).
9. No head shows induction on random tokens (0.06 at most; 0.05 without a repeat) (`head-motifs`).
10. With three people at the place (`A, B and C went to the park. S gave the ball to`) L5H1 takes the name after `and` when that person did not give (0.51 and 0.50, against 0.21 and 0.19 for the other remaining name), and the first name when the person after `and` gave (0.67 against 0.18). The model's answer follows: the later of the two remaining names wins in 85% and 90% of the prompts in the first two cases, the earlier in 88% in the third (`three-people`).

11. The preference for the third name belongs to the word `and`. With a comma in its place (`A, B, C went ...`) and the second person as giver, L5H1 looks at the first name with 0.54 and at the third with 0.11, and the first name wins in 88% of the prompts; with `and` the third wins in 90% (`three-people`: `behaviour`, `looks-comma-second`).
12. The path of that word, by patching the `and` version from the comma version: at the input of layer 0 the whole difference is at `and`; L0H2 moves it to the name that follows (attention 0.75 from that name to `and`; 0.72 of the difference is at the name by the input of layer 1); L1H3 moves it to the giver's second mention (0.62 to 0.77 there at the inputs of layers 2 to 4); L4H4 moves it to the last token (0.78 at the input of layer 5). By head: L0H2 0.72, L1H3 0.63, L4H4 0.63, L5H1 0.95. L1H3 looks at the third name with 0.49 with `and` and 0.45 with a comma: where it looks is the same, what it carries differs (`three-people`: `route`, `at-third-name`, `at-giver-and`, `at-giver-comma`).
13. The same story read in four orders is answered rightly by one reading on 0.61 of 80 stories (0.83 and 0.88 with the absent person's sentence in between, 0.39 and 0.34 with it first), by the majority of the four on 0.72, by the reading that did best on the other half of the stories on 0.88, by at least one on 0.99. Two readings are wrong on the same story at a rate of 0.131; independent errors would give 0.135 (`readings`, with `mil behavior team`).

## Explanations still open
Each with the experiment that would separate it from the others.

- What L5H1 chooses among several names that are not the giver. One order fits the cases measured: a name that follows `and` first, then the first name of the text, then any other name. It was formed after seeing seven cases and has since predicted one result that came out as predicted (the comma version). The pair written apart (`A went to the park with B`) and a name after `and` in a later sentence would put it at risk again.
- Whether the copy of "who gave" that a probe reads at the last token after layer 2 has any use. Removing the heads that write it there and reading the later layers would say.

## Ruled out
Each with the result that ruled it out.

- "One head copies the name and nothing else matters": L4H4 carries 0.98 by patching while writing 6% (`indirect-object`).
- "The model answers from a record of who was at the place": a person who was at home is named in up to 60% of the prompts (`context-variants`).
- "Plain text in between weakens the choice": eight sentences cost 0.75 of 7.98 (`context-variants`).
- "The model ties a colour to its owner": 0.53 under every condition, and the heads that look at the colours do so in the same way whichever owner is asked (`abilities`).
- "L5H1 takes the first name of the text": with three people and the second as giver, the first name receives 0.19 and the name after `and` 0.50 (`three-people`).
- "L5H1 takes the name next to the giver's first mention": with the third as giver, the neighbouring name receives 0.18 and the first name 0.67 (`three-people`).

## Predictions
Written before the experiment; the outcome added afterwards.

- The score falls steadily as plain sentences are put in between. Outcome: no; 2 sentences raise it by 0.29, 8 lower it by 0.75.
- L4H4 held at its counterfactual value turns L5H1 to the other name. Outcome: yes; 0.81 on the answer became 0.71 on the other name.
- From the weights alone, the query composition of L4H4 into L5H1 stands out among all pairs. Outcome: no; rank 21 of 540 (0.081, random matrices 0.059).
- Stating the deciding fact again repairs "who gets it" when a rival is present. Outcome: no; 0.40 became 0.47, and for verb number the added sentence lowered the result from 0.45 to 0.10.
- The choice between she and he is spread over several dictionary features. Outcome: no; one feature moved 0.98, six together 0.98.
- With three people, the first name of the text is taken whenever it did not give, and the nearer name when it did. Outcome: right in one case of three (third as giver: 0.67 on the first name); with the second as giver the name after `and` was taken, and with the first as giver the farther name.
- Without `and` the first name is taken whenever it did not give. Outcome: yes; 0.54 and 0.63 on the first name with the second and the third person as giver, and the first name wins in 88% and 85% of the prompts.

## Not run
What a reader might assume was done and was not.

- Other seeds of the row generators and other sentence shapes: each study has one family of sentences.
- Patching the path from L4H4 into L5H1's queries, keys and values one by one.
- The original C program of the model beside the converted checkpoint; a unit case compares the conversion with an independent forward pass.
- Any other model. Nothing here says whether larger models do the same.

## Next
One question and the one experiment for it.

What makes the first name of the text the second choice? Patching between a text whose first sentence holds one name and a text where another sentence comes first, by position and head, as was done for `and`. Prediction: a head of layer 0 or 1 marks the first name through its distance from the start token.
