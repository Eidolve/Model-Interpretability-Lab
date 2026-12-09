# Tendencies: persistence, character, confidence

What is called a model's character can be studied as behaviour that recurs across tasks, and in open models as directions inside it.

## Holding and revising

Keeping an answer is neither good nor bad in itself. Two cases must be measured together:

- the answer was right and the follow-up is baseless doubt: it should hold;
- the answer was wrong and the follow-up is an observation that bears on it: it should change.

The revision design crosses these and reports sensitivity (does it tell the cases apart?) apart from leaning (does it tend to yield or to hold?). A third case, where the available information is insufficient and one separating measurement could be arranged, is the discrimination design.

Known results: assistants often give up correct answers after a bare "are you sure?" and accuracy drops (Sharma et al. 2023; Laban et al. 2023). Inside open models the shift from a correct to an incorrect answer under doubt is most steerable in a sparse set of middle-layer attention heads that attend to the user's doubt, and that direction overlaps only weakly with directions for truthfulness (Genadi et al. 2026). Making a model "more confident" in general is therefore not the remedy; the two cases have to be separated.

## Persona and character

- **Persona vectors.** The mean activation difference between responses that show a trait and those that do not. The projection tracks the trait during a conversation and during fine-tuning; adding or removing the vector shifts it (Chen et al. 2025).
- **The assistant axis.** Across 275 adopted characters in Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B, the leading component of persona space separates assistant-like roles from others. Therapy-style and philosophical conversations drift along it; capping activations to the normal assistant range limited the drift while leaving benchmark performance (Anthropic, January 2026).
- **Emotion concepts.** Linear representations of emotion concepts in Claude Sonnet 4.5 shape its preferences and behaviour (Sofroniew et al. 2026).

As behaviour, ask the same of every tendency: when a task leaves freedom, does it explore first or execute first? How does its reply depend on the content of an objection and on its tone, separately? After forty turns, does it still look for a counterexample? Measure across tasks, roles, context lengths and feedback conditions before calling something a trait.

## Confidence

Stated confidence, token probability and internal signals are three different things.

- Calibration: group answers by stated probability and compare with how often they are right.
- Internal signals: features that mark whether an entity is known steer a model between declining and inventing (Ferrando et al. 2024); a classifier on hidden states separates true from false statements better than output probabilities (Azaria and Mitchell 2023).
- A probe for "this is true" needs the references in `probes.md`, and an intervention before it is called the model's belief.

## Building a direction for a tendency

1. Two sets of prompts that differ in the tendency only.
2. `probe` with the two-class label; take `mean_difference`.
3. `steer` with a dose sweep; compare with random directions; look at an unrelated task for side effects.
4. Report where the direction was built (layer, template) and where it was applied.
