# Speech, time series and policies

## Speech and audio

Encoders of speech models carry phonetic, speaker and language information at different depths. Probe along time with labels given per frame; patch between two utterances that differ in one property (speaker, a word, the language) at one layer and time span. Keep frames and labels matched exactly: a probe one frame late reads the wrong thing.

## Time-series forecasting

Two routes.

- **Architectures that decompose by design.** N-BEATS outputs trend and seasonality blocks; Temporal Fusion Transformers give variable selection weights and attention over time. Read these as the model's own statement, and confirm with an intervention: remove a variable or a time span and see the forecast change as the weights suggest.
- **Post hoc.** Input attribution over time and variables (integrated gradients with a baseline that makes physical sense, such as the series' mean); probes for known latent states (regime, phase, a hidden operating condition); patching a segment of the history from another series.

What a forecast depends on is often a measurement question: a model that leans on the sensor index or the hour of logging is describing the data collection (`shortcuts.md`).

## Policies and game-playing networks

A policy maps a state to an action; the interesting internal quantities are about the future.

- **Look-ahead.** In a chess network, activations on the squares of future moves are causally important and a probe predicts the move two turns ahead.
- **Concepts.** Probes follow when human chess concepts appear in AlphaZero during training; concepts outside human play have been extracted and taught to people (`teaching.md`).
- **Vision of an agent.** Attribution and feature visualisation on a game-playing agent tied failures to features it hallucinated.

Procedure for a policy:

1. Choose states that differ in one fact about the future (a threat exists or not, a reward is reachable or not).
2. `probe` for that fact; then `interchange` or patch and see whether the action changes.
3. For recurrent policies, patch the hidden state at one time step and follow the consequences.
4. Compare the action distribution, not only the chosen action: a change in the runner-up's probability is an effect too.

## Language-model agents

Their decisions are covered in `trajectories.md` and `decisions.md`. The same caution holds for every policy: a value or an outcome that can be read from the activations is not thereby what the policy acts on.
