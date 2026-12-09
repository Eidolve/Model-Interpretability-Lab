# What people can learn from a model

A model can hold a skill that no person has put into words. Extracting it so that people can practise it is a result in its own right: the one who improves is the person.

## The AlphaZero study

Schut et al. (2025) searched AlphaZero's internal representations for concepts that lie outside human play, filtered them for being teachable, and built positions with solutions for each. Four chess champions, current and former, studied these and improved on the corresponding positions. Earlier work had followed when and where known human chess concepts appear in the network during training.

## The procedure in general

1. **Find concepts the model uses and people do not.** Directions or features that matter for the model's choices (intervene to confirm) and that are poorly predicted by the concepts experts already name.
2. **Filter for teachability.** A concept that another, weaker agent can learn from examples and then apply is a candidate; one that needs the full network is not.
3. **Build exercises.** Cases where the concept decides the right action, with the model's choice and its consequence.
4. **Measure the learner.** The same kind of case before and after, with cases for unrelated concepts as reference.

## Where this applies

- Game playing and planning, where the model exceeds experts.
- Design and optimisation: what a strong optimiser attends to in a configuration that practitioners overlook.
- Reading data: which features of a spectrum, an image or a trace a strong classifier uses that experts do not name.
- Research conduct: which situations lead a strong research agent to make a separating experiment (`research-agents.md`), turned into cases for people and for other agents.

## What to state

The concept in words and by its cases; the experiment showing the model uses it; the size of the learner's improvement and on how many people; and what the concept does not cover.
