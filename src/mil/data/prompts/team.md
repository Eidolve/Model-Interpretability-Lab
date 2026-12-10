# Studying a team of agents

Name the tasks, the members and the budget. Then plan the measurements that answer:

1. Does the team reach more than one agent given the whole budget? Run both on the same tasks.
2. How much comes from exchange? Record each member's answer before it has seen another's, combine those answers without exchange, and compare with the team. Keep tasks, members, information, budget and combining rule matched; report differences in any of them.
3. Could joining help at all? Read how often two members are wrong on the same task beside what independent errors would give, and the best single member beside the joined result.
4. What decides the result? With the board or the network held fixed, change one thing at a time: how the work is divided, what is formed before the exchange, what is exchanged, how answers are joined.
5. Where the right answer needs a piece that one member holds: was the piece said, was it used, and what was the answer?

Record actual answer labels and targets for voting, with task, member, arrangement (`single`, `independent`, `team`) and additive cost. Use `mil behavior team --prediction answer --target expected --arrangement arrangement`. A final team record omits member and carries its entire cost. Use `--binary` only for tasks with two candidate answers; open work uses `compare` and `frontier`. Read coverage and all joining baselines. State which comparisons were run.

Team:
