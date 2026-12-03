[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/andikaprp/makefun-nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/andikaprp/makefun-nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# makefun-nonogram-solver-01

A nonogram solver: exact line solving by automaton DP over block placements, loopy belief propagation over row and column factors, LNS repair of the rounded grid, consensus probing, and an exact core search - all under deterministic work budgets, so two runs of the program write byte-identical answers.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/puzzle.txt> MAKEFUN_OUTPUT_DIR=<out> node main.ts
```

Node 22, standard library only. Answers land as `<out>/<id>/solution.txt`, one grid a puzzle, `#` filled and `.` empty.

---

<sub>Entered on [make.fun](https://make.fun/?ref=mpexab2s&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
