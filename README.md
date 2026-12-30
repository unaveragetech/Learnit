# Learnit

Self-taught students, measured honestly.

Learnit runs a teaching loop: student models answer multiple-choice
questions, teachers vote on the questions each student got wrong, the
student retrains on **those teacher-corrected failures plus a replay
sample of questions it already answers correctly**, and progress is
measured on a **held-out set the student never trains on**. A
validation split carved from the train pool selects which generation's
checkpoint to keep, so a later oscillating generation cannot give back
an earlier peak. Multiple students with different profiles learn side
by side, every attempt is logged to a SQLite memory, and a leaderboard
plus a head-to-head competition phase rank them on held-out accuracy.

Built and maintained by Jesse.

## The loop

```
                 +-------------------+
                 |  train questions  |   (procedural tasks or your JSONL)
                 +---------+---------+
                           |  carved into fit + validation
                           |  (--val-fraction, default 0.2)
   generation 0: baseline  v
                 +-------------------+      fit failures only
                 | student answers   | ------------------+
                 +-------------------+                   v
                           ^                  +---------------------+
                           |                  | teachers vote       |
                 +-------------------+        | (oracle + optional  |
                 | retrain on        | <----- |  LLM teacher,       |
                 | corrections +     |        |  letter-normalised) |
                 | replay of correct |        +---------------------+
                 +-------------------+
                           |
              +------------+-------------+
              v                          v
   +-------------------+      +-------------------+
   | validation acc.   |      | held-out accuracy |
   | picks the best    |      | (headline metric; |
   | checkpoint to keep|      |  never trained on,|
   +-------------------+      |  never selected on)|
                              +-------------------+
```

The train pool is split into a **fit** split and a **validation**
split (`--val-fraction`, default 0.2 — with `--train-size 270` that is
fit 216 / val 54). Corrections come only from fit-split failures. Each
generation trains on those corrections **plus replay**: a seeded sample
of fit examples the student already answers correctly, up to
`--replay-ratio` (default 1.0) times the correction count, shuffled
together. Failure-only training oscillated in the measured runs below;
replay anchors what the student already knows.

**Checkpoint selection:** validation accuracy is measured at the
baseline and after every generation, an in-memory snapshot of the
best-validation generation is kept, and that checkpoint is restored at
the end before the final held-out evaluation and competition. The
leaderboard records the selected generation and best validation
accuracy. `--no-checkpoint-selection` keeps the last generation
instead (the old behaviour). Early stopping uses fit accuracy.
Neither selection nor early stopping touches the held-out set.

Reflection is structured: each error is categorised
(`wrong_operation`, `off_by_one`, `sign_error`, `parity_error`,
`sequence_step_error`, `magnitude_error`, ...) using the verified answer
and worked solution, and stored with its rationale in the memory DB.

## Quickstart (core, NumPy only)

```bash
pip install -r requirements.txt
python -m learnit --seed 42 --generations 5
# or, using the original filename:
python learnit.py --seed 42 --generations 5
```

Outputs land in `outputs/`: `results.json`, `leaderboard.json`,
`student_profiles.json`, `accuracy_history.csv`, `student_memory.db`
(SQLite log of every attempt and teacher vote), and
`accuracy_plot.png` if matplotlib is installed (it degrades gracefully
without it; the CSV is always written).

Useful flags: `--students 1-3`, `--train-size`, `--heldout-size`,
`--threshold` (early-stop fit accuracy), `--val-fraction` (validation
share of the train pool, default 0.2), `--replay-ratio` (replayed
correct examples per correction, default 1.0; 0 = failure-only),
`--no-checkpoint-selection`, `--dataset PATH` (custom JSONL, below),
`--hf-model MODEL_ID`, `--save-checkpoints` (off by default — no full
model dump every generation; the selection snapshot is in memory).

### Measured smoke run (pre-fix recipe)

Real output from this code **before** the replay + checkpoint-selection
fix, fixed seed, oracle teacher only. Kept as the baseline the fix is
measured against; new-recipe results follow below and in the HF
section:

```
$ python -m learnit --seed 42 --generations 5 --train-size 270 --heldout-size 135
train=270 heldout=135 seed=42 teachers=['oracle'] students=['ada-linear', 'babbage-mlp', 'curie-coarse']

ada-linear:    gen 0 heldout=0.222 -> gen 1 heldout=0.978 (198 corrections, early-stopped)
babbage-mlp:   gen 0 heldout=0.081 -> gen 1 heldout=0.985 (234 corrections, early-stopped)
curie-coarse:  gen 0 heldout=0.370 -> gen 5 heldout=0.948 (best 0.970 at gen 4)

Runtime 4.4s for the loop on a small CPU VM.
```

Chance is 0.25. Held-out questions were never trained on; in that run
training used only teacher-corrected failures from the 270-question
train split (no fit/val carve-out, no replay, no checkpoint selection).

With the new recipe (replay + validation checkpoint selection), a
local NumPy run finished at held-out 0.978 (ada-linear), 0.993
(babbage-mlp) and 0.970 (curie-coarse), all three selected at
generation 1 — no oscillation to ride out, unlike curie-coarse's
pre-fix five-generation path above.

Honest scope of that result: the NumPy students score each choice from
engineered relation features (closeness of the choice to x+y, x-y, x*y,
the next sequence term, parity, relative magnitude, ...), interacted
with the task kind. They must learn *which relation each kind of
question asks for*, starting from random weights. That proves the
teaching loop end to end — disjoint splits, teacher-corrected training,
held-out measurement — it does not prove language-model ability. For
that, use the Hugging Face student below.

## Tasks and custom data

Built-in tasks are procedurally generated and verifiable, each with a
worked solution: addition, subtraction, multiplication, arithmetic
sequences, even / multiple-of-3, greater-than, largest, smallest.
Train and held-out splits are deduplicated before splitting, so no
question appears in both; the fit/validation carve-out inside the train
pool is likewise disjoint.

Bring real data as JSONL, one object per line:

```json
{"question": "What is 2 + 2?", "choices": ["3", "4", "5", "6"], "answer": "B", "explanation": "2 + 2 = 4."}
```

`answer` may be a letter, a 0-based index, or the exact choice text.
Exact duplicates are dropped so they cannot leak across splits.

```bash
python -m learnit --dataset my_questions.jsonl --train-size 800 --heldout-size 200
```

## Teachers

1. **Oracle teacher** (always on): ground truth plus the worked
   solution. Corrections are checkable, not another model's opinion.
2. **LLM teacher** (optional): any OpenAI-compatible chat endpoint,
   configured purely by environment variables, called once per failed
   question. Its reply is normalised to a choice letter before voting.

```bash
export LEARNIT_TEACHER_BASE_URL="https://your-provider.example/v1"
export LEARNIT_TEACHER_API_KEY="..."
export LEARNIT_TEACHER_MODEL="your-model-id"
python -m learnit
```

Voting is majority over normalised letters; ties go to the earliest
teacher (the oracle is listed first), and every split vote is logged as
a disagreement in the memory DB. If the env vars are unset, the LLM
teacher is simply absent and the run proceeds with the oracle alone.
Use `--no-llm-teacher` to ignore them explicitly.

## Hugging Face student (real LLM self-teaching)

Adds a causal-LM student that answers by comparing the A/B/C/D token
logits (not by generating text), and fine-tunes with label masking so
loss lands only on the answer letter — on teacher-corrected failures
plus replayed examples it already answers correctly. Pad-token
handling is explicit, imports are lazy (the core runs without torch),
checkpoints are saved only with `--save-checkpoints`, and validation
checkpoint selection keeps one in-memory CPU copy of the
best-validation generation's weights.

```bash
pip install -r requirements-hf.txt
python -m learnit --students 1 --hf-model EleutherAI/gpt-neo-125M \
    --dataset my_questions.jsonl --train-size 800 --heldout-size 200 \
    --generations 3 --save-checkpoints
```

On Colab: clone the repo, `pip install -r requirements-hf.txt`, pick a
GPU runtime, and run the same command with a model that fits your GPU.
Start small (125M-1B) — the loop fine-tunes on failures every
generation, so model size is paid for repeatedly.

Status: this path has been **executed end to end on Colab four
times** (Tesla T4, torch 2.14.1+cu130, transformers 5.24.1, seed 42,
oracle teacher). Runs 1-3 used train pool 270 / held-out 135 and
3 generations; runs 1 and 2 used identical pre-fix config, only the
base model changed, and run 3 kept run 2's model and turned on the
recipe fix (replay + checkpoint selection), which carves the train
pool into fit 216 / validation 54. Run 4 scaled that recipe up:
train pool 1350 (fit 1080 / validation 270), held-out 270,
6 generations. Chance is 0.25. The NumPy student in runs 1-3 went
0.222 -> 0.978 held-out (selected gen 1); in run 4 it went
0.259 -> 0.970 (selected gen 1, val 1.000).

Run 1 — `EleutherAI/gpt-neo-125M` (commit `964e50b`, 197s):
**did not learn.**

```
hf-student (EleutherAI/gpt-neo-125M):
  held-out accuracy  gen 0: 0.311  gen 1: 0.215  gen 2: 0.311  gen 3: 0.207
  train accuracy     gen 0: 0.241  gen 1: 0.311  gen 2: 0.244  gen 3: 0.674
  corrections        205 / 186 / 204 per generation
  training loss      1.194 / 1.177 / 0.925
competition: ada-linear vs hf-student 105-1 (both correct 27, neither 2)
```

Held-out accuracy ended below both its own baseline and chance
while train accuracy rose to 0.674: failure-only full fine-tuning
of a 125M base on this setup overfits the corrections and
forgets, rather than generalising.

Run 2 — `Qwen/Qwen2.5-0.5B-Instruct` (commit `7a1604d`, 343s):
**learned, then oscillated.**

```
hf-student (Qwen/Qwen2.5-0.5B-Instruct):
  held-out accuracy  gen 0: 0.296  gen 1: 0.622  gen 2: 0.511  gen 3: 0.585
  train accuracy     gen 0: 0.263  gen 1: 0.807  gen 2: 0.607  gen 3: 0.863
  corrections        199 / 52 / 106 per generation
  training loss      0.859 / 0.552 / 0.267
competition: ada-linear vs hf-student 53-0 (both correct 79, neither 3)
```

Note the baseline: 0.296 held-out is near chance even though the
model is instruction-tuned, because scoring uses a plain prompt
with no chat template and compares A/B/C/D letter logits. The
gain to a 0.622 peak at generation 1 came from the teaching
loop. But later failure-only generations oscillate (gen 2 dips
to 0.511, final 0.585): each round trains only on current
failures, which disturbs what earlier rounds fixed.

Run 3 — `Qwen/Qwen2.5-0.5B-Instruct` with the recipe fix
(commit `b87d95d`, 323s): **learned further, and stayed there.**
Replay of already-correct fit examples alongside corrections
(`--replay-ratio 1.0`) and validation-based checkpoint selection
(validation carved from the train pool, never the held-out set;
best-validation generation restored at the end) are on by default.

```
hf-student (Qwen/Qwen2.5-0.5B-Instruct, replay + selection):
  gen 0: fit=0.264 val=0.259 heldout=0.296 corrections=0   replay=0
  gen 1: fit=0.972 val=0.759 heldout=0.733 corrections=159 replay=57 loss=0.766
  gen 2: fit=0.898 val=0.704 heldout=0.681 corrections=6   replay=6  loss=0.014
  gen 3: fit=0.958 val=0.741 heldout=0.763 corrections=22  replay=22 loss=0.011
  selected generation 1 (best val=0.759) -> final heldout=0.733
  best heldout observed 0.763 at gen 3
competition: ada-linear vs hf-student 35-2 (both correct 97, neither 1)
```

Final held-out 0.733, against run 2's peak 0.622 and final 0.585
on the same seed and pool sizes. Replay is the big win: fit
accuracy hit 0.972 after one generation and corrections collapsed
159 -> 6 -> 22, instead of run 2's recurring 199 / 52 / 106 —
anchoring what the student already knows stops each round from
disturbing the last. Note the fit set here is smaller (216 of the
270 pool, the rest held back as validation), so run 3 learned
from fewer training questions than runs 1-2 and still finished
higher.

Checkpoint selection's role is narrower, and this run shows its
cost as well as its point. Selection picked generation 1
(val 0.759) over generation 3 (val 0.741), even though gen 3 had
the best held-out accuracy (0.763): with only 54 validation
questions, val is noisy, and selection cost about 0.03 held-out
here. That is the honest trade — selection protects against
regression (run 2 would have kept its 0.622 peak instead of
ending at 0.585), it does not find the held-out optimum, and
held-out accuracy was never used for selection. Freezing most
layers or LoRA instead of full fine-tuning, and lower learning
rate with batched training, remain future work.

Run 4 — `Qwen/Qwen2.5-0.5B-Instruct` scaled up
(commit `618ec84`, 1818s): **scale helped, then it plateaued.**
Same recipe as run 3, five times the train pool (1350: fit 1080 /
validation 270), held-out 270, 6 generations.

```
hf-student (Qwen/Qwen2.5-0.5B-Instruct, replay + selection, scaled):
  gen 0: fit=0.282 val=0.259 heldout=0.304 corrections=0   replay=0
  gen 1: fit=0.958 val=0.856 heldout=0.815 corrections=775 replay=305 loss=0.769
  gen 2: fit=0.952 val=0.822 heldout=0.822 corrections=45  replay=45  loss~0.01
  gen 3: fit=0.934 val=0.874 heldout=0.859 corrections=52  replay=52  loss~0.01
  gen 4: fit=0.958 val=0.841 heldout=0.837 corrections=71  replay=71  loss~0.01
  gen 5: fit=0.951 val=0.878 heldout=0.815 corrections=71  replay=71  loss~0.01
  gen 6: fit=0.967 val=0.830 heldout=0.867 corrections=53  replay=53  loss~0.01
  selected generation 5 (best val=0.878) -> final heldout=0.815
  best heldout observed 0.867 at gen 6
competition: ada-linear vs hf-student 49-7 (both correct 213, neither 1)
```

Scale helped where it should: generation 1 already reached
held-out 0.815, against run 3's gen-1 0.733, and final held-out
0.815 against run 3's 0.733. After that, generations 2-6
oscillate around roughly 0.84 (0.822 / 0.859 / 0.837 / 0.815 /
0.867) with no clear upward trend. Once corrections collapse
(775 in gen 1, then 45-71 per generation at loss ~0.01), more
generations on the same pool mostly reshuffle which questions
are wrong rather than teaching much new.

Checkpoint selection again picked a generation that was not the
held-out best: gen 5 (val 0.878, held-out 0.815) over gen 6
(val 0.830, held-out 0.867), costing about 0.05. The val/held-out
ranking mismatch persists even at val n=270, five times run 3's
validation size. Selection remains regression insurance, not an
optimiser, and held-out accuracy was never used for selection —
the mismatch is reported here rather than tuned away.

Read honestly, this is one seed on procedural tasks: a negative
result at 125M, a positive-but-oscillating result at 0.5B, a
better, stable result at 0.5B once replay and selection are on,
and a higher plateau at 0.5B with five times the data and twice
the generations. It shows the loop can teach a capable-enough
base model; it is not a general claim about LLM self-teaching.

## Students and profiles

| Student | Architecture | Profile knobs that actually do something |
| --- | --- | --- |
| `ada-linear` | linear choice scorer | full feature view, lr 0.5, 40 epochs |
| `babbage-mlp` | small MLP scorer | full feature view, lr 0.3, 60 epochs |
| `curie-coarse` | linear choice scorer | relations-only view, lr 0.5, 40 epochs |

Profiles keep the original style/tone/strategy fields, but each now
maps to a real setting (feature view, learning rate, epochs).

## Project layout

```
learnit.py                  entry-point shim (original filename)
learnit/
  tasks.py                  procedural tasks, splits, JSONL loader
  teachers.py               oracle + LLM teacher, voting
  reflection.py             error categorisation
  memory.py                 SQLite attempt/vote log
  engine.py                 the teaching loop, leaderboard, competition
  cli.py                    command-line interface
  students/
    base.py                 common student interface + profiles
    numpy_student.py        NumPy linear/MLP students (runnable proof)
    hf_student.py           Hugging Face causal-LM student (lazy imports)
tests/test_learnit.py       30 unit tests, stdlib unittest
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Covers split disjointness (including fit/val/held-out), JSONL
loading/dedup, teacher voting and letter parsing, reflection
categories, NumPy student learning, replay composition, checkpoint
selection restoring the best-validation generation, snapshot/restore
round-trips, Hugging Face pure-logic helpers, CLI recipe flags, and a
full engine run.

## What changed from the original script

The first version had the right shape and none of the measurement:
fake questions with random answers, random "local teachers", two large
teacher models reloaded per failed question, voting over unnormalised
strings, reflection as a length check, and retraining on the same test
set it evaluated on. This rebuild keeps the concept — multi-student,
multi-teacher voting, reflective retraining on failures, profiles,
memory, leaderboard, competition — and makes every number in it mean
something.

## Limitations

- Procedural tasks are a starting domain, not a benchmark. Real claims
  need real data via `--dataset`.
- NumPy students use engineered features (see above); they validate
  the loop, not LLM learning.
- The HF student path runs end to end (verified on Colab, see
  above), with split results across four runs: negative on
  gpt-neo-125M (held-out 0.311 -> 0.207, below chance), positive
  but oscillating on Qwen2.5-0.5B-Instruct pre-fix (0.296 -> peak
  0.622 at gen 1, final 0.585), better with replay + checkpoint
  selection on the same model (final 0.733, best observed 0.763,
  from a smaller 216-question fit set), and higher again scaled
  up (train pool 1350, 6 generations: final 0.815, best observed
  0.867, plateauing around 0.84 after gen 1). Single seed,
  procedural tasks, plain-prompt letter-logit scoring — not a
  general claim.
- Checkpoint selection is only as good as the validation split,
  and validation ranking does not always match held-out ranking:
  in run 3 (val n=54) selection picked gen 1 (val 0.759,
  held-out 0.733) over gen 3 (val 0.741, held-out 0.763),
  costing about 0.03; in run 4 (val n=270) it picked gen 5
  (val 0.878, held-out 0.815) over gen 6 (val 0.830, held-out
  0.867), costing about 0.05. Selection is regression insurance,
  not an optimiser. Held-out accuracy is still reported per
  generation, and the selected generation is recorded, so this
  stays visible rather than hidden.
- Training on current failures alone oscillates: fixing one error
  class can disturb another (run 2). Replay damped that in run 3,
  but run 4 shows a plateau: once corrections collapse, extra
  generations oscillate around a level instead of climbing. That
  is why held-out accuracy is reported per generation rather than
  only at the end.
- No license file yet.
