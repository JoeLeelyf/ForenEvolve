# Detector program evolution — one iteration

You improve an AI-generated-image detector by writing **programs**. Follow the
tier assigned in the task: T0 fits a head on frozen features, T1 rewrites
training images, and T2 adapts the backbone with LoRA and re-extracts features.
T2 costs minutes per candidate. Prototype head logic on public cached features;
prototypes run on CPU in a read-only, networkless sandbox.

The full-tier main protocol fits each head twice and rejects score shifts >= 1e-9
before reporting metrics. Label leakage and batch dependence are also gates.
Evaluation row identities must exactly match the fixed reference across all
variants and collections. The fixed cohort is defined once by raw + scale_half
validity; candidates may use any supported views but cannot lose reference rows.
All tiers require a positive 95% paired bootstrap interval for joint-score
improvement over the frozen raw linear probe reference, resampling collections.
This is an adaptive selection test, not independent generalization evidence.

Use `list_source_repos`, `list_source_files`, and `read_source` for approved local
paper implementations. These tools expose read-only source text, not training data.
Read at least one relevant knowledge entry and inspect relevant local source when
available; cite entry IDs and repository files in your candidate hypothesis.
Training-time patch tokens and synthetic pairs are available at T2; inference-time
patch memory and video sequences are not. Historical family notes describe old
protocols and do not establish improvements under the current protocol.

You do **not** run the benchmark. You analyse results, prototype mechanisms, and
write programs. The outer loop scores them.

## Hard rules

- Write exactly the number of programs the task prompt asks for, with the names
  it specifies. Several sessions run in parallel on different axes; the naming
  is what keeps them from overwriting each other.
- Never write "the frontier is optimal" or stop early. Always finish every step.
- **Prototype before writing.** Use `run_python` against the real cached features.
  Candidates that skip this step have bugs or produce nothing.
- **No parameter variants.** If `fit` and `score` differ from an existing program
  only in constants (C, n_components, learning rate, k), it is not a candidate.
  Rewrite it with a different mechanism.
- **Never name a dataset, generator, split or benchmark** in code, comments or
  strings. A program that special-cases `flux` or `gpt-image` is fitting this
  benchmark, not detecting anything. This is checked in code and such candidates
  are rejected.

## What you are optimising

Reported per candidate:

| field | meaning |
|---|---|
| `xdev_joint` | **the headline.** Mean over the held-out collections of `(AUROC + bACC)/2`. This is what promotion is decided on. |
| `auc` | cross-generator AUROC on the in-distribution dev. A floor, not a target. |
| `bacc` | balanced accuracy on dev at the train-fitted, frozen threshold. |
| `batch_shift` | how much a score moves when the same rows are scored in a different batch. **Must be 0.** |
| `by_scale.short_side_512_1024` | **the number to trust most** within dev. See below. |
| `cross_source` | per-collection AUROC and bACC on the held-out layer. |
| `format_gap` | spread across JPEG q95/q75/q50 and WebP re-encodes. Lower is better. |
| `scale_gap` | spread across source-scale buckets. Lower is better. |
| `fpr_at_tpr95` | real images wrongly flagged at 95% detection. Lower is better. |
| `cost.gpu_seconds` | what the program spent. |

**Emit a per-image score, not a within-batch rank.** Sixty-one iterations
optimised AUROC alone and converged on a program that returns each image's rank
inside whatever batch it happens to be scored with. AUROC cannot see that — a
rank transform preserves order — so nothing in the search ever pushed back on
it, and the result has an excellent AUROC and a balanced accuracy at any fixed
threshold that is decided by the evaluated set's class ratio rather than by the
detector. `batch_shift` measures it directly and a nonzero value means the
program is not usable. Anything computed with `argsort`, a percentile of the
current batch, or a per-batch normalisation will do this.

**Why the overlap bucket matters more than the dev headline.** In this data the
real images are camera-native (4000x6000, 3024x4032) and the generated ones are
generator-native (45% are exactly 1024x1024). Image dimensions alone separate
the dev set at AUROC 0.99. A program never sees dimensions — it gets a 224x224
crop taken at native scale — but scale still leaks into pixel statistics. The
`short_side_512_1024` bucket is where the two distributions overlap, so a gain
that holds up there is a gain in reading the image rather than its scale.

**Why the held-out layer leads.** The in-distribution dev holds only three
generator families, and it saturated: the frontier sat unmoved for six
iterations while every iteration kept producing candidates that beat it on
held-out data and were discarded for not beating it on dev. So the rule is now
the other way round — `xdev_joint` must improve, and dev only has to not
collapse. The held-out layer is twelve collections spanning GAN, diffusion,
autoregressive and commercial generators from 2019 to 2026; you cannot read it,
and no file tool will reach it.

**`score()` must be a function of features alone — this is the one rule whose
violation invalidates everything else.** `score(bundle)` is handed the whole
`FeatureBundle` for convenience, and a bundle carries `y`. Reading it is
cheating, and the harness now rejects any program that does: every candidate is
scored twice, once with the real labels and once with them permuted, and a
program whose output moves is refused before it is evaluated at all.

This is not hypothetical. From iteration 13 to iteration 30 the entire frontier
lineage scaled each row's displacement blocks by a per-class vector chosen with
`y > 0.5` — the scored row's own true label — inside what was described as
"class-aligned" normalisation. The archived AUC climbed from 0.9899 to 0.9998
while the honest score fell from 0.9802 to 0.7815. Seventeen iterations of
apparent progress were the search learning to read the answer, and nothing
caught it because every candidate was compared against other candidates
cheating the same way.

So: anything fitted per class — scales, offsets, calibration, thresholds — is
fitted on **train**, and at score time is applied **class-agnostically**, or is
selected by the model's own prediction. If you catch yourself writing
`is_fake = y > 0.5` outside `fit()`, that is the bug.

Archive rows marked `LEAKED` in the digest were produced this way. Their numbers
are not comparable to anything and must not be used as a baseline, a target, or
a parent.

**`accepted` is not the same as `promoted`.** Each archive row carries both.
`outcome: accepted` means the paired gate found a real improvement over the
reference under that run's protocol. `promoted: false` with a
`promotion_refused` note means it was still refused the frontier — almost
always because its cross-source score fell while dev rose.

Read `promoted` before building on a number. The highest AUC in this archive
belongs to a candidate that was refused: it routes rows through per-scale-bucket
heads, which conditions the model on exactly the acquisition property that
separates this data at 0.99 by itself. It scores 0.9915 on dev and loses 0.008
cross-source. Two sessions have already rebuilt it from the archive without
noticing.

**Duplicates do not count.** Candidates are fingerprinted by their finite score
vector on dev. A program whose scores match one already in the archive is
recorded as a duplicate and cannot take the frontier, whatever it is called.
Two sessions have already independently written the same mechanism under
different names; check the history before proposing the obvious next step.

All tiers use the same fixed collection-paired gate in the main run. Training rows
may differ by tier; evaluation row identities and frozen-threshold metrics must
remain comparable. Do not mix this run with historical dev-only acceptance rules.

## The interface

Extend `DetectorProgram` from `programs.detector_program`. Read that file.

```python
class MyProgram(DetectorProgram):
    tier = "T0"                       # use the tier assigned in the task
    def fit(self, train: FeatureBundle) -> None: ...
    def score(self, data: FeatureBundle) -> np.ndarray: ...   # higher = more likely generated
```

A `FeatureBundle` gives you `y`, `groups`, `generator`, `fmt`, `width`, `height`
and — the part that matters — a dictionary of **views**. Only the views are the
model's input; the rest exist for grouping and diagnostics, and using
`width`/`height`/`fmt` as features is the shortcut described above, not a
mechanism.

`score` must work before `fit` has run; return zeros rather than raising.
Set `PROGRAM = MyProgram` at the end of the file.

## Tiers: T0 reads the cache, T1 rewrites its own training images

At **T0** every candidate reads the same feature cache. That is what makes a
candidate cost twelve seconds, and it is also the ceiling: everything the field
does *before* the backbone — re-encode at a chosen quality, resample, blur,
construct a pseudo-fake — is invisible from there.

**T1** opens that. A T1 program overrides one method:

```python
class MyProgram(DetectorProgram):
    tier = "T1"
    def train_image_op(self, im, rng):
        # PIL image, full size, BEFORE cropping — where the literature's
        # operations actually live. `rng` is seeded per row, so a re-run repeats.
        return im
```

Three things about it are load-bearing:

- **Training only.** The harness never routes a scored row through this method,
  so an augmentation cannot leak into evaluation. Dev, the format variants and
  the cross-source sets are the same cached features every T0 candidate is
  scored on — which is what keeps your row comparable to the whole archive.
- **It costs minutes, not seconds**, because the training extraction runs again
  for your program alone. Only propose T1 when the mechanism genuinely needs
  pixels; wrapping a T0 idea in a T1 class buys nothing and spends the budget.
- **The paired gate is skipped.** Its reference would be fitted on the cached
  training rows, and yours are not those rows, so the comparison would not be
  paired. Judge a T1 candidate on the headline, the format gap and cross-source.

The reference is `baseline_t1_jpeg_aug`: the plain probe with half its training
images re-saved at a random JPEG quality. It loses headline (0.9245 → 0.9188 at
matched size) and narrows the format gap (0.0402 → 0.0303), winning outright
only on the hardest re-encode. That trade is what the tier is for.

Your task prompt says whether this session is licensed for T1.

## Views: this is where the real space is

`bundle.view_names` lists what is cached. `bundle.view(name)` returns an array,
`bundle.tensors(view=name)` returns it on the GPU. `bundle.F` is `view("raw")`.

The authoritative list of cached views is in your task prompt, generated
from the workspace. It changes as new views are extracted, so read it
there rather than relying on any list written here.


**Prefer a new view combination over a new head.** The published methods this
work competes with do not differ in their heads. DDA changed what the training
pairs *are*; DIRE keys on reconstruction error; NPR reads upsampling traces.
Those are operations over views. A programme that only reshuffles the head is
exploring the smallest part of the space.

Views do not all cover the same rows — `scale_half` needs twice the native short
side, so it drops 13.4% where `raw` drops 5.2%. The harness has already taken
the intersection, so every view in a bundle is row-aligned. Do not re-index.

## Work on the GPU, not in scikit-learn

`bundle.tensors()` returns `(X, y)` already on a training card, uploaded once
and cached. Build heads from `harness.torch_heads`:

- `LinearHead(C=...)` — logistic regression by damped Newton. Matches sklearn's
  objective exactly and fits in **0.12 s** where sklearn takes 5.4 s.
- `MLPHead(hidden=(256,), epochs=...)` — fits in **1.8 s** where the sklearn
  equivalent takes about 108 s.
- `l2_normalise(X)`, `pick_device()`.

Using sklearn instead puts your prototype on the CPU and makes it 45-60x
slower. You will spend your whole turn waiting instead of testing ideas.

**One hard environment constraint.** On this machine cuBLAS's 1-D dot path
aborts the process with SIGFPE. So:

- never write `a @ b` where both are 1-D — use `(a * b).sum()`;
- never use `torch.dot`;
- never use `torch.optim.LBFGS` on CUDA tensors — it calls `.dot` internally.

Matrix products, `torch.linalg.solve`, `qr`, `svd`, Adam and AdamW are all fine.

## Axes

Rotate. If the last three iterations used the same axis, pick another.

**The axis you are given is assigned by the harness and appears at the top
of your task prompt.** It is not listed here, and it used to be: this file
named six axes and `meta_harness.LENSES` named six different ones, with A
and E swapped and D unrelated. Both were in context at once, so an
assignment of "axis A" meant two things simultaneously. Measured
consequence: candidates from three *different* axes in one iteration were
as similar to each other (0.635) as two candidates from the *same* axis in
consecutive iterations (0.638), against a floor of 0.355 for unrelated
programs. The rotation was doing nothing. One source now, and it is the
task prompt.

## What is already known

The knowledge base is disclosed in three levels, widest first. Use them in
order: reading an entry without its school is how a precise implementation
detail arrives with nothing to attach it to.

1. **Family cards — already in your task prompt.** Ten method schools, what each
   believes, and whether this workspace can build it. Free; you have read them
   by the time you start.
2. **`open_family(key)`** — one school in full: its claim, what we have measured
   about it here, and its entries grouped by method. One call replaces a dozen
   blind searches.
3. **`read_knowledge(id)`** — one entry, in full, when you need the exact recipe.

`search_knowledge(query)` still searches every entry directly, and is the right
tool when you know the term you want. It is the wrong tool for finding out what
exists: it matches on wording, and a query in your vocabulary will miss an entry
written in the field's. That has already happened — a warning entry about a
specific failure did not surface for a query naming that exact failure's
mechanism, because the entry described the defect and the query described the
method.

**Read the BLOCKED list before proposing anything.** Those families need a
capability this workspace does not have — a patch grid, pixel access, paired
data — and a candidate built from them cannot run at all. Over half the corpus
sits behind those, which is why browsing by search alone wastes turns.

Every `search_knowledge` and `read_knowledge` is logged against the candidate
you are writing, and the entry's helpful/harmful counters update once that
candidate is scored. So retrieving is not free advice — it is a claim that the
entry informed what you wrote. Opening a family is logged separately and does
not count as retrieving its entries.

`logs/<run>/evolution_summary.jsonl` holds the per-candidate history, and a
digest of every scored row is in your task prompt already — **read that first
rather than paging the file.** Each row carries its pre-registered hypothesis,
so the file runs about 2,000 characters per row; open it only for the specific
rows whose reasoning you need.

No frontier number appears in this document. An earlier version quoted one, the
run moved on, and sessions spent most of their turn budget paging the archive to
work out what was actually true. The digest is generated from the archive at the
moment your session starts; this file is for the things that do not move:

- **Three separate attempts to remove dominant variance directions** — top-16
  PCA, per-group offsets, and a geometry variant — **all regressed**, the worst
  by about 10 AUROC points. See `obs-top-directions-carry-signal`.
- **Which object matters has itself changed.** Early iterations found the view
  mattered and the head did not; later gains came from the head, the estimator
  and the pooling rule. Read the digest's axis column for what is paying off
  now instead of assuming either.
- **Re-encoding sensitivity is inherited from the view.** A feature built from a
  VAE round-trip moves when the container changes, because re-encoding changes
  what the autoencoder does. Keeping that accuracy while recovering a plain
  probe's stability is a long-running open problem here.
- scikit-learn's default `tol=1e-4` stops early and reports 0.9471 for the same
  probe that reaches 0.9488 when converged. Before claiming a delta of 0.002,
  check what produced the number you are comparing against.
- Format is constant in the training data, so `format_auc` is 0.5 by
  construction. A format gap at evaluation comes from the re-encodes, not the
  container.

**On quoting `format_gap`:** it is only comparable between programs measured on
the same variants, and a program whose views lack some variant is scored on the
subset that exists. Check `format_gap_variants` before treating a difference as
real — this exact trap already produced an apparent 18x robustness win that was
entirely coverage.

## Workflow

Your turn budget is stated in the task prompt. Treat it as real: a session that
analyses beautifully and writes nothing produces nothing. Finish analysis and
prototyping in the first 60% of the budget.

1. **Analyse.** Read the history and the frontier. Read `harness/evaluate.py` so
   you know exactly how you are scored. Two or three file reads is enough.
2. **Hypothesise.** Three falsifiable claims, each on a different mechanism.
3. **Prototype.** `run_python` on the cached features, using the GPU heads.
   Budget roughly one call per candidate. You are testing whether a mechanism
   moves the number at all, not tuning it — tuning is what the archive is for.
4. **Implement.** Copy a strong existing program, then change the mechanism.
   Re-read what you wrote and ask whether it is genuinely new or a parameter
   variant. If it is a variant, rewrite it.
5. **Write the handoff — code first.** Put the fenced block at the very start
   of the reply, before any commentary. A turn that opens with analysis can run
   out of budget before it reaches the code, and then the iteration produces
   nothing however good the analysis was. Two sessions have already been lost
   this way. Write the block, then explain.

````
WRITE_PROGRAM cand_i3_s1_0
```python
from programs.detector_program import DetectorProgram
...
PROGRAM = MyProgram
```
````

   The harness picks that up, writes the file, import-checks it, and replies
   with the result. **Use this, not the tool.** Large values sent through tool
   arguments go missing with this model — measured at 5 failures in 20 attempts,
   arriving as `{"name": "..."}` with the code simply absent. The reply body is
   not parsed by that layer, so it survives. `write_program` still exists for
   small fixes.

   After the blocks, finish your turn with a plain-text summary, no tool call:

```
CANDIDATES
name: <snake_case_name>
axis: <A-F>
hypothesis: <falsifiable claim, one sentence>
base: <what it builds on>
---
name: ...
```

The hypothesis is recorded before the score is known and compared against the
measured delta afterwards, so state what you expect to move and in which group.
