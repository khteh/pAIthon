"""
Window-length experiment for Sequence/LSTM_Jazz_Solo.py: which training window length predicts held-out music best,
with the number of epochs re-measured for each length.

For every window length and seed, phase 1 exactly as the app does it with early_stopping = true: hold out ~15% of
every song's measures (validation_measures), train on the rest with windows of that length, stop after
early_stopping_patience epochs without improvement of val_coarse_nll, and restore the best epoch's weights.
The restored model is then scored on the SAME held-out measures whatever the window length, so lengths compare fairly:

  measure  -- coarse NLL: -log P(type and duration of the true next value), with every held-out measure started from
              an empty memory and a zero input, one value at a time: exactly how generation uses the model.
              The main yardstick; lower is better.
  context  -- coarse NLL running through each block of consecutive held-out measures without resetting the memory:
              how well the model uses more than one measure of context (generation doesn't, yet).
  exact    -- like measure, but scoring the exact values (type, duration and interval range).
  val      -- the app's own phase 1 score, on held-out windows of the run's own length; comparable within one length only.

Each seed fixes all the randomness of a run (starting weights, which windows are cut, their order, dropout), so the same
seed at two lengths differs only in the length. Results vary from seed to seed by about as much as the lengths differ,
which is why every length is run with several seeds and compared both on average and seed by seed.

Settings come from data/LSTM_Jazz_Solo/settings.toml (and LSTM_JAZZ_SOLO_* environment variables), except the window,
which this script sets for each run. Run from the repository root:

  python data/LSTM_Jazz_Solo/scripts/window_length_experiment.py                      # the full experiment (about 40 min on a CPU)
  python data/LSTM_Jazz_Solo/scripts/window_length_experiment.py --lengths 30 45 --seeds 1 2
  python data/LSTM_Jazz_Solo/scripts/window_length_experiment.py --summary            # table from the results so far

Every run appends one JSON line to the results file (default: window_length_results.jsonl next to this script), so an
interrupted experiment keeps its finished runs; --summary prints the table from that file.
The training arrays are one-hot, windows x length x values, twice: about 1 GB at 45, 2.5-3 GB at 120 (which ran out
of memory on a 4 GB machine). Results of Dec 2026 (all 19 files): window_length_results.jsonl; summary in train()'s
docstring and in settings.toml.
"""
import argparse, json, os, statistics, sys, time
os.environ.setdefault("KERAS_BACKEND", "jax")  # Must run before keras is imported. Override with KERAS_BACKEND=tensorflow
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]                  # the repository root: data/LSTM_Jazz_Solo/scripts/ -> ../../..
RESULTS = Path(__file__).resolve().with_name("window_length_results.jsonl")


def summary(path: Path):
    """Mean and spread of every score per window length, the best epochs of each seed, and seed-by-seed comparisons."""
    runs = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        runs[r["L"]].append(r)
    if not runs:
        print(f"No results in {path}")
        return
    ms = lambda xs: f"{statistics.mean(xs):.3f} ±{statistics.stdev(xs):.3f}" if len(xs) > 1 else f"{xs[0]:.3f}"
    print(f"{'window':>6} {'runs':>4}  {'best epochs':<22} {'median':>6}  {'measure':<13} {'context':<13} {'exact':<13} {'seconds':>7}")
    for L in sorted(runs):
        rs = runs[L]
        best = sorted(r["best_epoch"] for r in rs)
        print(f"{L:>6} {len(rs):>4}  {', '.join(map(str, best)):<22} {statistics.median(best):>6}  "
              f"{ms([r['measure'] for r in rs]):<13} {ms([r['context'] for r in rs]):<13} {ms([r['exact'] for r in rs]):<13} "
              f"{statistics.mean(r['seconds'] for r in rs):>7.0f}")
    by_seed = {L: {r["seed"]: r["measure"] for r in rs} for L, rs in runs.items()}
    best_L = min(runs, key=lambda L: statistics.mean(r["measure"] for r in runs[L]))
    print(f"\nSeed by seed, measure score minus window {best_L}'s (negative: better than {best_L}):")
    for L in sorted(runs):
        seeds = sorted(set(by_seed[L]) & set(by_seed[best_L]))
        if L != best_L and seeds:
            d = [by_seed[L][s] - by_seed[best_L][s] for s in seeds]
            print(f"  {L:>4}: {' '.join(f'{x:+.3f}' for x in d)}   mean {statistics.mean(d):+.3f}")


def main():
    parser = argparse.ArgumentParser(description="Window-length experiment for Sequence/LSTM_Jazz_Solo.py (run from the repository root)")
    parser.add_argument("--lengths", type=int, nargs="+", default=[5, 10, 15, 20, 30, 45, 60, 90], help="window lengths to try")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="random seeds, one run per length per seed")
    parser.add_argument("--out", type=Path, default=RESULTS, help=f"results file, appended to (default: {RESULTS.relative_to(ROOT)})")
    parser.add_argument("--summary", action="store_true", help="only print the table from the results file")
    args = parser.parse_args()
    if args.summary:
        summary(args.out)
        return

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)                                          # the settings' paths are relative to the repository root
    import numpy
    import keras
    from numpy.random import Generator, PCG64DXSM
    from utils.GPU import InitializeGPU
    from utils.TrainingUtils import CreateCircuitBreakerCallback
    import Sequence.LSTM_Jazz_Solo as J

    InitializeGPU()
    songs = J.load_songs()
    vocab = J.Vocabulary(v for s in songs for v in s.values())
    n = len(vocab)
    corpus = sum(len(s.values()) for s in songs)
    m = max(60, round(corpus * J.WINDOWS_PER_VALUE))

    # The app's phase 1 split: the same held-out measures for every length and seed
    train_seqs, val_seqs, held_measures, held_blocks = [], [], [], []
    for s in songs:
        held = J.validation_measures(len(s.grammars))
        train_seqs.append(s.values(set(range(len(s.grammars))) - held))
        if held:
            val_seqs.append(s.values(held))
            idx = sorted(held)
            held_measures += [s.grammars[i].split(" ") for i in idx]
            block = [idx[0]]
            for i in idx[1:]:                               # runs of consecutive held-out measures
                if i == block[-1] + 1:
                    block.append(i)
                else:
                    held_blocks.append(s.values(block))
                    block = [i]
            held_blocks.append(s.values(block))
    print(f"{len(songs)} songs, {corpus} values, {n} distinct values, {m} windows per epoch; "
          f"held out: {len(held_measures)} measures in {len(held_blocks)} blocks")

    # Coarse score: values grouped by type and duration (as CoarseValidation does)
    keys = sorted({",".join(v.split(",")[:2]) for v in vocab.values})
    G = numpy.zeros((n, len(keys)), dtype=numpy.float32)
    for i, v in enumerate(vocab.values):
        G[i, keys.index(",".join(v.split(",")[:2]))] = 1

    def from_empty_memory(seqs):
        """Input [zero, v1, ..., v(k-1)] and target [v1, ..., vk] for each sequence, padded at the end."""
        T = max(len(q) for q in seqs)
        X = numpy.zeros((len(seqs), T, n), dtype=numpy.float32)
        Y = numpy.zeros_like(X)
        for b, q in enumerate(seqs):
            for t, v in enumerate(q):
                Y[b, t, vocab.index[v]] = 1
                if t + 1 < T:
                    X[b, t + 1, vocab.index[v]] = 1
        return X, Y

    def scores(model, seqs):
        """(coarse, exact) mean -log P of the true next values; padding is ignored (the LSTM reads left to right)."""
        X, Y = from_empty_memory(seqs)
        P = model.predict(X, verbose=0, batch_size=256)
        mask = Y.sum(-1) > 0
        exact = -numpy.log(numpy.clip((P * Y).sum(-1)[mask], 1e-6, None)).mean()
        coarse = -numpy.log(numpy.clip(((P @ G) * (Y @ G)).sum(-1)[mask], 1e-6, None)).mean()
        return float(coarse), float(exact)

    for seed in args.seeds:                                 # seeds outermost: every length gets results early
        for L in args.lengths:
            keras.backend.clear_session()
            keras.utils.set_random_seed(seed)               # starting weights, shuffling, dropout
            J.rng = Generator(PCG64DXSM(seed))              # the app's generator: which windows are cut
            J.TX = L
            Xv, Yv = J.make_windows(val_seqs, vocab, stride=J.VALIDATION_STRIDE)
            X, Y = J.make_windows(train_seqs, vocab, m=round(m * (1 - J.VALIDATION_SHARE)))
            model = J.build_model(n, "window_experiment")
            start = time.time()
            history = model.fit(X, Y, epochs=J.MAX_EPOCHS, batch_size=J.BATCH_SIZE, verbose=0,
                                callbacks=[J.CoarseValidation(Xv, Yv, vocab),
                                           CreateCircuitBreakerCallback("val_coarse_nll", "min", J.EARLY_STOPPING_PATIENCE)])
            val = history.history["val_coarse_nll"]
            measure, exact = scores(model, held_measures)
            context, _ = scores(model, held_blocks)
            row = dict(L=L, seed=seed, best_epoch=int(numpy.argmin(val)) + 1, epochs_run=len(val), val=min(val),
                       measure=measure, context=context, exact=exact, val_windows=len(Xv),
                       seconds=round(time.time() - start), val_curve=[round(v, 4) for v in val])
            print(f"window {L:>3}, seed {seed}: best epoch {row['best_epoch']:>2} of {row['epochs_run']:>2}, "
                  f"measure {measure:.3f}, context {context:.3f}, exact {exact:.3f}, {row['seconds']} s")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            del X, Y, Xv, Yv, model
    print()
    summary(args.out)


if __name__ == "__main__":
    main()
