"""Entry point for the toy demo. Run as: python3 src/run_demo.py

Toy illustration on synthetic data. Inspired by Fu et al., The Illusion of
Diversity: Aligning LLM Exploration via Effective Entropy (arXiv:2611.15493).
It does not reproduce or test anything from that paper.

Python 3 standard library only (no numpy or matplotlib needed). The figure
is drawn by the small PNG writer in png_plot.py.

What it does:
1. Temperature sweep. For 5 random toy problems (sequences of 6 tokens,
   vocabulary 4, so 4096 sequences enumerated exactly, 6 of them valid),
   it computes entropy over all sequences, entropy over valid sequences
   only, mass on the valid set, and expected distinct sequences and
   distinct valid sequences in a group of 16 samples. Temperature is used
   only as a simple knob that raises blind entropy.
2. Length sweep. At temperature 1 it reports the probability of the most
   likely valid sequence and the median valid sequence as length grows,
   next to p = 1/e (where the derivative of -p log p changes sign).
"""

import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from png_plot import DASHED, DOTTED, SOLID, Axes, Canvas  # noqa: E402
from toy_policy import (  # noqa: E402
    all_logprobs, diagnostics, encode, log_softmax_table, make_problem, seq_logprob,
)

SEEDS = [0, 1, 2, 3, 4]
V, L, K, GROUP = 4, 6, 6, 16
N_TEMPS = 41
TEMPS = [10.0 ** (-1.0 + 2.0 * i / (N_TEMPS - 1)) for i in range(N_TEMPS)]  # 0.1 to 10
LENGTHS = [2, 4, 8, 16, 32]
KEYS = ["h_seq", "h_eff", "p_valid", "distinct_all", "distinct_correct"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def col_mean(rows):
    return [math.fsum(col) / len(col) for col in zip(*rows)]


def col_min(rows):
    return [min(col) for col in zip(*rows)]


def col_max(rows):
    return [max(col) for col in zip(*rows)]


def temperature_sweep():
    """Exact diagnostics for every seed and temperature. out[key][seed][temp]."""
    out = {k: [[0.0] * len(TEMPS) for _ in SEEDS] for k in KEYS}
    for i, seed in enumerate(SEEDS):
        logits, valid = make_problem(seed, L, V, K)
        codes = {encode(s, V) for s in valid}
        assert len(codes) == K
        for j, t in enumerate(TEMPS):
            lsm = log_softmax_table(logits, t)
            lps = all_logprobs(lsm, V)
            assert len(lps) == V ** L
            for s in valid:  # enumeration order must match encode()
                assert abs(lps[encode(s, V)] - seq_logprob(lsm, s)) < 1e-9
            d = diagnostics(lps, codes, GROUP)
            assert abs(d["total"] - 1.0) < 1e-9, "probabilities must sum to one"
            for k in KEYS:
                out[k][i][j] = d[k]
    return out


def length_sweep():
    """Probability of the top and the median valid sequence at T = 1, per length."""
    top = [[0.0] * len(LENGTHS) for _ in SEEDS]
    med = [[0.0] * len(LENGTHS) for _ in SEEDS]
    for i, seed in enumerate(SEEDS):
        for j, length in enumerate(LENGTHS):
            logits, valid = make_problem(seed, length, V, K)
            lsm = log_softmax_table(logits, 1.0)
            lps = [seq_logprob(lsm, s) for s in valid]
            top[i][j] = math.exp(max(lps))
            med[i][j] = math.exp(statistics.median(lps))
    return top, med


def sig(x):
    """Round to 4 significant digits for the JSON file."""
    return float(f"{float(x):.4g}")


def argmax(xs):
    """Index of the first maximum."""
    return max(range(len(xs)), key=lambda j: xs[j])


def summarize(out, top):
    """Flat dictionary of key numbers, all computed from seed averages."""
    m = {k: col_mean(v) for k, v in out.items()}
    jp = argmax(m["h_eff"])
    jd = argmax(m["distinct_correct"])
    jt = len(TEMPS) - 1
    top_mean = col_mean(top)
    res = {
        "t_peak_heff": TEMPS[jp],
        "heff_peak": m["h_eff"][jp],
        "hseq_at_heff_peak": m["h_seq"][jp],
        "pvalid_at_heff_peak": m["p_valid"][jp],
        "hseq_at_tmax": m["h_seq"][jt],
        "heff_at_tmax": m["h_eff"][jt],
        "pvalid_at_tmax": m["p_valid"][jt],
        "t_peak_distinct_correct": TEMPS[jd],
        "distinct_correct_peak": m["distinct_correct"][jd],
        "distinct_all_at_tmax": m["distinct_all"][jt],
        f"top_valid_p_L{LENGTHS[0]}": top_mean[0],
        f"top_valid_p_L{LENGTHS[-1]}": top_mean[-1],
    }
    return {k: sig(v) for k, v in res.items()}


def cell_box(col, row):
    """Axes rectangle (left, top, right, bottom) for one panel of the 2x2 grid."""
    cx, cy = col * 450, 24 + row * 288
    return (cx + 64, cy + 22, cx + 430, cy + 248)


def make_figure(out, top, med, res, path):
    """2x2 black and white figure, 900x600 px."""
    c = Canvas(900, 600)
    c.text(450, 8, "Synthetic toy data: all sequences vs valid sequences only. "
           f"Line = mean of {len(SEEDS)} seeds, gray band = min to max over seeds",
           align="center")
    tlim = (TEMPS[0], TEMPS[-1])
    band_solid = {"dash": SOLID, "width": 2, "band": True}
    band_dashed = {"dash": DASHED, "width": 2, "band": True}

    # (a) entropy over all sequences
    ulim = L * math.log(V)
    ax = Axes(c, cell_box(0, 0), tlim, (0.0, 1.3 * ulim), xlog=True)
    ax.band(TEMPS, col_min(out["h_seq"]), col_max(out["h_seq"]))
    ax.plot(TEMPS, col_mean(out["h_seq"]), SOLID, 2)
    ax.hline(ulim, DOTTED)
    ax.decorate("(a) entropy over all sequences", "sampling temperature T", "entropy (nats)")
    ax.legend([("all sequences", band_solid),
               ("uniform limit L ln V", {"dash": DOTTED})], "ul")

    # (b) entropy over valid sequences only
    hi = 1.35 * max(max(r) for r in out["h_eff"])
    ax = Axes(c, cell_box(1, 0), tlim, (0.0, hi), xlog=True)
    ax.band(TEMPS, col_min(out["h_eff"]), col_max(out["h_eff"]))
    ax.plot(TEMPS, col_mean(out["h_eff"]), DASHED, 2)
    ax.vline(res["t_peak_heff"], DOTTED)
    ax.decorate("(b) entropy over valid sequences only", "sampling temperature T",
                "-sum p ln p over valid (nats)")
    ax.legend([("valid sequences only", band_dashed),
               (f"peak of mean, T = {res['t_peak_heff']:.3g}", {"dash": DOTTED})], "ur")

    # (c) distinct outputs in a group
    lows = col_min(out["distinct_all"]) + col_min(out["distinct_correct"])
    ax = Axes(c, cell_box(0, 1), tlim, (min(lows) / 2.0, GROUP * 20.0), xlog=True, ylog=True)
    ax.band(TEMPS, col_min(out["distinct_all"]), col_max(out["distinct_all"]))
    ax.band(TEMPS, col_min(out["distinct_correct"]), col_max(out["distinct_correct"]))
    ax.plot(TEMPS, col_mean(out["distinct_all"]), SOLID, 2)
    ax.plot(TEMPS, col_mean(out["distinct_correct"]), DASHED, 2)
    ax.hline(GROUP, DOTTED)
    ax.decorate(f"(c) distinct outputs in a group of {GROUP}", "sampling temperature T",
                f"expected count in {GROUP} samples")
    ax.legend([("distinct sequences", band_solid),
               ("distinct valid sequences", band_dashed),
               (f"group size {GROUP}", {"dash": DOTTED})], "ul")

    # (d) valid sequence probability vs length
    lo = min(min(r) for r in med + top) / 20.0
    ax = Axes(c, cell_box(1, 1), (1.6, 40.0), (lo, 5.0), xlog=True, ylog=True)
    ax.plot(LENGTHS, col_mean(top), SOLID, 1, "o")
    ax.plot(LENGTHS, col_mean(med), DASHED, 1, "s")
    ax.hline(math.exp(-1.0), DOTTED)
    ax.decorate("(d) valid sequence probability vs length", "sequence length L",
                "sequence probability at T = 1",
                xticks=[(n, str(n)) for n in LENGTHS])
    ax.legend([("most likely valid", {"dash": SOLID, "marker": "o"}),
               ("median valid", {"dash": DASHED, "marker": "s"}),
               ("p = 1/e", {"dash": DOTTED})], "ll")

    c.save_png(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = temperature_sweep()
    top, med = length_sweep()
    res = summarize(out, top)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    make_figure(out, top, med, res, os.path.join(OUT_DIR, "figure.png"))

    hseq_mean = col_mean(out["h_seq"])
    monotone = all(b - a >= -1e-9 for a, b in zip(hseq_mean[:-1], hseq_mean[1:]))
    print("Toy illustration on synthetic data (not a reproduction of any paper result).")
    print(f"Sequences: {V ** L} (length {L}, vocab {V}), valid: {K}, seeds: {len(SEEDS)}")
    print(f"Mean entropy over all sequences never decreases across the grid: {monotone}")
    print(f"Valid-only entropy peaks at T = {res['t_peak_heff']:.3g} "
          f"(value {res['heff_peak']:.3g} nats, valid mass {res['pvalid_at_heff_peak']:.3g})")
    print(f"At T = {TEMPS[-1]:.3g}: all-sequence entropy {res['hseq_at_tmax']:.3g} nats, "
          f"valid-only entropy {res['heff_at_tmax']:.3g}, valid mass {res['pvalid_at_tmax']:.3g}")
    print(f"Distinct valid in {GROUP} samples peaks at {res['distinct_correct_peak']:.3g} "
          f"(T = {res['t_peak_distinct_correct']:.3g})")
    print(f"Distinct sequences in {GROUP} samples at T = {TEMPS[-1]:.3g}: "
          f"{res['distinct_all_at_tmax']:.3g}")
    for n, pt, pm in zip(LENGTHS, col_mean(top), col_mean(med)):
        print(f"  L = {n:2d}: top valid p = {pt:.3g}, median valid p = {pm:.3g}, "
              f"1/e = {math.exp(-1):.3g}")
    print(f"Wrote {os.path.join('results', 'results.json')} and "
          f"{os.path.join('results', 'figure.png')}")


if __name__ == "__main__":
    main()
