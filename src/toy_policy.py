"""Toy autoregressive policy over short token sequences (synthetic data only).

This is a toy illustration on synthetic data. It is inspired by
Fu et al., The Illusion of Diversity: Aligning LLM Exploration via
Effective Entropy (arXiv:2611.15493). Nothing here is the paper's code
or setup. All sizes, biases and temperatures are this toy's own choices.

A "trajectory" is a sequence of L tokens from a vocabulary of V tokens.
The policy is a first-order Markov model. The logits for the next token
depend on the position and on the previous token. A small set of K random
sequences is marked valid (reward 1). Every other sequence is invalid.

Standard library only. Tables are nested lists:
logits[pos][prev][tok], where prev == V is the start state at position 0.
"""

import math
import random


def make_problem(seed, L, V=4, K=6, noise=0.5, b_main=3.0, b_alt=1.5):
    """Build one random toy problem.

    Returns (logits, valid).
    logits[pos][prev][tok] for pos < L, prev <= V (V is the start state), tok < V.
    valid is a list of K distinct tuples of length L. valid[0] is the "main"
    valid strategy that the policy prefers strongly (bias b_main on each of
    its transitions). valid[1:] are alternative valid strategies with a
    weaker bias b_alt.
    """
    rng = random.Random(seed)
    logits = [[[noise * rng.gauss(0.0, 1.0) for _ in range(V)]
               for _ in range(V + 1)]
              for _ in range(L)]

    # Draw K distinct random sequences to serve as the valid set.
    seen = set()
    valid = []
    while len(valid) < K:
        s = tuple(rng.randrange(V) for _ in range(L))
        if s not in seen:
            seen.add(s)
            valid.append(s)

    # Add a preference along each valid sequence's transitions.
    # Alternatives are written first, the main strategy last so it wins ties.
    bias = {}
    for j in range(K - 1, -1, -1):
        prev = V
        for pos, tok in enumerate(valid[j]):
            cell = (pos, prev, tok)
            if j == 0:
                bias[cell] = b_main
            else:
                bias[cell] = max(bias.get(cell, 0.0), b_alt)
            prev = tok
    for (pos, prev, tok), b in bias.items():
        logits[pos][prev][tok] += b
    return logits, valid


def log_softmax_table(logits, temperature):
    """Per-row log softmax of logits / temperature (numerically stable)."""
    out = []
    for rows in logits:
        tab = []
        for row in rows:
            z = [x / temperature for x in row]
            m = max(z)
            lse = m + math.log(math.fsum(math.exp(v - m) for v in z))
            tab.append([v - lse for v in z])
        out.append(tab)
    return out


def seq_logprob(lsm, seq):
    """Log probability of one sequence: sum of per-token log probabilities."""
    prev = len(lsm[0]) - 1  # start state
    total = 0.0
    for pos, tok in enumerate(seq):
        total += lsm[pos][prev][tok]
        prev = tok
    return total


def all_logprobs(lsm, V):
    """Log probability of every sequence, in lexicographic (base V) order.

    Index of a sequence in the returned list equals encode(seq, V).
    """
    lps = [0.0]
    last = [V]
    for tab in lsm:
        new_lps = []
        new_last = []
        for lp, p in zip(lps, last):
            row = tab[p]
            for t in range(V):
                new_lps.append(lp + row[t])
                new_last.append(t)
        lps, last = new_lps, new_last
    return lps


def encode(seq, V):
    """Integer code of a sequence (base V number, first token most significant)."""
    code = 0
    for t in seq:
        code = code * V + t
    return code


def diagnostics(lps, valid_codes, group):
    """Exact diversity numbers for one policy at one temperature.

    lps must list the log probability of every sequence, so probabilities
    sum to one.
    h_seq            entropy over all sequences (nats)
    h_eff            -sum of p log p over valid sequences only (nats)
    p_valid          total probability of the valid set
    distinct_all     expected number of distinct sequences in a group
    distinct_correct expected number of distinct valid sequences in a group
    """
    tot, h, d_all = [], [], []
    p_valid, h_eff, d_cor = [], [], []
    for code, lp in enumerate(lps):
        p = math.exp(lp)
        neg_plogp = -p * lp
        # Chance the sequence appears at least once in the group.
        hit = 1.0 if p >= 1.0 else -math.expm1(group * math.log1p(-p))
        tot.append(p)
        h.append(neg_plogp)
        d_all.append(hit)
        if code in valid_codes:
            p_valid.append(p)
            h_eff.append(neg_plogp)
            d_cor.append(hit)
    return {
        "h_seq": math.fsum(h),
        "h_eff": math.fsum(h_eff),
        "p_valid": math.fsum(p_valid),
        "distinct_all": math.fsum(d_all),
        "distinct_correct": math.fsum(d_cor),
        "total": math.fsum(tot),
    }
