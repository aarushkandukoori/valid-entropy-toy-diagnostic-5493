# Blind Versus Validity Only Diversity in a Toy Sequence Policy

In a small synthetic autoregressive policy where only a few sequences are correct, the demo shows how entropy over all sequences and entropy over correct sequences only respond differently as sampling temperature rises.

Inspired by Fu et al., The Illusion of Diversity: Aligning LLM Exploration via Effective Entropy (arXiv:2611.15493). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/valid-entropy-toy-diagnostic-5493/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Temperature where correct-only entropy peaks | 0.5623 |
| Peak entropy over correct sequences (nats) | 0.4488 |
| Entropy over all sequences at that peak (nats) | 3.516 |
| Probability mass on correct set at that peak | 0.3405 |
| Entropy over all sequences at highest temp (nats) | 8.29 |
| Correct-only entropy at highest temperature (nats) | 0.01963 |
| Probability mass on correct set at highest temp | 0.002541 |
| Temperature where distinct correct samples peak | 0.5623 |
| Peak distinct correct sequences in 16 samples | 1.349 |
| Distinct sequences in 16 samples at highest temp | 15.97 |
| Top correct sequence probability, length 2 | 0.3463 |
| Top correct sequence probability, length 32 | 6.385e-05 |

- In this toy policy over 4096 sequences with 6 marked correct, mean entropy over all sequences never decreased as sampling temperature rose across the grid, reaching 8.29 nats at temperature 10.
- Entropy over correct sequences only peaked at temperature 0.562 (0.449 nats, with 0.341 of the probability mass on the correct set), then fell to 0.0196 nats at temperature 10, where the correct set held only 0.00254 of the mass.
- The expected number of distinct correct sequences in a group of 16 samples peaked at 1.35, also at temperature 0.562, while at temperature 10 nearly all 16 samples were distinct sequences (15.97 on average).
- In the length sweep at temperature 1, the probability of the most likely correct sequence shrank from 0.346 at length 2 to 6.38e-05 at length 32, staying below 1/e (0.368) at every length tested.

## Limits

- This is a toy illustration on synthetic data the code generates (a small Markov policy with randomly chosen correct sequences), not the paper's data or models.
- Results are averaged over only 5 random toy problems, and temperature is the only way diversity is pushed up here.
- It is not a test of the paper's method and says nothing about whether the paper's results hold in real language models.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
