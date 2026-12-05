# Saved checkpoint inference

The release Flex CPU binaries from `ba3f52233` rescored the saved synthetic RACEI01
checkpoints on the original held-out data. Selection used the lowest validation mean
negative log-likelihood within each variant. All three selected RACE checkpoints
use seed A. The best Exact checkpoint uses seed B, so the seed A Exact control
is included. Each score uses 1,024 held-out target tokens. The tokenizer has 64
fixture tokens.

| Saved checkpoint | Validation perplexity | Test perplexity | Test token accuracy | Top-1 retrieval | Top-1 among the four supplied values |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best Burn Exact, seed B | 4.381 | 4.293 | 49.71% | 13/128 | 30/128 |
| Burn Exact, seed A | 4.385 | 4.361 | 49.41% | 9/128 | 36/128 |
| RACE PaperRatio P=2, L=2, fixed, seed A | 4.387 | 4.325 | 48.05% | 6/128 | 38/128 |
| RACE PaperRatio P=3, L=3, fixed, seed A | 4.390 | 4.301 | 49.32% | 4/128 | 35/128 |
| RACE PaperRatio P=3, L=3, learned, seed A | 4.350 | 4.275 | 50.39% | 4/128 | 34/128 |

Fresh retrieval inference covered 32 prompts each at lengths 32, 64, 128 and 256.
Full-vocabulary top-1 and top-1 among the four supplied values measure different
tasks. Same-seed Exact scored higher on unrestricted retrieval than all three
RACE variants. The learned variant scored lowest on perplexity. The P2/L2 fixed
variant scored highest among RACE variants on retrieval. On a 32-token probe
whose answer was `green`, the best Exact checkpoint predicted `sun` and the
learned RACE checkpoint predicted `value`.

Greedy continuations from `one day` used the same full-prefix `logits` path,
excluding PAD and BOS from generation and stopping at EOS or 12 generated tokens.

| Saved checkpoint | Generated continuation |
| --- | --- |
| Best Burn Exact | `sun ten ten ten ten ten ten ten ten ten ten ten` |
| RACE P2/L2 fixed | `eight eight eight key west value sun six six six six six` |
| RACE P3/L3 fixed | `eight eight eight key north value sun six six six six six` |
| RACE P3/L3 learned | `eight eight eight key north value sun six six six six six` |

The stopped RACEI09 timing campaign also left two Burn Exact epoch-eight checkpoints.
Both scored successfully on their respective synthetic fixtures. At 256 positions,
epoch eight scored **2.798 test perplexity** and **72.80% token accuracy**. The
one-hour export scored **152.629 test perplexity** and **70.14% token accuracy**
on the same fixture. At 1,024 positions, the saved epoch-eight checkpoint scored
**2.698 test perplexity** and **74.85% token accuracy**. Neither RACEI09 RACE run
started. This is why RACEI01 supplies the paired historical evidence and why the
one-hour export is a poor quality checkpoint choice.

Raw local results are in
`target/race-performance/checkpoint-inference/results.json`, SHA-256
`2a31f4937e422fd2a12a4a0316208a5c3a08f8ce01e6e28bb11e86fabb3c6d36`. The best Exact and
RACE export manifest digests begin with `8a48be003f3c63b7` and `af7f2e72d2244fbc`.
The shared RACEI01 dataset manifest digest begins with `af59f5c9d659db50`. [RACEI01 scoring method](evidence/RACEI01/FLEX_QUALITY.yaml)
