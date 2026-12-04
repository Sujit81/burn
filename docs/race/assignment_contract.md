# RACE soft assignment contract v1

`PaperRatio` and `RepoBucketMean` use the same plane and bucket layout. Each mode specifies how
to preprocess projected Q/K and how to scale the corner logits. The causal operator consumes the
resulting assignments. [Operator contract](operator_contract.md) ·
[Feasibility plan](race_feasabilty.md#1-define-the-operator)

## Planes and corner order

The canonical plane tensor `W` has shape `[L,P,D]` for `L` tables, `P` hyperplanes per table,
and head width `D`. On model initialization, draw independent standard Gaussian coefficients for
each table and layer. Within a layer, share the same planes across batch items, heads, and token
positions, and between Q and K. The pinned `RepoBucketMean` profile uses `M=1` and
`share_planes=True`. For matrix multiplication, the `[D,L*P]` representation uses
`W_proj[d, l*P+p] = W[l,p,d]`. [Pinned plane builder](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py#L14-L33)

Keep planes frozen in training. Persist their actual FP32 values per layer in the canonical
layout and restore those values on load. Record `L`, `P`, layout, and sharing in the semantic
configuration. A seed can record initialization provenance. Reproduction across frameworks uses
the stored coefficients. Reconstruct the corner matrix from `P` and the v1 ordering.

There are `R = 2^P` corners. The corner matrix `C` has shape `[P,R]` with one corner per column.
Enumerate `{-1,+1}^P` lexicographically with `-1` first and the last coordinate changing fastest.
For zero-based plane index `p` and bucket index `r`, `C[p,r]` is `+1` when bit `P-1-p` of `r`
is set and `-1` otherwise. For `P=2` the columns are `(-1,-1)`, `(-1,+1)`, `(+1,-1)`,
and `(+1,+1)`.

## Preprocessing and scale

- **PaperRatio.** After positional processing, independently normalize each query and key vector
  to unit L2 norm. Divide a nonzero vector by its L2 norm. For a zero vector, select a positive
  squared norm before the square root and return the zero vector. The initial Burn model and
  fixture use fixed $\beta=1$. A learned PaperRatio configuration uses one scalar $\theta$ per
  layer, with $\beta=\operatorname{softplus}(\theta)$ and effective initial $\beta=1$. Initialize
  $\theta$ to $\log(\exp(1)-1)$. The layer's beta applies to Q and K in all tables and heads.
  Record the fixed value or the learned parameterization and save the learned scalar if present.
  Unit-L2 preprocessing and this beta policy are Burn prototype choices.
  [Paper soft assignments](https://arxiv.org/html/2510.04008v5#S3)
- **RepoBucketMean.** Use the Q/K vectors supplied at the causal reference boundary, with fixed
  $\beta=1/\sqrt D$. The caller owns upstream preprocessing. A nanochat reproduction applies
  RoPE, then RMS normalization, then multiplies Q and K by `1.2` before the hash. Record that
  profile explicitly when reproducing the model.
  [Pinned causal assignment](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py#L36-L73) ·
  [Pinned nanochat model](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/nanochat/gpt.py#L103-L141)

## Per-table distribution

For a preprocessed query or key vector $x$, project onto each table's planes, apply tanh, then
multiply by beta to form the corner logits.

$$
u_{\ell,p}=\sum_{d=0}^{D-1}W_{\ell,p,d}x_d,\qquad
z_{\ell,r}=\sum_{p=0}^{P-1}\beta\,\tanh(u_{\ell,p}) C_{p,r},\qquad
a_{\ell,r}=\frac{\exp(z_{\ell,r})}{\sum_{j=0}^{R-1}\exp(z_{\ell,j})}.
$$

Apply FP32 softmax on the last axis `R` of `[B,H,T,L,R]`, independently at every batch item,
head, position, and table. Each table's probabilities sum to one. A zero query or key yields a
uniform distribution in each table before visibility gating. When producing `[B,H,T,L*R]`,
flatten in table-major order at slot `l*R+r`.

The Burn reference rescales PaperRatio rows by their maximum absolute component before squaring, so finite large and small rows can preserve their direction in FP32. For masked positions, it selects zero Q/K values before arithmetic. Their raw per-table probabilities are uniform. The causal readout applies token visibility when updating summaries and producing context. [Burn assignment implementation](../../examples/race-language-model/src/race/assignment.rs)

## Fixed-plane fixture

The [v1 fixture](fixtures/assignment_contract_v1.yaml) uses one batch item and head, two tokens,
`L=2`, `P=2`, and `D=3`. `planes` and `corner_matrix` use the layouts above. `inputs` and
`expected_preprocessed` contain separate `query` and `key` arrays of shape `[T,D]`. Each mode
records its preprocessing, beta policy, expected numeric beta, and `expected_assignments` of
shape `[T,L,R]` under each input name. Each assignment row sums to `expected_table_sum`.
The expected arrays were computed by direct scalar softmax at 60-digit precision. The
`comparison_atol` is for checking the recorded numbers in f64.

The first query `[3,4,0]` becomes `[0.6,0.8,0]` in `PaperRatio` and stays `[3,4,0]` in
`RepoBucketMean`. Its largest bucket uses column `2` in the first table and column `1` in the
second. The two profiles give different probabilities at both columns. The second query is zero
and gives `[0.25,0.25,0.25,0.25]` in each table for both profiles.
