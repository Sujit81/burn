# RACE causal operator contract v1

`PaperRatio` is the primary model mode. `RepoBucketMean` reproduces the readout in the authors'
causal reference. Their reductions and denominator policies are part of the operator semantics.
[Paper Algorithm 2](https://arxiv.org/html/2510.04008v5#alg2) ·
[Repository causal reference](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py#L65-L90) ·
[Feasibility plan](race_feasabilty.md#1-define-the-operator)

## Inputs and inclusive prefix

Projected Q, K, and V and the resulting context have shape `[B,H,T,D]` with matching batch, head,
sequence, and width dimensions. For each batch item and head, let $q_{t,\ell,r}$ and
$k_{t,\ell,r}$ be nonnegative query and key assignments that sum to one within each table on valid
tokens. There are $L$ tables and $R=2^P$ buckets per table. When flattened, table $\ell$ and bucket
$r$ occupy slot $s=\ell R+r$ with zero-based indices. Let $v_t$ be the value vector.

Each batch row contains one sequence. Optional Boolean validity `[B,T]` uses true for a valid
token and supports right padding. Omitted validity means every token is valid. The same validity
$m_t$ applies to the query and the key/value update at position $t$.

Mass $A$ and weighted value $U$ start at zero for each sequence and head. For each slot,

$$
A_{t,s} = A_{t-1,s} + m_t k_{t,s},\qquad
U_{t,s} = U_{t-1,s} + m_t k_{t,s} v_t.
$$

A valid query at $t$ sees exactly the valid keys in its own sequence at positions $j\le t$. Insert
the current key/value before readout. Invalid positions leave the summary unchanged and produce
zero context before the model output projection. Use Boolean selection to canonicalize masked
Q/K/V before Q/K processing and the value outer product, and to gate updates and context. This
keeps masked NaN payloads from entering the prefix. The initial dtype for the inputs and prefix
accumulation is FP32.

### CUDA input placement

With `flex,native-cubecl-cuda`, the public `cubecl_cuda_forward` accepts plain FP32 Flex
inputs and stages them on CUDA device `0`. Q, K, V, planes, optional learned scale and validity,
and both optional carry tensors share one input device. A CUDA-resident call uses its existing
device. The result context and summaries reside on the selected CUDA device.

The Flex path validates shapes, storage and the logical byte budget before checking for a CUDA
device. Its budget includes the resident CUDA workspace and uploaded inputs, including four
bytes per validity element in the staged Boolean mask. The estimate excludes host conversion
buffers and allocator padding. An unavailable device returns `CudaDeviceUnavailable`. For a
subsequent call using returned CUDA summaries, place the other inputs on the same CUDA device.
The model cache continues to use its CUDA-resident entry point. [RACEDEC063](DECISIONS.yaml)

## Mode readout

For `PaperRatio`, sum over every table and bucket before dividing.

$$
n_t=\sum_s q_{t,s} U_{t,s},\qquad
d_t=\sum_s q_{t,s} A_{t,s},\qquad
y_t=n_t/d_t \quad \text{for valid }t\text{ with }d_t>0.
$$

The paper's table averages multiply both $n_t$ and $d_t$ by $1/L$, which cancels in the ratio.
Use the direct positive denominator with no epsilon. For an invalid query or a zero-mass readout
($d_t=0$), select a safe denominator of one before division and then select zero context. This
readout contributes zero local adjoints. If FP32 underflow produces zero overlap on a nonempty
valid prefix, record it as a numerical failure in stress tests.

For `RepoBucketMean`, divide within each bucket before summing all table and bucket contributions.

$$
y_t=\sum_s q_{t,s}\frac{U_{t,s}}{A_{t,s}+\epsilon},\qquad \epsilon=10^{-6}
\quad \text{for valid }t.
$$

The epsilon is added to each bucket mass. An empty bucket has zero weighted value and a positive
denominator, so its contribution is zero. Table outputs sum. An invalid query selects zero context
and contributes zero local adjoints.

## Semantics metadata

Record operator semantics version `1` and the mode in each RACE artifact. A run or checkpoint
must identify its equation, table reduction, denominator policy and epsilon, visibility and
accumulation dtype, table and plane counts, plane layout and sharing policy, and Q/K preprocessing
and assignment scale. Persist the actual planes for reproducibility. Validate the combination on
load and reject unsupported versions and settings that contradict their declared mode.

| Mode | Table reduction | Denominator | Initial Q/K and scale profile |
| --- | --- | --- | --- |
| `PaperRatio` | Sum numerator and mass independently across tables, then divide | Direct positive mass with safe zero branch. Epsilon absent. | Safe unit-L2 Q/K after position processing, with fixed $\beta=1$ for the initial Burn model. Record the beta configuration. |
| `RepoBucketMean` | Sum table outputs after per-bucket normalization | Bucket mass plus $10^{-6}$ | Supplied Q/K for operator parity, with fixed post-tanh scale $1/\sqrt D$ and upstream `M=1`. Record upstream preprocessing explicitly for an end-to-end reproduction. |

## Exact readout fixtures

The [v1 fixtures](fixtures/mode_contract_v1.yaml) each represent one batch item and head. They
use synthetic assignments, including hard one-hot rows, to isolate the readout from softmax.
Assignments have shape `[T,L,R]`, values and expected contexts have shape `[T,D]`, and validity
has shape `[T]`. Integers and quoted fractions encode exact rational scalars.

- **Unequal bucket mass.** After the second insertion, the masses are $(3/2,1/2)$ and the weighted
  values are $(6,4)$. Equal query weights give `PaperRatio` context $5$ and `RepoBucketMean`
  context $3/(3/2+\epsilon)+2/(1/2+\epsilon)$, about $6$.
- **Multi-table reduction.** At the first token both tables select the current value $(4,2)$.
  `PaperRatio` returns $(4,2)$ and `RepoBucketMean` returns $(8,4)/(1+\epsilon)$.
  At the second token the selected bucket has mass $2$ and weighted value $(8,10)$ in the first
  table and mass $1$ and weighted value $(4,8)$ in the second. `PaperRatio` returns $(4,6)$,
  whereas averaging separately normalized tables gives $(4,6.5)$. `RepoBucketMean` returns
  $(8,10)/(2+\epsilon)+(4,8)/(1+\epsilon)$.
