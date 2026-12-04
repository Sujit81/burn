# RACE Attention and Burn: Technical Comparison and Port Plan

**Status:** source study and implementation design  
**Date:** 2026-12-03  
**Burn source:** tag **v0.23.0-pre.2**; analysis branch **dev/01_race**  
**RACE source:** **sahiljoshi515/RACE_Attention**, main at **87219986b515ad77a865709186c8888f9a7a17b3**  
**Paper:** *RACE Attention: A Strictly Linear-Time Attention Layer for Training on Outrageously Large Contexts*, arXiv:2510.04008v5, accepted at ICLR 2026

---

## 1. Scope and reading guide

This document separates four things that are easy to conflate:

1. **Burn's existing exact scaled dot-product attention** and its CPU/GPU implementations.
2. **RACE as defined in the paper**, including its non-causal approximation guarantee and causal algorithm.
3. **RACE as implemented in the current GitHub repository**, including the Python reference, custom CPU/CUDA kernels, and nanochat example.
4. **A proposed Burn implementation**, which must choose which RACE equations it promises to reproduce.

The comparison covers the complete LLM path around attention: token and position inputs, Q/K/V formation, attention, residual and feed-forward layers, loss and gradients, prefill, incremental decoding, caches, device kernels, precision, and evaluation. RACE changes the attention operator; it does not replace the tokenizer, embedding table, positional mechanism, Transformer residual stream, MLP, output projection, language-model head, or sampling policy.

The most important implementation finding is the equation difference in Section 6. The current repository's causal reference and kernels agree with one another, but their output equation is not the causal equation printed in the paper. A Burn port should freeze that semantic contract before optimizing kernels.

---

## 2. Comparison axes

These are the axes used in the tables below.

| Axis | What it answers |
|---|---|
| Model location | Which Transformer stage changes, and which surrounding stages stay the same? |
| Similarity and normalization | Does attention use scaled dot-product softmax or a normalized angular-kernel estimate? |
| Approximation target | Is the target standard softmax, powered angular attention, or a repository-specific bucket estimator? |
| Arithmetic and memory | How do costs grow with context length, head width, tables, and buckets? |
| Quality and guarantees | What is measured, what has a theorem, and under which assumptions? |
| Training and gradients | Which activations are saved or recomputed, and how does backward propagate through prefix states? |
| Causality and masking | Are causal, padding, local-window, arbitrary, and additive masks supported? |
| Decode state | Does generation store token-level K/V or fixed-size bucket summaries? |
| Head layouts | Are MHA, GQA, and MQA supported? |
| Position and model features | What happens with RoPE, QK normalization, bias, dropout, and residual scaling? |
| Runtime and precision | Which CPU/GPU kernels, dtypes, device routes, and deterministic settings exist? |
| Evidence and maturity | Are claims from a single operator, a full model, a test, or a benchmark? |
| Port effort | What belongs in a Burn module, backend operation, CPU kernel, GPU kernel, and inference cache? |

---

## 3. Notation

| Symbol | Meaning |
|---|---|
| \(B\) | Batch size |
| \(N\) | Sequence length |
| \(D\) | Model width |
| \(H\) | Number of query heads |
| \(d_h=D/H\) | Per-head query/key/value width for ordinary MHA |
| \(H_{kv}\) | Number of key/value heads; \(H_{kv}=H\) for MHA, smaller for GQA/MQA |
| \(P\) | Number of random hyperplanes per RACE table; code names include K or Kbits |
| \(R=2^P\) | Number of hypercube corners / buckets per table |
| \(L\) | Number of independent hash tables |
| \(S=LR\) | Number of table-bucket summaries per head in the flattened repository code |
| \(M\) | Extra ensemble dimension in repository code; not a parameter in the paper's algorithm |
| \(\beta\) | Soft-assignment temperature in the paper |
| \(\gamma\) | Power/sharpening degree of the angular similarity; the paper relates it to \(P\) for the LSH collision kernel |
| \(\epsilon\) | Numerical stabilizer added to bucket mass |

For one attention head, \(Q,K,V\in\mathbb{R}^{N\times d_h}\). The same operation is applied to each batch/head group. When formulas use a single \(N,d\), batch and head axes are omitted for readability.

---

## 4. Where attention sits in an LLM

### Overall training and inference flow

The left branch computes next-token loss and gradients. The right branch uses the same Transformer blocks to produce a next token. RACE sits inside each decoder block where the attention context is computed.

```mermaid
flowchart TD
  IDs["Token IDs"] --> Emb["Token and position embeddings"]
  Emb --> Blocks["Repeated decoder blocks"]
  Blocks --> FinalNorm["Final normalization"]
  FinalNorm --> Head["Vocabulary projection"]
  Head --> Logits["Next-token logits"]
  Logits --> Loss["Training: shifted cross-entropy"]
  Loss --> Backward["Backpropagation"]
  Backward --> Update["Optimizer update"]
  Logits --> Sample["Inference: choose next token"]
  Sample --> Append["Append token and update per-layer state"]
  Append --> Blocks
```

### One decoder block

The surrounding computations remain familiar Transformer operations. Position-dependent transformations such as RoPE are applied to Q/K before the attention operator. The exact order of normalization and residuals depends on the model architecture.

```mermaid
flowchart TD
  X["Hidden state x"] --> NormA["Attention normalization"]
  NormA --> QKV["Q, K, V projections"]
  QKV --> Position["RoPE or other position transform"]
  Position --> Race["RACE or exact attention"]
  Race --> OutProj["Output projection"]
  OutProj --> ResidualA["Attention residual"]
  X --> ResidualA
  ResidualA --> NormF["Feed-forward normalization"]
  NormF --> MLP["MLP or gated feed-forward"]
  MLP --> ResidualF["Feed-forward residual"]
  ResidualA --> ResidualF
  ResidualF --> Next["Next decoder block"]
```

### RACE operator flow

```mermaid
flowchart TD
  QKV["Post-position Q, K, V"] --> Project["Project Q and K through random planes"]
  Project --> SoftHash["tanh, corner logits, softmax over R corners"]
  SoftHash --> Prob["Query and key bucket probabilities"]
  Prob --> Prefix["Accumulate key mass A and weighted values B"]
  Prefix --> Readout["Read bucket summaries with query probabilities"]
  Readout --> Normalize["Apply the selected normalization equation"]
  Normalize --> Context["Per-head attention context"]
  Context --> OutProj["Output projection and residual path"]
```

For non-causal attention, the bucket summaries cover the full key sequence. For causal attention, the summary at token \(t\) must contain keys only through \(t\).

---

## 5. The two attention formulations

### 5.1 Exact scaled dot-product attention

For query \(q_i\), key \(k_j\), and value \(v_j\), standard attention computes:

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt{d_h}} + b_{ij},
\qquad
a_{ij}=\frac{\exp(s_{ij})}{\sum_{j'\in\mathcal{A}(i)}\exp(s_{ij'})},
\qquad
o_i=\sum_{j\in\mathcal{A}(i)}a_{ij}v_j.
$$

\(\mathcal{A}(i)\) is the set of visible keys after causal and other masks. Exact softmax weights are nonnegative and sum to one for each query. Exact attention can preserve arbitrary score masks/biases because it evaluates the pairwise scores directly.

A naive implementation materializes \(QK^\top\), costing \(O(BHN^2)\) score storage. Flash-style exact attention tiles the computation and uses an online softmax recurrence, avoiding storage of the full matrix. It still computes all query-key interactions, so arithmetic remains \(O(BHN^2d_h)=O(BN^2D)\).

### 5.2 RACE's target similarity

RACE changes the similarity function before it sketches the attention output. Define cosine and angular similarity:

$$
c(q,k)=\frac{q^\top k}{\lVert q\rVert_2\lVert k\rVert_2},
\qquad
a(q,k)=1-\frac{\arccos(c(q,k))}{\pi}.
$$

The target kernel is a sharpened angular similarity:

$$
\kappa_\gamma(q,k)=a(q,k)^\gamma.
$$

The corresponding normalized similarity attention is:

$$
o_i^{(\gamma)}
=
\frac{\sum_j \kappa_\gamma(q_i,k_j)v_j}
     {\sum_j \kappa_\gamma(q_i,k_j)}.
$$

This target is not standard softmax. Larger \(\gamma\) sharpens the angular kernel and can make its behavior resemble softmax on tested score distributions, but that resemblance is empirical. The paper's theorem bounds the sketch against powered-angular attention; it does **not** bound total error against exact softmax.

For random Gaussian hyperplanes, the hard collision probability of two vectors is angular similarity. Concatenating \(P\) independent hyperplanes raises the collision probability to the \(P\)-th power, which motivates \(\gamma=P\). Increasing \(P\) also increases the bucket count exponentially: \(R=2^P\).

### 5.3 Differentiable soft assignments

For table \(\ell\), RACE samples a random projection matrix \(W^{(\ell)}\in\mathbb{R}^{P\times d_h}\). Let \(\mathcal{V}=\{-1,+1\}^P\) be the \(R\) corner vectors. The paper's differentiable assignment is:

$$
\phi_r^{(\ell)}(x)
=
\frac{\exp\{\beta\,\tanh(W^{(\ell)}x)^\top v_r\}}
     {\sum_{r'=1}^{R}\exp\{\beta\,\tanh(W^{(\ell)}x)^\top v_{r'}\}}.
$$

This softmax is **over the \(R\) corner labels for one vector**. It is a differentiable bucket assignment, not the Transformer's query-to-key softmax.

The checked-out code does not use one assignment parameterization everywhere. The causal path in
`scaling/race_common.py` and `misc/race.py` forms corner logits from
\((\tanh(Wx)/\sqrt{d_h})^\top v_r\); this is a fixed dimension scaling, not the paper's
trainable \(\beta\). Several non-causal scripts and `benchmark_time.py` instead divide the tanh
projection by a learned positive temperature \(\tau\), which corresponds to an effective
\(\beta=1/\tau\) in the paper's expression. These paths should be treated as separate experiment
configurations. The angular target itself is invariant to rescaling Q/K, but finite-temperature
soft assignments depend on the magnitude of the projected inputs.

The approximate pairwise kernel is:

$$
\widehat{\kappa}(q_i,k_j)
=
\frac{1}{L}\sum_{\ell=1}^{L}
\phi^{(\ell)}(q_i)^\top\phi^{(\ell)}(k_j).
$$

RACE never needs to materialize this \(N\times N\) matrix. It distributes query and key mass over a small set of bucket summaries.

---

## 6. RACE aggregation equations and a paper-to-code mismatch

### 6.1 Paper's non-causal algorithm

For each table \(\ell\), form key mass and value sums:

$$
A^{(\ell)}_r=\sum_{j=1}^{N}\phi_r^{(\ell)}(k_j),
\qquad
B^{(\ell)}_{r,:}=\sum_{j=1}^{N}\phi_r^{(\ell)}(k_j)v_j^\top.
$$

For each query \(i\), compute:

$$
\mathrm{Num}_i
=
\frac{1}{L}\sum_{\ell=1}^{L}
\sum_{r=1}^{R}\phi_r^{(\ell)}(q_i)B^{(\ell)}_{r,:},
\qquad
\mathrm{Den}_i
=
\frac{1}{L}\sum_{\ell=1}^{L}
\sum_{r=1}^{R}\phi_r^{(\ell)}(q_i)A^{(\ell)}_r,
$$

$$
\widehat{o}_i=\frac{\mathrm{Num}_i}{\mathrm{Den}_i}.
$$

This is the paper's Algorithm 1. The denominator combines the query-weighted mass over all buckets and tables.

### 6.2 Paper's causal algorithm

The causal variant makes each summary a prefix over visible keys. For token \(t\):

$$
A^{(\ell)}_{t,r}
=
\sum_{\tau\le t}\phi_r^{(\ell)}(k_\tau),
\qquad
B^{(\ell)}_{t,r,:}
=
\sum_{\tau\le t}\phi_r^{(\ell)}(k_\tau)v_\tau^\top.
$$

Then:

$$
n_t^{(\ell)}
=
\sum_r\phi_r^{(\ell)}(q_t)B^{(\ell)}_{t,r,:},
\qquad
d_t^{(\ell)}
=
\sum_r\phi_r^{(\ell)}(q_t)A^{(\ell)}_{t,r},
$$

$$
\widehat{o}_t
=
\frac{\frac{1}{L}\sum_\ell n_t^{(\ell)}}
     {\frac{1}{L}\sum_\ell d_t^{(\ell)}}.
$$

The common \(1/L\) cancels in the final ratio. This is Algorithm 2 in the paper.

### 6.3 Current repository's causal readout

The current repository's PyTorch causal reference in **scaling/race_common.py** and **misc/race.py**, and the CPU/CUDA paths that match that reference, instead compute per-bucket prefix means:

$$
E_{t,s,:}
=
\frac{B_{t,s,:}}{A_{t,s}+\epsilon},
\qquad
\widetilde{o}_t
=
\sum_{s=1}^{S}p^Q_{t,s}E_{t,s,:}.
$$

Here \(s\) flattens \((\ell,r)\). The code first divides every bucket's value sum by that bucket's own mass, then mixes those means with the query probabilities. Since each table's query probabilities sum to one over its \(R\) buckets, flattening and summing across \(L\) tables also sums \(L\) table outputs; the current readout has no explicit division by \(L\).

This is generally different from the paper's ratio of total weighted value sum to total weighted mass. It is equivalent only under special bucket-mass conditions. The difference can affect both which keys receive influence and the output scale. This document does not label it a confirmed bug: it is a semantic divergence that must be resolved before porting or claiming paper-equivalent behavior.

For example, with one table and two buckets, let query masses be \((0.5,0.5)\), key masses be
\((10,1)\), and bucket means be \((0,10)\). The repository readout is
\(0.5\cdot0+0.5\cdot10=5\). The paper ratio is
\((0.5\cdot10\cdot0+0.5\cdot1\cdot10)/(0.5\cdot10+0.5\cdot1)=5/5.5\approx0.909\).
This small case makes clear why kernel parity against the repository reference cannot establish
paper-equation parity.

The same per-bucket-mean readout appears in the repository's non-causal benchmark implementation. The current CUDA correctness harness compares its kernels against the repository's own cumulative-sum reference, so those tests establish CPU/CUDA agreement with that reference; they do not establish equality to Algorithm 2's printed equation.

**Recommended contract for a Burn prototype:** keep both definitions explicit in the reference stage: **PaperRatio** for the paper equations and **RepoBucketMean** for checkpoint/benchmark reproduction. Choose the primary production behavior only after comparing forward values, gradients, training curves, and model quality. Do not hide the choice behind an undocumented normalization constant.

---

## 7. Approximation guarantee and its limits

For the paper's **non-causal** algorithm, under its stated assumptions, the paper gives:

$$
\lVert\widehat{O}-O\rVert_{\mathrm{rms}}
=
\mathcal{O}\!\left(
\frac{P}{\beta}+
\sqrt{\frac{\log(N/\delta)}{L}}
\right)\lVert V\rVert_F
$$

with probability at least \(1-\delta\). \(O\) is the normalized powered-angular attention output with \(\gamma=P\), not standard softmax.

The proof setup explicitly assumes unit-L2 query and key vectors, in addition to its row-normalization and spectral/conditioning assumptions. The paper's algorithm box does not show an explicit Q/K normalization step. In the current repository, nanochat applies RMSNorm to Q/K and then scales them by 1.2; that is not unit-L2 normalization. The smaller LM and ViT paths pass projected Q/K directly. Therefore the theorem's applicability to these code paths is an empirical/open question unless the proof assumptions are enforced or a matching result is established. Near-zero total similarity for a query also violates stable row normalization.

The displayed two-term bound is the paper's simplified form. The appendix bound before absorbing terms includes

$$
\mathcal{O}\!\left(
\frac{P}{\beta}
+\sqrt{\frac{\log(2N/\delta)}{L}}
+\frac{\log(2N/\delta)}{L}
+P e^{-c\beta}
\right)\lVert V\rVert_F.
$$

The shorter form is used when \(L\) is at least on the order of \(\log(N/\delta)\) and the exponential term is negligible. The error terms have different causes:

- \(P/\beta\): soft-assignment bias; increasing temperature reduces smoothing bias.
- \(\sqrt{\log(N/\delta)/L}\): random-table variance; more independent tables reduce variance.

For fixed \(P,L\), the algorithm is linear in \(N\). If \(L\) grows like \(\log N\) to control the bound as \(N\) grows, the resulting cost is \(O(N\log N)\), with \(P,R,d_h\) fixed.

The causal Algorithm 2 is implemented, but the paper explicitly leaves a corresponding causal approximation proof open. For causal LLM work, the quality of prefix-causal RACE therefore needs empirical validation. Further, because the current repository readout differs from Algorithm 2, the theorem should not be attached to that repository readout without a separate proof.

---

## 8. Component-by-component comparison

### 8.1 Mathematics and model semantics

| Component | Burn exact attention | RACE paper | Current RACE repository | Burn port implication |
|---|---|---|---|---|
| Q/K/V projections | Learned linear projections; standard MHA splits into heads. | Same learned projections; RACE begins after Q/K/V exist. | RACEAttention has q/k/v/o linear layers; nanochat has model-specific projections. | Preserve the host model's projections and head layout. Add an opt-in operator/module after projection. |
| Position signal | Applied by the model; low-level exact attention can also accept score bias. | The paper algorithm operates on supplied Q/K; position may be encoded in Q/K or a supported mask/bias extension. | nanochat applies RoPE and QK normalization before RACE. | Apply RoPE/QK normalization before RACE when matching a model. Validate the scale/normalization because RACE's soft assignments depend on projected values. |
| Similarity | \(q^\top k/\sqrt{d_h}\), then optional bias and softmax. | \(a(q,k)^\gamma\), approximated via soft bucket features. | Uses tanh-projected vectors, corner logits, then softmax over corners. | Document the change in inductive bias; compare to exact softmax and the unsketched angular target. |
| Assignment scale and theorem inputs | Exact dot-product scale is fixed by head width. | Paper uses \(\beta\) and the proof assumes unit-L2 Q/K. | Causal reference uses \(\tanh(Wx)/\sqrt{d_h}\) with fixed scaling; other scripts use trainable reciprocal temperature. Nanochat RMS-normalizes Q/K then multiplies by 1.2; smaller model paths use projected Q/K. | Keep the input normalization and temperature explicit; do not claim the proof covers a code path until its assumptions are checked. |
| Probability normalization | For each query, exact weights over visible keys sum to one. | Combine estimated numerator and denominator, then divide globally per query. | Causal and non-causal reference divides each bucket's value sum by its bucket mass, then sums query-weighted means across buckets/tables. | The first design decision is which equation to implement; repository parity is not paper parity. |
| Randomness | No random feature map in attention. | Random Gaussian hyperplanes; \(L\) independent tables. | Planes and corner prototypes are buffers; seeds are available in the scaling path and are layer-specific in nanochat. | Store deterministic planes/prototypes with model state or derive from a documented seed policy. |
| Number of buckets | No bucket parameter. | \(R=2^P\); \(L\) reduces estimator variance. | \(S=L2^K\); code-only \(M\) may average additional sketches. | Expose \(P,L,\beta,\epsilon,\text{seed}\) as explicit config fields; benchmark the exponential \(P\) cost. |
| Ensemble behavior | No random feature ensemble. | \(L\) independent tables contribute to one global ratio. | \(M\) is code-only; when `share_planes=True`, repeated copies use the same planes and inputs, so outputs are identical before averaging. | Avoid redundant work or make the planes independent; distinguish averaging outputs from pooling numerator and denominator. |
| Causal visibility | Exact causal mask is applied to each query-key score. | Prefix bucket mass/value statistics encode causality. | Causal prefix scan is implemented; current chat path ignores sliding-window mode. | Begin with full-prefix causal self-attention. Add other masks as separate, specified features. |
| Attention weights | Burn MHA returns a dense attention-weight tensor as well as context. | Attention context is produced without a dense pairwise matrix. | RACE wrappers return context, not an \(N\times N\) probability matrix. | Use a distinct RACE module/output contract; do not promise dense weights without reintroducing quadratic storage. |
| Dropout | Burn MHA applies dropout to attention weights; the low-level attention primitive documents no dropout. | Not a defining part of the sketch. | RACE wrappers apply dropout after the output projection/block, not the same as independent dropout on each key probability. | Match the intended training recipe explicitly; do not treat the two dropout placements as equivalent. |
| Backward | Exact softmax derivatives; specialized backend path may use output and log-sum-exp instead of saving scores. | Differentiates through soft assignments and bucket summaries. | CUDA custom backward uses forward prefix reconstruction and reverse/suffix scans; CPU custom backward has a separate implementation. | Compare gradients against an equation-matched autodiff reference before kernel tuning. |
| Attention state at inference | Burn cache stores token-level K/V (possibly paged); each query attends to cached tokens. | Prefix \(A,B\) are sufficient statistics that can be incrementally updated. | The chat path raises **NotImplementedError** when a KV cache is passed. | Add a new RACE summary cache rather than trying to reinterpret the existing raw-KV cache. |

### 8.2 Cost and memory

The asymptotic RACE estimates below use the paper algorithm and fixed \(P,L\). Code-specific ensemble size \(M\) multiplies the corresponding work if independent ensembles are used.

| Workload or structure | Exact softmax / Flash-style attention | RACE | Practical reading |
|---|---|---|---|
| Pairwise attention arithmetic | \(O(BHN^2d_h)=O(BN^2D)\) | \(O(MBHLNRd_h)\), plus soft-hash projection/logit work | For fixed \(P,L,M\), RACE is linear in \(N\); it does more work than the leading term suggests because it projects Q/K and forms soft assignments. |
| Soft-hash front end | None | Projection \(O(MBHLNPd_h)\); corner logits \(O(MBHNLPR)\) | \(R=2^P\): raising \(P\) increases bucket count exponentially. |
| Bucket aggregation/readout | All visible query-key pairs | \(O(MBHLNRd_h)\) | The reduced pairwise work is the source of long-context scaling. |
| Naive score memory | \(O(BHN^2)\) | No \(N\times N\) matrix | A naive exact baseline can run out of memory early. |
| Flash-style exact extra attention memory | \(O(BHNd_h)\) plus per-row/tile state | Paper's non-causal summary storage: \(O(MBHL(NR+Rd_h))\), plus token activations | Flash attention is still exact and quadratic in compute; it already removes the full score matrix from memory. |
| RACE causal training memory | Exact Flash-style extra memory remains linear in sequence length | The ideal running state is \(O(MBHLRd_h)\) per layer for independent ensembles, but outputs/gradients still require sequence-sized tensors. Current GPU code stores bucket probabilities and chunk partials. | Separate the algorithm's running state from all activations and backward workspaces. |
| Current repository CPU causal wrapper | Exact CPU SDPA implementation-dependent | Expands values to \(V_{flat}\in\mathbb{R}^{(MBH)\times S\times N\times d_h}\) and materializes prefix means \(E\) of the same sequence scale; autograd saves both. | Training therefore carries multiple \(O(MBHNSd_h)\) buffers, not just the prefix output. The wrapper is not the compact running-state implementation needed to reproduce extreme-length CPU claims. |
| One-token decode | With raw KV cache, attention against the prefix costs \(O(BHNd_h)\) per step. | With cached \(A,B\), update/readout costs \(O(BHLRd_h)\) per step. | This is a promising RACE decode path, but the current repository does not implement it. |
| Other Transformer work | QKV/output projections and MLP remain \(O(BND^2)\) for standard widths. | Unchanged by replacing attention. | At moderate \(N\), MLP/projections, output vocabulary projection, memory traffic, and soft-hash constants can dominate. |

For intuition, a common small sketch such as \(P=3,L=3\) gives \(R=8,S=24\) summaries per head. The rough comparison \(N\) versus \(LR\) is only a complexity intuition, not a crossover prediction: it omits soft-hash projections, table reductions, kernel launch/scheduling costs, dtype conversions, and memory movement.

### 8.3 LLM capability and compatibility matrix

| LLM concern | Burn support in this source version | RACE paper/repository status | Work required for a useful Burn RACE path |
|---|---|---|---|
| Decoder-only causal self-attention | Exact causal attention options and Transformer cache APIs exist. | Paper gives causal prefix algorithm. Repository has causal CPU/CUDA scans. | Implement paper and repository references separately; then add the chosen causal op. |
| Bidirectional encoder attention | Exact masks and attention exist. | Paper's theorem and non-causal algorithm cover this setting. | Good first correctness target; verify whether task scripts use the same non-causal formula. |
| GQA/MQA | Burn's low-level exact op validates query-head groups over KV heads. | Current nanochat RACE asserts \(H=H_{kv}\); it has no GQA route. | Define whether summaries are per KV head or query head; add group mapping and tests. |
| RoPE / QK norm | Model-side operations are independent of the low-level exact attention op. | nanochat applies RoPE, QK norm, and Q/K scaling before RACE. | Preserve those steps and calibrate RACE assignments with the transformed Q/K distribution. |
| Padding and segment masks | Exact attention supports masks; MHA has padding and attention masks. | Prefix summary assumes every preceding key is visible unless explicitly gated. | Multiply key contributions by valid-token masks; reset or segment state at packed-sequence boundaries. |
| Sliding window | Exact primitive supports sliding-window options. | Current RACE chat says window size is ignored; prefix state is global. | Implement expiration with subtractable bucket contributions/ring state, or defer as unsupported. |
| Arbitrary attention mask | Exact primitive evaluates the mask per query/key pair. | One cumulative summary cannot represent arbitrary visibility without extra structure. | Define supported mask families; use exact fallback for unsupported masks. |
| Additive bias / ALiBi | Exact low-level primitive accepts additive score bias. | Not directly represented by the current random bucket summary. | Derive a feature-compatible bias scheme or route to exact attention. |
| Attention dropout | Standard high-level MHA applies weight dropout. | Repository dropout placement differs from exact per-key dropout. | Specify the training behavior and compare matched training recipes. |
| Cross-attention | Burn has a separate cross-attention module and exact op. | Main RACE model wrappers are self-attention-oriented; no general cross-cache path is evident in current API. | Later add unequal query/key lengths after self-attention semantics are settled. |
| Inference cache / continuous batching | Burn exposes raw/paged K/V cache metadata at low level and high-level MHA caches. | No RACE incremental KV-cache in current chat implementation. | Add fixed-size RACE summaries plus sequence position, reset, clone/beam, batch-slot reuse, and serialization behavior. |
| Precision | Burn attention paths are backend/dtype dependent; Flex computes f16/bf16 through f32 in its CPU implementation. | Current causal CPU/CUDA extensions require fp32 for their attention kernels; nanochat casts Q/K/V to fp32 around RACE. | Start with fp32 parity; measure memory/bandwidth; then add lower-precision storage with stable accumulation. |
| Full-model quality | Burn provides training/loss/optimizer/model infrastructure, not a quality guarantee. | Paper has task-level results; current nanochat example reports a large quality gap to its softmax baseline. | Use matched training budgets and long-context retrieval/LM evaluations before making a model-level claim. |

### 8.4 Source-level implementation audit

| Area | Current source observation | Consequence |
|---|---|---|
| Paper and repository formulas | Paper Algorithm 1/2 uses a global numerator/denominator ratio. Current repository references use a bucket-local mean followed by query-weighted summation across flattened table-bucket slots. | Make **PaperRatio** versus **RepoBucketMean** an explicit semantics decision. |
| Table averaging | Paper averages numerator and denominator over \(L\); the ratio cancels the common average. Current flattened readout sums each table's query mixture and does not divide by \(L\). | The output scale and inter-table weighting differ from the printed equation. |
| Temperature | Paper reports trainable \(\beta\). Current causal **race_common.py** uses fixed scaling by \(\sqrt{d_h}\), and **misc/race.py** leaves learnable temperature commented out. Some task-local non-causal scripts and **benchmark_time.py** do train a temperature. | Port the chosen temperature parameterization per experiment; these repository paths are not identical. |
| Ensemble dimension \(M\) | \(M\) is not a paper parameter. With `share_planes=True`, ensemble copies reuse the same planes and inputs, so outputs match and averaging adds no variance reduction. Independent planes are required for independent sketches. | Avoid paying for redundant copies; specify whether \(M\) averages outputs or pools statistics, and whether its planes are independent. |
| CPU path | **race_prefix_mean_flat** is an OpenMP prefix-mean kernel with fp64 accumulation. Its wrapper expands values to \(V_{flat}\), computes full prefix means \(E\), and the custom autograd function saves both for backward. | A streaming CPU training kernel with controlled backward workspace is still needed for very long sequences. |
| CUDA path | Forward uses chunk partial sums, scans chunk offsets, and reads each token's prefix. Backward reconstructs prefix states and uses reverse/suffix scans. The kernel path is fp32; backward guards \(S\le1024\). Floating-point `atomicAdd` accumulates bucket contributions. | This is a useful algorithmic blueprint, not a Burn kernel that can be copied without adapting layouts, dispatch, and dtype policy. Atomic accumulation order is not a cross-device bitwise-determinism guarantee; test numerical tolerances. |
| Correctness tests | CUDA tests compare against the repository's own cumulative-sum reference and exercise forward/backward shapes up to \(T=65536\). | Add an independent paper-equation reference and softmax/angular comparisons; code-kernel parity alone is not enough. |
| Model integration | Current nanochat path applies RoPE and RMS QK norm, scales Q/K by 1.2, casts Q/K/V to fp32, requires ordinary MHA, ignores the configured sliding window, and rejects a K/V cache. `GPT.generate` recomputes the prefix. | The example demonstrates model integration, not efficient incremental decode or theorem-assumption enforcement. |
| Repository crosswalk | Some `docs/agent-context` crosswalk pages name snapshot `c620cdc`; their line anchors and mapping of `race_prefix_ref` to paper Algorithm 1 are stale for this checkout. | Use source at the pinned HEAD and paper equations as authorities; treat the crosswalk as navigation only. |

---

## 9. Evidence: what has been demonstrated

| Evidence | Reported result | What it establishes | What it does not establish |
|---|---|---|---|
| Paper long-document classification | At 64K on a 40 GB A100, RACE \(P=3,L=3\): 97.92% accuracy, 584 s/epoch train, 22.5 s test; FlashAttention-2: 97.0%, 1645 s/epoch, 47 s test. | A strong result on one reported long-document task and configuration. | General softmax parity for all tasks, models, data distributions, or hardware. |
| Paper kernel/primitive scaling | Single-layer forward/backward stress tests report up to 12M tokens on GH200 GPU and 75M on Intel Xeon Gold 5220R CPU. The setup is batch 1, 4 heads, head width 128. | The operator's reported scaling under a deliberately isolated setup. | A full-model context window, end-to-end training run at those lengths, or reproduction by every current repository path. |
| Paper diverse tasks | Classification, autoregressive LM (WikiText-103/PTB), masked LM (TinyStories), ViT, and Long Range Arena tasks are included. | Breadth beyond one dataset family. | Large-scale modern pretraining or instruction-tuned model quality. |
| Current repository's nanochat example | A 24-layer, approximately 1.384B-parameter RACE model trained for 5.84B tokens is included. Its README reports CORE 0.098 versus 0.263 for the softmax baseline. | A valuable warning that replacing attention at full-model scale can carry a substantial quality cost in that run. | A universal result for every RACE setup; the repository itself labels this a research artifact. |
| Current repository's archived CPU sweep | A historical committed result file reports a 1.384B full-model CPU forward at \(T=2048\): RACE 3707 ms vs PyTorch CPU SDPA 3103 ms. RACE remained slower through \(T=8192\), with the gap narrowing from 1.54× to 1.11×. | At moderate context, optimized exact CPU attention can win on constants despite worse asymptotic complexity. | A measured crossover; the report says any crossover is beyond 8192 and does not provide a longer full-model timing. |
| CPU prefix-kernel microbenchmark | Historical results report 4.2×–11× over a PyTorch cumulative-sum reference for the prefix-mean kernel at tested shapes \(T=512\)–4096. | The custom prefix primitive improves over a materializing generic reference. | RACE beats exact CPU SDPA end-to-end; this is a different comparison. |

The distinction between operator-level and full-model evidence matters. Per layer, a decoder still performs attention projections, output projection, MLP, normalization, residual operations, vocabulary logits, optimizer work, and data movement. Reducing attention does not make the full model linear in all dimensions or remove activation/checkpoint/KV-state costs.

### Review and claim scope

The RACE repository includes reviewer and meta-review material linked to the [OpenReview discussion](https://openreview.net/forum?id=RR8Lh8RHgA). The discussion calls for careful framing of the very-long-context results because the largest figures are isolated attention-layer tests, and it situates the method against earlier sketching/LSH approaches such as YOSO. That context does not invalidate the reported results; it means novelty, crossover, and full-model claims should be tied to the exact experiment and baseline. The strongest evidence in this review remains the paper's task/kernel experiments and the repository's own reproducible code paths, each with its scope stated above.

---

## 10. Burn implementation surfaces

| Burn surface | Current role | RACE relevance |
|---|---|---|
| **crates/burn-nn/src/modules/attention/mha.rs** | High-level MHA with learned Q/K/V/output projections, masks, attention weights, dropout, and module cache. Its attend path composes score matmul, softmax, and value matmul. | Natural model-level reference, but its returned dense weights do not fit a linear-memory RACE contract. Add an opt-in RACE module/output. |
| **crates/burn-tensor/src/tensor/module.rs** | Public lower-level Tensor::attention API, shape checks, and dispatch. | Exposes exact attention with masks, bias, options, and cache. Do not silently change its meaning from exact softmax to approximate angular attention. |
| **crates/burn-backend/src/backend/ops/modules/attention.rs** | Exact fallback and shared attention/cache logic. | Useful for baseline semantics and cache contracts; a new first-class RACE op could be introduced alongside attention. |
| **crates/burn-backend/src/backend/ops/modules/base.rs** | Backend module-operation trait, including attention, log-sum-exp forward, and backward contracts. | A specialized RACE op may need a new trait method or backend extension to carry \(P,L,\beta\), planes, causal mode, and custom state. |
| **crates/burn-cubecl/src/kernel/attention/** and **crates/burn-cubecl/src/ops/module.rs** | CubeCL attention execution and specialized backward path. | Kernel architecture reference for device dispatch/autotuning. RACE needs separate kernels; exact-score kernels cannot implement its different math. |
| **crates/burn-flex/src/ops/attention.rs** | CPU exact attention: small-shape naive route and tiled online-softmax route for larger shapes; supports f32/f64 and converts f16/bf16 through f32. | Good CPU exact baseline. A RACE CPU implementation can share Flex tensor/layout conventions but needs a custom bucket scan and gradient path. |
| **crates/burn-cubecl/src/ops/numeric.rs** and Flex cumulative operations | Cumulative-sum operations exist in backend code. | Suitable for a small tensor-composition reference, not a long-context implementation if it materializes all bucket prefixes. |
| **crates/burn-autodiff/**, **burn-dispatch/**, **burn-fusion/**, **burn-router/** | Decorate, route, record, or fuse backend operations. | A new first-class backend operation must preserve these execution modes. A high-level composition can prove math first but may create many kernels and large intermediates. |
| **crates/burn-backend-tests/** | Shared backend semantics and attention tests/benches. | Add the new op's forward/backward semantic tests and compare it against its matching reference. |
| **examples/text-generation/** | Example tokenizer, batching, embedding, Transformer, loss, training, inference-step, and checkpoint flow. | Reuse as a compact end-to-end integration target after the operator is validated. |

Burn's **MultiHeadAttention** and its lower-level **Tensor::attention** are separate execution surfaces in this source version. The high-level module composes tensor operations and returns weights. The low-level primitive has backend-specific exact-attention dispatch and cache options. A RACE implementation should be a separate, named attention path rather than an implicit behavior change to either surface.

### Extending Burn without losing runtime behavior

The contributor guide's operation workflow makes a custom kernel only one part of a first-class Burn op. The public API and checks must reach the backend operation contract through the bridge and dispatch layers; concrete backend implementations then need matching behavior in the execution modes the feature claims to support. For RACE, that means planning autodiff, shared IR/output metadata for fusion, routing, remote/capture handling where applicable, and shared backend tests. The local `#[backend_extension]` route can expose a custom operation outside Burn core, but it does not generate a kernel, custom gradient, fusion implementation, or remote handler. A decomposed default can use existing autodiff operations; optimized custom backward still needs an implementation.

For a CPU comparison, benchmark both Burn routes: `Device::cpu()` selects the CubeCL CPU runtime, while `Device::flex()` selects the separate pure-Rust Flex backend. They have different kernel and fusion behavior, so one timing should not be reported as “Burn CPU” without naming the route. Burn's exact attention is also conditional: CubeCL has specialized paths for supported shapes/options, while unsupported combinations may use decomposed operations; Flex selects between naive and online-softmax implementations. These exact paths are the relevant baselines for a RACE port.

---

## 11. Burn versus PyTorch for this work

| Concern | Current PyTorch RACE repository | Burn in v0.23.0-pre.2 | Practical trade-off |
|---|---|---|---|
| Research iteration | Python references, notebooks, training scripts, and direct PyTorch autograd are already present. | Rust model code, typed tensor ranks, and backend-neutral APIs. | Python is the easier place to compare equations and reproduce repository behavior. |
| Existing RACE kernels | Custom C++/OpenMP CPU extension and custom CUDA extension; the Python wrapper owns autograd. | No RACE operator exists in this checkout. CubeCL and Flex provide extension points and distinct CPU/GPU routes. | A port is new implementation work, not a source translation. |
| Exact attention baseline | PyTorch SDPA and FlashAttention baselines are available in the repository's experiments. | Burn has exact attention primitives and CPU/GPU backend paths, with different optimization coverage. | Compare same shapes, dtype, masks, and model code; do not transfer PyTorch timings to Burn. |
| Autodiff | Custom torch.autograd.Function wraps C++/CUDA forward/backward. | Reverse-mode autodiff is backend-decorated; custom backend ops need integration into Burn's dispatch/autodiff paths. | Burn may give a cleaner Rust application stack, with more operator plumbing at first. |
| LLM ecosystem | Large PyTorch training/model ecosystem; current RACE nanochat integration uses PyTorch. | Smaller model ecosystem and a pre-release API snapshot; examples demonstrate training and Transformer components. | Prototype math in the existing RACE reference, then port the frozen semantic contract to Burn. |
| Inference cache | Current RACE nanochat has no RACE K/V-cache decode path. | Existing Burn cache stores token-level K/V and can be extended with a distinct summary-state design. | RACE needs a new cache format in either framework; Burn's existing raw-KV cache is not the RACE state. |

---

## 12. Four-level component classification

No component is deeper than four levels in this taxonomy.

| Level 1 | Level 2 | Level 3 | Level 4 |
|---|---|---|---|
| LLM input | Text processing | Tokenizer | Token IDs and special-token policy |
| LLM input | Sequence construction | Packing and batching | Targets, padding, segment boundaries |
| LLM model | Input representation | Embeddings | Token embedding and position signal |
| LLM model | Transformer block | Attention projections | Q/K/V linear maps and head layout |
| LLM model | Transformer block | Attention operator | Exact softmax or RACE bucket estimator |
| LLM model | Transformer block | Position and visibility | RoPE, causal rule, masks, optional window |
| LLM model | Transformer block | Residual and MLP | Norm, output projection, activation, residual |
| LLM model | Output | Vocabulary head | Final norm, logits, optional logit transforms |
| Training | Objective | Next-token loss | Shifted cross-entropy and ignored padding |
| Training | Differentiation | Backward | Q/K/V and bucket-scan gradients |
| Training | Optimization | Update | AdamW or other optimizer and schedule |
| Training | State | Checkpointing | Weights, optimizer, scheduler, sketch planes |
| Inference | Prompt processing | Prefill | Full prompt attention and final per-layer state |
| Inference | Token loop | Incremental decode | Update RACE bucket summaries and read new query |
| Inference | Token choice | Sampling | Argmax, temperature, top-k/top-p, stopping |
| Runtime | Backend | Tensor operations | Burn dispatch, autodiff, fusion, device route |
| Runtime | Kernel | Attention implementation | Flex CPU or CubeCL CPU/GPU custom kernels |
| Runtime | Validation | Quality and performance | Exact baseline, approximation error, end-to-end LLM metrics |

---

## 13. How to build RACE in Burn

### Stage 0 — freeze the semantic contract

Before writing an optimized kernel, define:

- **PaperRatio**: paper's numerator divided by denominator, averaged over tables.
- **RepoBucketMean**: current code's per-bucket prefix mean and query-weighted sum over table-bucket slots.
- Whether \(M\) is supported and whether ensembles really use independent planes.
- Assignment scale: trainable paper \(\beta\), a fixed paper-style \(\beta\), or the repository's fixed post-tanh \(1/\sqrt{d_h}\) logit scaling.
- Random-plane seed and checkpoint behavior.
- Supported masks, GQA mapping, and whether dropout follows the RACE paper or the host model.

The reference implementation should make these choices visible in configuration and serialized module state.

### Stage 1 — tensor reference

Create a small Burn reference implementation using ordinary tensor operations:

1. Reshape Q/K into head layout.
2. Apply deterministic Gaussian planes.
3. Compute tanh projections and corner logits.
4. Softmax over each table's \(R\) corners.
5. Form key mass/value summaries.
6. For causal mode, compute prefix A/B.
7. Apply the selected output equation.
8. Return per-head context.

Burn already has cumulative sums on its backend routes. That makes it possible to build a readable reference, but intermediate causal value prefixes are \(O(MBHLNRd_h)\); the repository CPU wrapper additionally holds a bucket-expanded value tensor and prefix means. Use short sequences for this version. Compare both the forward output and autodiff gradients to a matching Python reference. Include finite-difference checks on tiny shapes.

### Stage 2 — dedicated high-level module

Add an opt-in module such as **RaceAttentionConfig** and **RaceAttention** alongside existing MHA. It should accept already projected Q/K/V or own projections through a separate wrapper. Keep the exact MHA and low-level exact attention APIs unchanged.

The module should state its limits explicitly: supported causal mode, table/hash dimensions, dtype, masks, dropout behavior, MHA/GQA support, and whether it returns dense weights. Dense \(N\times N\) weights should not be constructed.

### Stage 3 — CPU streaming kernel and backward

For CPU training, flatten independent batch/head/table/bucket streams and process each stream with running \(A\) and \(B\). Fuse prefix update and query readout where the chosen equation permits. Avoid storing every \(E_{t,s,:}\).

Backward has a useful scan structure. For the repository bucket-mean equation, let \(g_t=\partial \mathcal{L}/\partial \widetilde{o}_t\), and \(E_{t,s}=B_{t,s}/(A_{t,s}+\epsilon)\). The local derivatives are:

$$
\frac{\partial\mathcal{L}}{\partial p^Q_{t,s}}
=
\langle g_t,E_{t,s}\rangle,
\qquad
\frac{\partial\mathcal{L}}{\partial A_{t,s}}
=
-\frac{p^Q_{t,s}\langle g_t,B_{t,s}\rangle}
       {(A_{t,s}+\epsilon)^2},
\qquad
\frac{\partial\mathcal{L}}{\partial B_{t,s}}
=
\frac{p^Q_{t,s}g_t}{A_{t,s}+\epsilon}.
$$

Because A/B are prefix sums, gradients to a key at position \(u\) accumulate contributions from all later \(t\ge u\); this is a reverse/suffix scan. The current CUDA backward follows this broad pattern. The paper-ratio variant has a different local derivative and needs its own matching reference. For **PaperRatio**, define for each token \(t\):

$$
n_t=\sum_s p^Q_{t,s}B_{t,s},\qquad
d_t=\sum_s p^Q_{t,s}A_{t,s},\qquad
o_t=n_t/d_t,
$$

where \(s\) flattens table and bucket and \(g_t=\partial\mathcal{L}/\partial o_t\). Without an epsilon stabilizer, the local derivatives are

$$
\frac{\partial\mathcal{L}}{\partial p^Q_{t,s}}
=\frac{\langle g_t,B_{t,s}\rangle d_t-\langle g_t,n_t\rangle A_{t,s}}{d_t^2},\qquad
\frac{\partial\mathcal{L}}{\partial A_{t,s}}
=-\frac{p^Q_{t,s}\langle g_t,n_t\rangle}{d_t^2},\qquad
\frac{\partial\mathcal{L}}{\partial B_{t,s}}
=\frac{p^Q_{t,s}g_t}{d_t}.
$$

If the implementation stabilizes \(d_t\), its derivative must be updated consistently with that exact denominator.

Use parallelism over batch/head/table/bucket streams, SIMD across \(d_h\), and chunked scans when sequence length makes a single-thread scan slow. Accumulate in f32 or f64 as the accuracy study requires.

### Stage 4 — Burn backend extension or core operation

Keep the prototype compositional until the semantic and gradient contracts are stable. Then implement
the optimized operator through a Burn backend extension or, if a public core primitive is justified,
the full operation workflow: API and validation, bridge/dispatch, backend contract, Flex and CubeCL
implementations, autodiff behavior, fusion IR/output metadata, router/remote/capture support where
applicable, and shared tests. The extension macro routes a declared backend implementation; it does
not create the implementation or fallback behavior. Write down unsupported backend behavior rather
than assuming that an unimplemented extension silently falls back.

Use `Device::flex()` and `Device::cpu()` as separate CPU baselines and report them separately. Exact
attention operation support and RACE kernel support must be measured on the same backend route.

### Stage 5 — CubeCL device kernel

Once the CPU reference and semantic tests are stable, implement a custom CubeCL operation:

- Soft-hash projections for Q/K.
- Per-chunk partial key mass and value sums.
- A scan over chunk totals.
- Per-token prefix readout using query assignments.
- A backward path that rebuilds prefix states and performs suffix scans.
- Autotuned chunk size and layouts for CPU/GPU runtimes.

The current RACE CUDA implementation is a useful schedule: forward partial reductions, chunk-offset scan, token readout; backward prefix reconstruction plus reverse scans. Burn's exact-attention kernel cannot be reused for RACE math, but its dispatch, autotune, and tensor-layout patterns are relevant.

### Stage 6 — incremental RACE inference cache

The paper's running state suggests an inference cache per layer and KV head:

$$
A^{(\ell)}_{r}\in\mathbb{R}^{R},
\qquad
B^{(\ell)}_{r,:}\in\mathbb{R}^{R\times d_h}.
$$

For a new token, compute \(q_t,k_t,v_t\) and assignments. Then update:

$$
A^{(\ell)} \leftarrow A^{(\ell)}+\phi^{(\ell)}(k_t),
\qquad
B^{(\ell)} \leftarrow B^{(\ell)}+\phi^{(\ell)}(k_t)^\top v_t,
$$

and read the new query using the selected paper or repository formula. Per-step state is fixed in context length, \(O(BH_{kv}LRd_h)\) per layer (times \(M\) for independent ensembles).

Use a distinct Burn **RaceCache** rather than the raw token K/V cache. It needs reset, append, batch-slot reuse, clone/beam branching, serialization, and consistent absolute position tracking. Prompt prefill should return both outputs and the final summaries. This path is new work; current RACE chat explicitly rejects a K/V cache.

### Stage 7 — full LLM integration

Keep model components after attention unchanged for the first experiment:

1. Tokenizer and data batcher produce shifted input/target sequences.
2. Embedding and positional logic create hidden states.
3. Each block applies its existing norm and Q/K/V projections.
4. RACE returns context; existing output projection and residual path continue.
5. Existing MLP, activation, norm, and residual continue.
6. Final norm and vocabulary head produce logits.
7. Shifted cross-entropy trains the model; inference applies the model's sampling policy.

Only after a small model is stable should RACE be evaluated in longer-context pretraining. Include an exact-attention baseline with the same model width/depth, data, tokenizer, optimizer, token budget, sequence length, and seeds.

### Stage 8 — expand supported LLM features

Add features in a controlled order: GQA/MQA; padding and packed-sequence boundaries; cross-attention; sliding windows; additive biases; low-precision storage/accumulation; batching and cache pooling. Each changes either head sharing, visible-key sets, the approximation, or runtime state.

---

## 14. Validation and benchmark plan

| Gate | Comparison | Measure |
|---|---|---|
| Equation | Burn reference vs independent Python reference for each declared semantics mode | Forward max/RMS error and exact equation agreement |
| Gradient | Burn autodiff vs Python autodiff and finite differences on tiny shapes | Q/K/V and temperature gradients |
| Sketch quality | RACE vs exact powered-angular attention | Approximation error as \(P,L,\beta\) vary |
| Softmax gap | Powered-angular target vs exact softmax | Attention-output error and downstream loss/perplexity |
| Kernel parity | CPU/CubeCL kernel vs Burn reference | Forward and backward tolerance over lengths, head widths, dtypes |
| Causal correctness | Token-by-token prefix result vs full causal reference | No future-token influence; reset and packed-sequence checks |
| Decode | RACE summary-cache decode vs prefill/full causal calculation | Logit parity for each generated token; state size and latency |
| CPU performance | Burn RACE vs Burn Flex exact attention and a documented PyTorch SDPA baseline | Full model step time, peak memory, threads, sequence length |
| GPU performance | Burn CubeCL RACE vs Burn exact attention and PyTorch FlashAttention | Prefill, training forward/backward, peak memory, dtype, device |
| LLM quality | Matched RACE and exact models | Validation loss/perplexity, long-context retrieval, needle/fact recall, task metrics |

Report the attention-only kernel and the complete model separately. Include short contexts where exact attention is expected to win, long contexts where RACE may cross over, and a range of \(P,L\) rather than a single setting.

---

## 15. Risks and decisions to resolve

| Priority | Decision or risk | Why it matters |
|---|---|---|
| 1 | Paper ratio or repository bucket-mean equation? | They are not generally equivalent, and the paper's theorem is for its own equation. |
| 2 | Temperature and \(P\)/\(\gamma\) mapping | Paper experiments and repository code do not use one identical temperature path. |
| 3 | Quality relative to exact softmax | RACE approximates powered-angular attention; approximation error to that target is not the same as error to softmax. |
| 4 | Causal guarantee | The paper's theorem is non-causal; causal quality is empirical. |
| 5 | CPU memory behavior | Current CPU wrapper stores all per-bucket prefix means; a streaming implementation is needed for extreme sequence lengths. |
| 6 | Full-model quality | The repository's nanochat README reports lower CORE than its softmax baseline, despite the operator-level scaling results. |
| 7 | Decode integration | Current RACE model path has no incremental cache and recomputes full prefixes for generation. |
| 8 | Feature compatibility | GQA, windows, arbitrary masks, additive biases, and attention dropout require explicit design. |
| 9 | Backend/API cost | A high-level tensor reference is easy to audit but inefficient; a first-class backend op touches Burn dispatch/autodiff/fusion paths. |
| 10 | Performance crossover | Linear asymptotics do not guarantee wins at ordinary contexts; the current historical CPU sweep remains slower through 8192 tokens. |

---

## 16. Conclusions for analysis

- **Burn and RACE are different kinds of things.** Burn is the Rust framework/backend stack; RACE is an alternative attention algorithm. The decision is exact softmax attention versus an approximate angular-kernel attention implemented within Burn.
- **RACE's strongest case is long-context attention work.** It replaces \(N^2\) pairwise interactions with work proportional to \(NLR\), for fixed sketch settings.
- **The full LLM still has substantial linear-in-sequence work.** QKV/output projections, MLP, vocabulary logits, and training state remain. RACE only changes the attention operator.
- **A paper-faithful Burn port first needs an equation choice.** The current repository's causal and non-causal readouts differ from the paper equations; its kernels are validated against the repository reference, not against Algorithm 2.
- **CPU-first work is sensible for this Burn branch if long-context CPU training is the target, but benchmark against Burn's exact CPU path.** The current repo's full-model CPU data shows RACE slower at the trained 2048 context and still slower at 8192.
- **A working attention kernel is not yet a generation engine.** Incremental RACE summary caching, batching, and model-level quality evaluation are separate milestones.

---

## Sources and code map

### Research and RACE implementation

- [RACE Attention paper, arXiv v5](https://arxiv.org/html/2510.04008v5)
- [ICLR 2026 paper page](https://proceedings.iclr.cc/paper_files/paper/2026/hash/25c33e5a972c885a50d777df18a7cdfc-Abstract-Conference.html)
- [RACE Attention repository](https://github.com/sahiljoshi515/RACE_Attention)
- [Current RACE soft-hash and causal reference](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_common.py)
- [Current RACE CPU causal wrapper](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cpu.py)
- [Current RACE CPU prefix kernels](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3/kernels/cpu)
- [Current RACE causal CUDA wrapper](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/scaling/race_causal_cuda.py)
- [Current RACE causal CUDA forward kernel](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/kernels/gpu/forward_kernel.cu)
- [Current RACE causal CUDA backward kernel](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/kernels/gpu/backward_kernels.cu)
- [RACE nanochat integration notes](https://github.com/sahiljoshi515/RACE_Attention/blob/87219986b515ad77a865709186c8888f9a7a17b3/chat/README.md)
- [RACE paper review discussion](https://openreview.net/forum?id=RR8Lh8RHgA)
- [RACE repository agent-context crosswalk](https://github.com/sahiljoshi515/RACE_Attention/tree/87219986b515ad77a865709186c8888f9a7a17b3/docs/agent-context) (some pages refer to an older code snapshot; see Section 8.4)
- [Historical CPU benchmark notes at commit 407abb8](https://github.com/sahiljoshi515/RACE_Attention/blob/407abb8/kernels/cpu/RESULTS.md) (this file was later removed from main)

### Burn source

- [Burn v0.23.0-pre.2 source tag](https://github.com/tracel-ai/burn/tree/v0.23.0-pre.2)
- [Burn analysis branch dev/01_race](https://github.com/Sujit81/burn/tree/dev/01_race)
- High-level context document: **burn_high_level_architecture.md**
- Main code touchpoints: **crates/burn-nn/src/modules/attention/mha.rs**, **crates/burn-tensor/src/tensor/module.rs**, **crates/burn-backend/src/backend/ops/modules/attention.rs**, **crates/burn-cubecl/src/kernel/attention/**, **crates/burn-flex/src/ops/attention.rs**, **crates/burn-autodiff/**, **crates/burn-dispatch/**, **crates/burn-fusion/**, **crates/burn-backend-tests/**, and **examples/text-generation/**.

**Diagram validation:** all Mermaid blocks in this document are parsed with the Python **mermaid-parser-py** library. This source study does not claim a Rust build or model benchmark was run.

