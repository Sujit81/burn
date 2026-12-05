# Trained PaperRatio parity at 8,096 positions

**RACEI36 · RACEW072.** This diagnostic tests whether the experimental,
supplied native and composed PaperRatio paths agree on the same trained
weights and real packed input. The previous perplexity audit established
agreement after matched per-story training. It left full-width numerical
parity open. [Investigation](race_experimental_perplexity_investigation.md)

## Frozen input

| Artifact | Identity |
| --- | --- |
| Source checkout | `5514a7b5d625b030ad062eca8d376497970d0a0a` |
| I31 AdamW step-410 model manifest | `50e443457951a13c3742a84ecad76dd53a07d3d5cee875106da92b803ea6563b` |
| I31 packed data manifest | `37e4cdc45192995f42570fc919ed72469996fd5a2ef57d8050efa4fa6b63cf77` |
| Committed trace through step 410 | 379,932 bytes, SHA-256 `3365511d2f1b3152511a67d976017880ea25092d60f124b8cd43bfcf661c65e9` |
| First window in step 410 | `0-train-packed8096-00007626`, start 0, 8,097 token IDs |
| Full window SHA-256 | `039483be181fc4b676fedd97e96c0733651b0325f6958b58d970a8f629eda866` over 8,097 little-endian unsigned 32-bit token IDs |
| Short prefix SHA-256 | `bac131573ab07ddd2dd7b8d78c7a55666c3b972420e3239af0acf2878c918028` over the first 1,119 IDs in the same encoding |
| 4,096-position prefix SHA-256 | `c1305dad6bb56888a09b17b1cbd20a5c887248f5056682db3a85964fb344501c` over the first 4,097 IDs in the same encoding |

The last committed trace entry names eight real packed windows with 64,768
supervised positions in total. The first window supplies 8,096 next-token
targets. Prefix cases use the first 1,118 and 4,096 input positions and their
true next tokens. All use positions starting at zero and the model's saved
tokenizer. These inputs test operator agreement; they are from the original
training split. [I31 evidence](evidence/RACEI31/RUN_RESULTS.yaml)

## Diagnostic stages

| Check | Status |
| --- | --- |
| Artifact and input preflight | The checkpoint and dataset manifests, checkpoint-bound trace, and packed window were located and hashed. |
| CPU release parity implementation | The author and recorded release runs passed at all three widths with one batch lane. [Diagnostic receipt](evidence/RACEI36/RACEI36-I1-8c8b529f6f5f.yaml) |
| First diagnostic run | The draft experimental suffix check stopped at strict admission because it disabled gradient tracking. The repaired probe keeps the strict call tracked and reads its output without backward or an update. [RACEDEF108](DEFECTS.yaml) |
| Prefix causality | All three routes gave identical 1,118-position prefix values in the short and full runs. The suffix mutation changed output at the first changed input and preserved every prefix logit. |
| Independent review | The reviewer inspected the exact candidate, including the literal 4,096-position addition. |

The diagnostic uses the production trial entry points for experimental and
supplied native attention, and the ordinary decoder entry point for composed
attention. It compares logits and NLL over the same targets, and collects
named model gradients including the two learned temperature parameters. A
test-only probe will compare projected Q/K/V adjoints from each route's
captured tensors with a common upstream gradient. Planned bounds are
`6e-5 × (1 + |reference|)` for forward values and NLL, and
`2e-6 + 2e-3 × |reference|` elementwise plus relative L2 at most `2e-3`
for gradients above the near-zero norm threshold. Prefix checks compare the original short run
with the full original and suffix-perturbed runs.

The Cloud host has four effective vCPUs and a 32 GiB memory limit. CPU
diagnostics use three Rayon workers and sequential route graphs. The B1
composed route fits the saved 1 GiB logical attention budget. The B8
composed route exceeds it. [Acceptance plan](performance_analysis_plan.md#full-width-trained-paperratio-parity)

The recorded run took 8.42 seconds within the Rust test harness. The Cargo
command's child peak RSS was 816,312 KiB. These measurements describe the
diagnostic process and include shared overhead. The mixed release suite
passed 184 other tests. [Diagnostic log](evidence/RACEI36/RACEI36-I1-8c8b529f6f5f.log) · [Release suite](evidence/RACEI36/RACEI36-U1-598c3583f242.yaml)

## Numerical results

Maximum absolute differences compare each strict path with composed
PaperRatio and take the larger of the two differences. All values met the
declared bounds. At 4,096 positions, mean NLL was **3.587591887** in all three
paths. This is a true 4,096-position input from the I31 pack and the same I31
checkpoint. I30's configured 4,096 limit reached only 1,365 actual positions.

| Positions | Composed mean NLL | Context | Logits | Per-target NLL | Named model gradients | Learned theta gradients | Projected Q/K/V adjoints |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,118 | 3.530960798 | 4.768e-7 | 5.722e-6 | 2.861e-6 | 1.397e-8 | 9.313e-10 | 7.276e-12 |
| 4,096 | 3.587591887 | 4.768e-7 | 5.722e-6 | 2.861e-6 | 5.588e-9 | 1.863e-9 | 3.126e-12 |
| 8,096 | 3.594580173 | 4.768e-7 | 7.629e-6 | 3.576e-6 | 6.519e-9 | 5.821e-10 | 1.023e-12 |

The comparison covered 21 named trainable parameters, including two learned
thetas. Frozen plane tensors had no gradients. The route-local Q/K/V probes
use a common signed upstream objective on each route's own propagated
post-RoPE tensors. The mask-aware diagnostic loss receives all-valid inputs
and targets and uses the same dense vocabulary objective for all arms.
Coverage is one archived checkpoint and one packed training window, with
three true widths. An eight-lane training batch, chunked vocabulary loss,
optimizer updates and held-out quality remain outside this check.

The results weaken the hypothesis of a numerical discrepancy specific to the
experimental path at these widths. They support pursuing the shared attention
design and training recipe as explanations for the gap with Exact. [Prior perplexity investigation](race_experimental_perplexity_investigation.md)
