| component | per step | forward ms | backward ms | ms per step |
|---|---|---|---|---|
| embedding token + position | 1 | 0.38 | 0.68 | 1.1 |
| layer norm [B,T,D] | 9 | 1.35 | 3.93 | 47.5 |
| multi-head attention (whole) | 4 | 110.93 | 60.46 | 685.5 |
|   q k^T matmul [B*H,T,dh] | 4 | 3.04 | 7.00 | 40.1 |
|   softmax [B,H,T,T] | 4 | 13.19 | 22.41 | 142.4 |
|   dropout [B,H,T,T] | 4 | 63.94 | 4.69 | 274.5 |
| feed-forward (whole) | 4 | 52.67 | 40.78 | 373.8 |
|   gelu [B,T,D_ff] | 4 | 5.98 | 8.01 | 56.0 |
| residual dropout [B,T,D] | 8 | 10.13 | 0.59 | 85.8 |
| residual add [B,T,D] | 8 | 0.31 | 0.45 | 6.1 |
| output head + cross entropy | 1 | 40.26 | 86.07 | 126.3 |

