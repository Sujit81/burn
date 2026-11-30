| component | per step | forward ms | backward ms | ms per step |
|---|---|---|---|---|
| embedding token + position | 1 | 0.27 | 0.55 | 0.8 |
| layer norm [B,T,D] | 9 | 0.97 | 2.97 | 35.4 |
| multi-head attention (whole) | 4 | 116.11 | 82.91 | 796.1 |
|   q k^T matmul [B*H,T,dh] | 4 | 4.77 | 11.85 | 66.5 |
|   softmax [B,H,T,T] | 4 | 11.89 | 26.28 | 152.7 |
|   dropout [B,H,T,T] | 4 | 60.35 | 4.31 | 258.6 |
| feed-forward (whole) | 4 | 57.26 | 58.01 | 461.1 |
|   gelu [B,T,D_ff] | 4 | 5.06 | 6.72 | 47.1 |
| residual dropout [B,T,D] | 8 | 7.52 | 0.43 | 63.6 |
| residual add [B,T,D] | 8 | 0.25 | 0.34 | 4.7 |
| output head + cross entropy | 1 | 73.14 | 133.72 | 206.9 |

