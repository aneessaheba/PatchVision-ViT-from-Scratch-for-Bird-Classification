| Run | Mixup/CutMix | Drop-path | Label smoothing | Weight decay | Best epoch | Val top-1 | Gap (pts) | **Test top-1** | Test top-5 | Test macro-F1 | Test ECE | Attention in box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Round 01 `full` | on | 0.1 | 0.1 | 0.05 | 153 | 48.50 % | 49.8 | 47.39 % | 73.59 % | 47.05 % | 5.95 % | 0.66 |
| Round 01 E4 | on | 0.3 | 0.1 | 0.05 | 252 | 53.33 % | 46.8 | 53.00 % | 78.10 % | 52.74 % | 10.45 % | 0.66 |
| Round 02 r8 | off | 0.4 | 0.2 | 0.2 | 231 | 51.67 % | 48.8 | 50.05 % | 74.46 % | 49.50 % | 8.35 % | 0.68 |
| **Round 03 r8 + Mixup/CutMix** | on | 0.4 | 0.2 | 0.2 | 295 | 54.00 % | 45.3 | **54.82 %** | 79.24 % | 54.56 % | 18.33 % | 0.72 |
