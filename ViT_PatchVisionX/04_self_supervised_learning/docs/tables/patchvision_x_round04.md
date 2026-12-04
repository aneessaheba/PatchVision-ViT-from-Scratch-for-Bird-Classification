| Run | Starting weights | Best epoch | Val top-1 | Gap (pts) | **Test top-1** | Test top-5 | Test macro-F1 | Test ECE | Attention in box |
|---|---|---|---|---|---|---|---|---|---|
| Round 01 `full` | random | 153 | 48.50 % | 49.8 | 47.39 % | 73.59 % | 47.05 % | 5.95 % | 0.66 |
| Round 01 E4 | random | 252 | 53.33 % | 46.8 | 53.00 % | 78.10 % | 52.74 % | 10.45 % | 0.66 |
| Round 03 (random start) | random | 295 | 54.00 % | 45.3 | 54.82 % | 79.24 % | 54.56 % | 18.33 % | 0.72 |
| **Round 04 (DINO start)** | DINO teacher (step 1) | 262 | 47.83 % | 45.5 | **45.84 %** | 72.42 % | 45.60 % | 14.77 % | 0.76 |
