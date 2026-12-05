# Paired Head-to-Head Benchmark Comparison

- **Compact / Model A**: `ergo` (`/tmp/ergo-compact-lab/qa/std364_compact_h_v2.json`)
- **BF16 / Model B**: `amazon/ergo-1.0` (`/tmp/ergo-compact-lab/qa/std364_bf16_openrouter.json`)
- **Total Paired Tasks**: 364

| Suite | N | Compact | Compact 95% CI | BF16 | BF16 95% CI | Delta (pp) | Agreement | Wins (C+/B-) | Losses (C-/B+) | Both Pass | Both Fail | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| humaneval | 164 | 86.6% (142/164) | [80.5%, 91.0%] | 95.7% (157/164) | [91.5%, 97.9%] | -9.1 | 88.4% | 2 | 17 | 140 | 5 | 0.0007286 |
| gsm8k | 100 | 87.0% (87/100) | [79.0%, 92.2%] | 95.0% (95/100) | [88.8%, 97.8%] | -8.0 | 88.0% | 2 | 10 | 85 | 3 | 0.03857 |
| mmlu_pro | 100 | 67.0% (67/100) | [57.3%, 75.4%] | 76.0% (76/100) | [66.8%, 83.3%] | -9.0 | 85.0% | 3 | 12 | 64 | 21 | 0.03516 |
| overall | 364 | 81.3% (296/364) | [77.0%, 85.0%] | 90.1% (328/364) | [86.6%, 92.8%] | -8.8 | 87.4% | 7 | 39 | 289 | 29 | 1.832e-06 |
