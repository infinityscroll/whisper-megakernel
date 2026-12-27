# debug: batch-one resident large-v3, FP16, NVIDIA RTX PRO 6000 Blackwell Server Edition

| Boundary | A | B | A ms | B ms | Reduction [95% CI] | Speedup | A edits/words | B edits/words | Conditions matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pcm | wmk-openai | faster-whisper | 118.30 | 143.28 | +17.43% | 1.211× | 2/59 | 2/59 | yes |
| file | wmk-openai | faster-whisper | 119.26 | 148.32 | +19.59% | 1.244× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | direct-ct2 | 140.34 | 142.51 | +1.52% | 1.015× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | direct-ct2 | 138.92 | 142.84 | +2.74% | 1.028× | 2/59 | 2/59 | yes |
| pcm | wmk-openai | direct-ct2 | 118.46 | 140.67 | +15.79% | 1.187× | 2/59 | 2/59 | yes |
| file | wmk-openai | direct-ct2 | 120.96 | 145.02 | +16.59% | 1.199× | 2/59 | 2/59 | yes |
| endpoint | wmk-openai | wmk-ct2 | 118.64 | 136.62 | +13.16% | 1.152× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | faster-whisper | 138.32 | 157.45 | +12.15% | 1.138× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | faster-whisper | 138.35 | 160.02 | +13.54% | 1.157× | 2/59 | 2/59 | yes |
