# debug: batch-one resident large-v3, FP16, NVIDIA RTX PRO 6000 Blackwell Server Edition

| Boundary | A | B | A ms | B ms | Reduction [95% CI] | Speedup | A edits/words | B edits/words | Conditions matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pcm | wmk-openai | faster-whisper | 124.65 | 143.57 | +13.18% | 1.152× | 2/59 | 2/59 | yes |
| file | wmk-openai | faster-whisper | 125.95 | 155.36 | +18.93% | 1.233× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | direct-ct2 | 137.32 | 142.59 | +3.70% | 1.038× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | direct-ct2 | 138.96 | 144.60 | +3.90% | 1.041× | 2/59 | 2/59 | yes |
| pcm | wmk-openai | direct-ct2 | 124.03 | 148.97 | +16.74% | 1.201× | 2/59 | 2/59 | yes |
| file | wmk-openai | direct-ct2 | 125.88 | 144.30 | +12.76% | 1.146× | 2/59 | 2/59 | yes |
| endpoint | wmk-openai | wmk-ct2 | 124.85 | 137.55 | +9.23% | 1.102× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | faster-whisper | 134.85 | 146.50 | +7.95% | 1.086× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | faster-whisper | 137.41 | 155.34 | +11.54% | 1.130× | 2/59 | 2/59 | yes |
