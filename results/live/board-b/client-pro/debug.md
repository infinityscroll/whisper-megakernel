# debug: batch-one resident large-v3, FP16, NVIDIA RTX PRO 6000 Blackwell Server Edition

| Boundary | A | B | A ms | B ms | Reduction [95% CI] | Speedup | A edits/words | B edits/words | Conditions matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pcm | wmk-openai | faster-whisper | 127.66 | 146.61 | +12.92% | 1.148× | 2/59 | 2/59 | yes |
| file | wmk-openai | faster-whisper | 125.32 | 157.05 | +20.20% | 1.253× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | direct-ct2 | 140.40 | 147.20 | +4.62% | 1.048× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | direct-ct2 | 137.30 | 145.61 | +5.71% | 1.061× | 2/59 | 2/59 | yes |
| pcm | wmk-openai | direct-ct2 | 124.39 | 149.28 | +16.68% | 1.200× | 2/59 | 2/59 | yes |
| file | wmk-openai | direct-ct2 | 125.36 | 153.00 | +18.06% | 1.220× | 2/59 | 2/59 | yes |
| endpoint | wmk-openai | wmk-ct2 | 123.87 | 135.85 | +8.82% | 1.097× | 2/59 | 2/59 | yes |
| pcm | wmk-ct2 | faster-whisper | 136.20 | 141.33 | +3.63% | 1.038× | 2/59 | 2/59 | yes |
| file | wmk-ct2 | faster-whisper | 138.17 | 152.52 | +9.41% | 1.104× | 2/59 | 2/59 | yes |
