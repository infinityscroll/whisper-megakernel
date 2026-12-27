# accented: batch-one resident large-v3, FP16, NVIDIA RTX PRO 6000 Blackwell Server Edition

| Boundary | A | B | A ms | B ms | Reduction [95% CI] | Speedup | A edits/words | B edits/words | Conditions matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pcm | wmk-openai | direct-ct2 | 139.01 | 162.46 | +14.44% [+13.33%, +17.10%] | 1.169× | 58/945 | 59/945 | yes |
| file | wmk-openai | direct-ct2 | 143.25 | 170.31 | +15.88% [+14.72%, +20.06%] | 1.189× | 58/945 | 59/945 | yes |
| pcm | wmk-openai | faster-whisper | 138.28 | 164.90 | +16.14% [+13.97%, +17.44%] | 1.193× | 58/945 | 59/945 | yes |
| file | wmk-openai | faster-whisper | 142.29 | 175.06 | +18.72% [+16.32%, +18.89%] | 1.230× | 58/945 | 59/945 | yes |
| pcm | wmk-ct2 | direct-ct2 | 154.42 | 161.53 | +4.40% [+1.77%, +6.78%] | 1.046× | 58/945 | 59/945 | yes |
| file | wmk-ct2 | direct-ct2 | 160.80 | 166.74 | +3.56% [+0.45%, +6.31%] | 1.037× | 58/945 | 59/945 | yes |
| endpoint | wmk-openai | wmk-ct2 | 140.10 | 158.52 | +11.62% [+9.58%, +13.91%] | 1.131× | 58/945 | 58/945 | yes |
| pcm | wmk-ct2 | faster-whisper | 159.25 | 167.05 | +4.67% [+1.63%, +7.11%] | 1.049× | 58/945 | 59/945 | yes |
| file | wmk-ct2 | faster-whisper | 159.11 | 172.81 | +7.93% [+5.72%, +10.83%] | 1.086× | 58/945 | 59/945 | yes |
