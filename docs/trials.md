# Fixed development trials on NVIDIA RTX PRO 6000 Blackwell Server Edition

FP16 full cached step, microseconds. Median of the two debug clip medians, five paired passes per clip per round. p=32 synthetic on the short clip; p=128 and 447 synthetic on both. Capacity is occupancy API active CTAs/SM, not the requested grid. All builds use one requested CTA per detected SM.

| Build | Round | Threads | V columns | Load bits | Regs/thread | Capacity | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 1 | 256 | 32 | 32 | 72 | 3 | 6162.1 | 6181.2 | 6305.8 | 6822.3 |
| base | 2 | 256 | 32 | 32 | 72 | 3 | 6156.2 | 6185.4 | 6301.8 | 6823.9 |
| tile16 | 1 | 256 | 16 | 32 | 67 | 3 | 7178.8 | 7188.0 | 7294.0 | 7724.1 |
| tile16 | 2 | 256 | 16 | 32 | 67 | 3 | 7176.2 | 7187.9 | 7291.0 | 7724.9 |
| block128 | 1 | 128 | 32 | 32 | 64 | 8 | 11787.1 | 11833.2 | 12178.1 | 13181.9 |
| block128 | 2 | 128 | 32 | 32 | 64 | 8 | 11784.0 | 11831.9 | 12176.8 | 13174.6 |
| w128 | 1 | 256 | 32 | 128 | 64 | 4 | 5090.2 | 5113.4 | 5205.4 | 5604.2 |
| w128 | 2 | 256 | 32 | 128 | 64 | 4 | 5088.3 | 5112.3 | 5205.3 | 5602.6 |
| w256 | 1 | 256 | 32 | 256 | 64 | 4 | 5098.8 | 5130.8 | 5217.2 | 5611.5 |
| w256 | 2 | 256 | 32 | 256 | 64 | 4 | 5100.4 | 5127.6 | 5214.2 | 5612.2 |
