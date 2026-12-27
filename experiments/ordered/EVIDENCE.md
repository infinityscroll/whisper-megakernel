# Ordered Whisper | Board B development, debug cached steps only

NVIDIA RTX PRO 6000 Blackwell Server Edition. Counter/probe revision e1b27e0e566a62b5f32f1faf27dff11b12d70ab7; separate clock study 5d1b2d1dfb9739f68f2426555fd68854237fc1ff.

NCU: one full-kernel capture per p, one debug clip. Job counts: source model, not measurements. N = natural, F = forced continuation.

|p|prefix|barrier stall / active warp %|DRAM % peak|self-score jobs|CTAs with self scores / grid|
|---:|:---:|---:|---:|---:|---:|
|4|N|59.79|38.57|100|13/564|
|32|N|59.69|38.66|660|83/564|
|128|F|59.57|38.73|2580|323/564|
|447|F|59.51|37.97|8960|564/564|

CTA0 thread 0 clock64: median kcycles per step per phase (layer phases summed over 32 layers first); 2 clips × 5 observations pooled. Independent medians do not sum. Not isolated wait durations.

|phase / position|4 (0/2 F)|32 (1/2 F)|128 (2/2 F)|447 (2/2 F)|
|---|---:|---:|---:|---:|
|embed|4.58|4.60|4.59|4.58|
|self_norm|137.61|136.34|142.38|140.44|
|self_qkv|613.21|614.66|613.74|610.87|
|self_score|252.44|267.84|286.23|436.17|
|self_softmax|0.74|0.75|0.73|0.75|
|self_values|280.18|296.07|363.41|620.20|
|self_out|528.62|540.62|543.98|545.11|
|cross_norm|180.88|180.77|181.29|181.19|
|cross_query|328.59|329.30|328.02|326.24|
|cross_score|844.07|844.85|844.41|845.89|
|cross_softmax|0.71|0.71|0.71|0.73|
|cross_values|1251.78|1256.98|1254.44|1247.07|
|cross_out|535.52|546.44|548.01|549.85|
|mlp_norm|205.27|208.03|210.96|206.36|
|mlp_up_gelu|885.21|886.14|887.51|885.60|
|mlp_down|1029.49|1124.05|1129.32|1017.97|
|last_norm|3.11|3.31|3.04|3.12|
|score_vocab|203.55|203.81|202.77|204.14|
|total|7278.16|7443.49|7544.88|7831.13|

Static assignments unchanged across positions (jobs per CTA : number of CTAs, per invocation):

- self_qkv_rows: 0:84, 8:480
- cross_score_tiles: 0:94, 8:470
- value_tiles: 0:524, 1:40
- mlp_up_rows: 8:488, 16:76
- mlp_down_rows: 0:244, 4:320
- vocabulary_rows: 88:284, 90:1, 96:279
- residual_or_cross_q: 0:404, 8:160
- embedding: 0:559, 256:5
