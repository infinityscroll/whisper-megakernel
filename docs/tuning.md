# Gated Blackwell trials

**Scope.** Development on one RTX PRO 6000 Blackwell Server Edition, not a 5090 result. No parameters selected on test-clean. The first measured implementation and its full-vs-layerwise result are retained as a separate experiment. The release target must be rerun independently.

## Decision protocol

After the first verified crossover, screen only four fixed alternatives: 16 instead of 32 V columns per CTA (more independent position groups); 128 instead of 256 threads per CTA; and matched 128- and 256-bit weight reads. A wide chunk owns 16 halves per lane. The **128 vs 256** pair uses the same fold order and tiling. Comparing either to the original half2 mapping changes assignment and reduction order too; do not attribute that difference to load width alone. Shapes below 512 columns or unaligned row pointers use half2. A 1280-wide row uses 512 + 512 + 256 elements; only 16 lanes load the last chunk. The integer CPU tail test checks the design, not generated machine code.

Use the same two debug inputs and four positions. Check each trial against the frozen singleton gates and the other partition before timing. Perform two rounds of five paired unprofiled events, rotating builds inside each fixture. Carry forward at most one change: it must improve the median at every position in both rounds, improve the across-fixture median by at least 2% in each round, then pass the entire oracle, trace and repeat crossover. No combination search. Trials are distinct builds of the same range function, not decoder families or a runtime selector. A result on this server does not authorize changing the 5090 configuration without rechecking it there.
