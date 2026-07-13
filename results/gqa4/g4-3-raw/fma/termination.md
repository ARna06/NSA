# FMA timing termination

The complete G4-1 correctness gate passed before timing. Timing then completed
three seeds each at 2K, 4K, and 8K plus seed 17 at 16K. The candidate was
24.6x slower in total backward at 2K and remained more than 20x slower at 8K.
The 16K seed preserved the same failure direction.

The remaining FMA-only 16K seeds and 32K/64K runs were intentionally stopped
with SIGINT after the pre-fixed rejection condition (no consistent useful
advantage) was conclusively met. Padded-control measurements remain complete
for all six lengths and three seeds. No FMA timing is imputed for unrun cases.
