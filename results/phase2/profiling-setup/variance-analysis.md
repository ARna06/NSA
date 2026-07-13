# Variance Analysis

## Summary

- Total-backward CV: 2.84% (8K), 2.58% (16K), 2.04% (32K), 0.22% (64K).
- Maximum CV across all stages: 4.50%, in 8K dK/dV.
- Forward, preprocessing, and dQ are low-variance; their worst CV is below 0.64%.
- 8K and 16K dK/dV show the largest dispersion and drive total-backward variance.
- 64K is highly stable despite being longest: total-backward CV is 0.22% and
  dK/dV CV is 0.33%.

## Interpretation

The reproduction agrees with Phase 1, but the host did not lock clocks and later
cases began with elevated graphics clocks retained from preceding work. This state
was measured rather than changed. The 10-sample contract is adequate for baseline
agreement; profiler comparisons in Phase 2B should continue to use isolated
processes, idle gates, warm-up, state capture, and matched selection matrices.

No result was discarded as an outlier. Min/max and every raw sample are preserved.
