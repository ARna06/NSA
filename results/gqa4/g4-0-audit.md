# Phase G4-0 Frozen-Baseline Audit

## Classification

**READY_FOR_G4_IMPLEMENTATION**

The GQA4 baseline failure was reproduced, its scope is limited to two known
dK/dV dot reductions, and masked zero padding to 16 lanes is algebraically
valid. No kernel was implemented or modified in this phase.

## Isolation and integrity

- Portable starting commit: `6bf967542a5228e40611f73e3e65ba063fdd8083`.
- Audit branch: `gqa4/g4-0-audit`.
- Audit worktree: `/tmp/nsa-gqa4-g4-0`.
- Reconstructed nested commits: NSA
  `135cf9ab3aaa61e0b047679d51a79ecf714e8293`; FLA helper
  `1db7dea53b612c70f9389a5e0d1833e76fda1f2b`.
- A dedicated audit virtual environment was used. Physical GPU 1 was used
  because physical GPU 0 had an unrelated active process; no result uses
  protected performance counters.
- Existing user changes in the primary worktree were preserved. The audit
  worktree contains only reconstructed untracked nested source and generated
  Python caches. No implementation, oracle, dispatcher, or test file changed.
- Frozen implementation and test hashes are recorded in
  `g4-0-frozen-hashes.json`.

## Shape and index trace

Let `G=Hq/Hkv`, `M=ceil(T/BS)`, `BK=next_power_of_2(Dqk)`,
`BV=min(128,next_power_of_2(Dv))`, and `NV=ceil(Dv/BV)`. For the reproducer:
`B=1`, `T=193`, `Hq=16`, `Hkv=4`, `G=4`, `Dqk=192`, `Dv=128`,
`BS=64`, `topk=16`, `M=4`, `BK=256`, `BV=128`, and `NV=1`.

### Forward

The forward grid is `[T,NV,B*Hkv]=[193,1,4]`. A program owns one query
position, one value tile, and one KV head, and maps that KV head to query
heads `[h*G,(h+1)*G)`. Its principal products are
`Q[G,BK] @ K^T[BK,BS]` and `P[G,BS] @ V[BS,BV]`. Their reduction dimensions
are `BK=256` and `BS=64`; G is an output dimension. GQA4 compiled and ran.

### Delta preprocessing

The separate delta kernel computes
`delta[b,t,hq] = sum_v O[b,t,hq,v] * dO[b,t,hq,v]`. Its grid contains
`B*T*Hq=3,088` programs and its reduction is over `Dv=128`. It is independent
of G as a dot-reduction constraint and ran successfully.

The original baseline also creates a Boolean block mask `[B,T,Hkv,M]`, which
is `[1,193,4,4]` or 3,088 bytes for this case. It maps each KV block owner to
query positions that selected it.

The deterministic compact reverse map used by A1 is G-independent because it
maps query-position/KV-head edges to KV blocks. Direct construction for the
reproducer produced offsets `[1,4,5]`, 1,485 query IDs, and 6,020 persistent
bytes. Independent invariant checks found every valid edge exactly once.

### dQ

The dQ grid is `[T,NV,B*Hkv]=[193,1,4]` with the same query-head mapping as
forward. Its dot reductions are:

- score: `[G,BK] @ [BK,BS]`, reduction `BK=256`;
- dP: `[G,BV] @ [BV,BS]`, reduction `BV=128`;
- dQ: `[G,BS] @ [BS,BK]`, reduction `BS=64`.

G is never the reduction axis. The GQA4 dQ kernel compiled, ran, returned
`[1,193,16,192]`, and produced finite values.

### dK/dV

The baseline dK/dV grid is `[NV,M,B*Hkv]=[1,4,4]`; each program owns one KV
block and scans queries selected by the Boolean block mask. A1 changes that
scan to compact reverse-query IDs, but retains the same dot shapes:

- score: `K[BS,BK] @ Q^T[BK,G]`, reduction `BK=256`;
- dV: `P[BS,G] @ dO[G,BV]`, reduction `G=4`;
- dP: `V[BS,BV] @ dO^T[BV,G]`, reduction `BV=128`;
- dK: `dS[BS,G] @ Q[G,BK]`, reduction `G=4`.

Thus the dV and dK products both require `G>=16` under Triton 3.6's `tl.dot`
contract. The compiler reports dV first; dK would encounter the same error
after dV is made legal.

## Reproduced failure

The exact command, shapes, stages reached, source excerpt, complete traceback,
and exit status are preserved in `g4-0-failure.log`. The deterministic input
used BF16 tensors, causal sink-heavy selection, variable block counts, and
unsorted unique active block IDs.

Forward, LSE, delta preprocessing, and block-mask construction completed.
Compilation then failed in the dK/dV kernel at:

```python
b_dv += tl.dot(b_p.to(b_do.dtype), b_do)
```

The operand shapes are `[BS,G] @ [G,BV] = [64,4] @ [4,128]`. Triton reports:
`Input shapes should have M >= 1, N >= 1 and K >= 16`. The corresponding
upstream source is `native_sparse_attention/ops/parallel.py` in the nested NSA
checkout; the traceback identifies decorated-kernel line 70, and the checked
out file places the statement near line 793.

This is a compilation failure before the dK/dV launch, not a numerical
failure. It reproduces the documented baseline limitation.

## Complete GQA16 assumptions

1. **dV dot:** its compile-time reduction is `G`; Triton requires at least 16.
2. **dK dot:** its compile-time reduction is also `G` and has the same limit.
3. **A1 contract guard:** the frozen A1 implementation explicitly requires
   `Hq=64`, `Hkv=4`, and therefore GQA16. Its reverse map itself has no GQA16
   dependency.
4. **Dispatcher predicate:** the frozen automatic dispatcher explicitly
   admits only `Hq=64`, `Hkv=4`, GQA16 and its measured shape set.

Forward, delta preprocessing, dQ, index preprocessing, block-mask shape, and
reverse-map storage have no compile-time requirement that G equal 16. Their
G-dependent mappings remain semantically important, but their reductions are
over legal feature or token dimensions.

## Padding proof

For a KV-block token `r`, query-group lane `g`, value feature `v`, and key
feature `d`, the gradients accumulated across selecting queries are:

```text
dV[r,v] += sum(g=0..3) P[r,g] * dO[g,v]
dK[r,d] += sum(g=0..3) dS[r,g] * Q[g,d]
dS[r,g]  = P[r,g] * (dP[r,g] - delta[g])
```

Define padded tensors for `g=4..15` by `Q'=0`, `dO'=0`, `P'=0`, and
`dS'=0`. One safe construction masks Q and dO loads, uses `LSE'=+inf` and
`delta'=0`, and masks padded probability lanes. Then:

```text
sum(g=0..15) P'[r,g] * dO'[g,v]
  = sum(g=0..3) P[r,g] * dO[g,v]

sum(g=0..15) dS'[r,g] * Q'[g,d]
  = sum(g=0..3) dS[r,g] * Q[g,d]
```

All added terms are zero, so padding preserves both results in exact
arithmetic while making the `tl.dot` reduction dimension 16. Finite-precision
equivalence remains an empirical correctness gate; tolerances and the oracle
must remain unchanged.

## Bounded implementation plan

Phase G4-2A should implement exactly one isolated correctness-first path:
masked zero padding `G=4` to `GP=16` in the KV-owned reverse-map dK/dV kernel.
The initial contract is limited to `B=1`, `Hq=16`, `Hkv=4`, `Dqk=192`,
`Dv=128`, `BS=64`, `topk=16`, BF16, SM90, causal selection, and unique active
block IDs. Begin with tiny/partial-block cases and `T=193`; larger timing
shapes come only after correctness.

Keep unchanged and callable:

- upstream FLA and NSA selected-attention kernels;
- frozen GQA16 A1 and its selector;
- forward and dQ paths;
- Phase 1 oracle and thresholds;
- automatic dispatcher;
- frozen Track B negative result.

Use an explicit development flag, not automatic dispatch. Require seeds 17,
41, and 97; O, dQ, dK, and dV comparisons; fixed/variable counts;
sorted/unsorted unique indices; partial causal blocks; uniform/local/sink
patterns; and NaN/Inf checks. Duplicate active IDs stay outside the contract.
The detailed candidate costs, risks, and rollback are in
`g4-0-design-comparison.md`.

## Evidence labels and limitations

- **Directly measured:** forward, delta, and dQ execute for the GQA4
  reproducer; dK/dV compilation fails at the recorded dV dot; reverse-map
  edge count and storage for the reproducer.
- **Statically derived:** launch grids, tensor tiles, legal and illegal dot
  dimensions, padding operation/byte counts, and workspace formulas.
- **Supported inference:** dK will fail on its identical `G=4` reduction once
  dV is repaired; zero padding is the smallest safe mechanism.
- **Open until implementation:** padded-kernel resource use, latency, and
  finite-precision error on the exact target. No protected counter evidence
  was used, and no occupancy or tensor-core utilization is claimed.
