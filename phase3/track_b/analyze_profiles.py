"""Summarize warmed Track B Nsys launches."""

from __future__ import annotations

import json
import sqlite3
import statistics
from pathlib import Path


def main():
    root = Path("results/phase3/track-b/profiles"); output = []
    for path in sorted(root.glob("*.sqlite")):
        con = sqlite3.connect(path); con.row_factory = sqlite3.Row
        nvtx = con.execute("select start,end from NVTX_EVENTS where text='track_b_warmed'").fetchone()
        rows = con.execute("""
            select k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.registersPerThread,
                   k.dynamicSharedMemory,s.value name
            from CUPTI_ACTIVITY_KIND_RUNTIME r join CUPTI_ACTIVITY_KIND_KERNEL k using(correlationId)
            join StringIds s on s.id=k.shortName where r.start>=? and r.start<=? order by k.start
        """, (nvtx['start'],nvtx['end'])).fetchall()
        groups = {}
        for row in rows: groups.setdefault(row['name'],[]).append((row['end']-row['start'])/1e6)
        kernels = {name:{"instances":len(vals),"median_ms":statistics.median(vals)} for name,vals in groups.items()}
        padded = next(row for row in rows if row['name']=='parallel_nsa_bwd_kernel_dkv_padded_gqa')
        output.append({
            "file":path.name,"launch_count":len(rows),"launches_per_iteration":len(rows)//5,
            "gpu_span_ms_per_iteration":(rows[-1]['end']-rows[0]['start'])/5e6,
            "padded_kernel":{"median_ms":kernels[padded['name']]['median_ms'],"instances":kernels[padded['name']]['instances'],"grid":[padded['gridX'],padded['gridY'],padded['gridZ']],"block_x":padded['blockX'],"registers_per_thread":padded['registersPerThread'],"dynamic_shared_bytes":padded['dynamicSharedMemory']},
            "kernels":kernels,
        })
    (root/'launch-summary.json').write_text(json.dumps(output,indent=2,sort_keys=True)+'\n')
    print(json.dumps(output))


if __name__ == '__main__': main()
