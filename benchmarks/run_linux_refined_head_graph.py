"""Tile-pruned FP16 correction of screened INT8 shortlist, direct graph.

Compare original FP16, previous dynamic full-vocabulary row fallback,
and tile-pruned refinement followed by the same dynamic fallback for
remaining uncertainty. All correction and mask transfer costs included.
No change to production dispatch; empirical screen, not formal proof.
"""
from benchmarks.run_linux_high_batch_w8a8 import main
from benchmarks.run_linux_shortlist_graph import prepare,case_runner,REFINED_PROFILES,TILES

if __name__=="__main__":
    main(scope=__doc__,profiles=REFINED_PROFILES,prepare=prepare,case_fn=case_runner,
         calibration_mode="smooth_head",allowed_rows=tuple(TILES),
         report_name="refined_head_graph.json")
