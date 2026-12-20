"""W4A8 V3: reuse packed weight fragments across both M tiles."""
from functools import partial
from benchmarks.run_real_w4a8 import main
from benchmarks.run_real_w4a8_native import benchmark_case

if __name__ == "__main__":
    main(benchmark=partial(benchmark_case,reuse=True),
         default_cases=("head:32","gate_up:32"),
         scope="Native INT4 MMA W4A8 dual-row-tile reuse; isolated decode GEMMs")
