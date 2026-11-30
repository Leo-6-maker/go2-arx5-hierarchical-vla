#!/bin/bash
set -euo pipefail
w=/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01
source <(sed -n '/^base=/,/^export JAX_PLATFORMS=/p' "$w/v65-1k-handoff-site-01/CORE-HANDOFF-OFFLINE-R2.sh")
export PYTHONPATH="$w/v7-pair-eval-code.TasQny:$w/v7-core-endpoint-code.ODeeFU:$w/v7-core-provider-readback.kRGB4h:$w/v65-1k-handoff-site-01:$w/v65-3k-core-audit-code-01:$PYTHONPATH"
r=/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01
up=/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v9-base-multisource-20261129-01/P1_ASSETS/UPSTREAM/SLA
export PYTHONPATH="$r/V93/CODE_F7_B_EVAL_01:$r/F6/CODE_EVAL_01:$r/CODE_F5_EVAL_04:$r/CODE:$up/src:$up/packages/openpi-client/src:$PYTHONPATH"
export JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=.60
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 V92_SHARED_PROFILE=F5_60_CURRENT_MATCHED
exec >>"$r/V93/F7_B/END_TO_END_REPAIR_SERVICE.log" 2>&1
"$python" -Bu "$r/V93/CODE_F7_B_EVAL_02/f7_end_to_end.py" "$r" 1
"$python" -Bu "$r/V93/CODE_F7_B_EVAL_02/f7_end_to_end.py" "$r" 2
