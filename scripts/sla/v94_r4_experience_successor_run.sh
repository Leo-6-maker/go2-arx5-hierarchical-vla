set -e
w=/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01
source <(sed -n '/^base=/,/^export JAX_PLATFORMS=/p' "$w/v65-1k-handoff-site-01/CORE-HANDOFF-OFFLINE-R2.sh")
export PYTHONPATH="$w/v7-pair-eval-code.TasQny:$w/v7-core-endpoint-code.ODeeFU:$w/v7-core-provider-readback.kRGB4h:$w/v65-1k-handoff-site-01:$w/v65-3k-core-audit-code-01:$PYTHONPATH"

r=/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v92-sla-base-first-20261129-01
up=/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-v9-base-multisource-20261129-01/P1_ASSETS/UPSTREAM/SLA
export PYTHONPATH="$r/V93/CODE_F7_EVAL_01:$r/F6/CODE_EVAL_01:$r/CODE_F5_EVAL_04:$r/CODE:$up/src:$up/packages/openpi-client/src:$PYTHONPATH"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

set -euo pipefail
umask 077
unset XLA_PYTHON_CLIENT_PREALLOCATE JAX_ENABLE_X64
export PYTHONPATH="$r/V93/CODE_REC_R4_RUN_02:$r/V93/CODE_V94_PREP_01:$PYTHONPATH"
exec "$python" -B "$r/V93/CODE_REC_R4_RUN_02/v94_r4_experience_run.py" "$r" --round 1 --technical-successor
