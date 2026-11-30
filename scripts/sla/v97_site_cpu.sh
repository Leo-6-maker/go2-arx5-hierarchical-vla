#!/usr/bin/env bash
# V97 CPU-only original compiler binding; no dispatch entry is called.
set -euo pipefail
r=${1:?existing Core V92 root required}
replay=${2:?exact versioned CPU replay source required}
w=/var/tmp/sla-interface-v1-e0.zR0vKd/v62-science-first-20261127-01
source <(sed -n '/^base=/,/^export JAX_PLATFORMS=/p' "$w/v65-1k-handoff-site-01/CORE-HANDOFF-OFFLINE-R2.sh")
export V95_REPLAY_PYTHON="$python" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -B - "$r" "$replay" <<'PY'
from pathlib import Path
import hashlib,json,subprocess,os,sys
r=Path(sys.argv[1]);replay=Path(sys.argv[2])
stage=r/'V96/ENTRY_02'
assert json.loads((stage/'STAGE_CLOSE_ACTUAL.json').read_text())['unknown_native_results']==0
assert all(json.loads(p.read_text())['status']=='CLOSED' for p in stage.rglob('LEASE.json'))
sp=stage/'V95X_F7B_DATA_01/EXECUTION_SPEC.json';spec=json.loads(sp.read_text())
launcher=Path('/var/tmp/sla-interface-v1-e0.zR0vKd/v61-corrected-retention-20261126-01/HOLD-OVERLAY-02/scripts/sla/m38_a_native_v1.py')
assert hashlib.sha256(launcher.read_bytes()).hexdigest()=='904f54907cf46b19cd025c24294ab98b3fcd259ded248df2edf8a2ffd04a0bae'
extra=[str(r/'V97/CODE_CPU_01'),str(r/'V96/CODE_CPU_04'),str(r/'V95/CODE_CPU_04'),str(r/'V95/CODE_CPU_02'),str(r/'V95/CODE_SE_RUNTIME_01'),str(r/'V93/CODE_V94_PREP_01'),str(launcher.parent)]
env=dict(os.environ);env['PYTHONPATH']=':'.join(extra)+':'+spec['native_environment']['PYTHONPATH']+':'+env.get('PYTHONPATH','')
code="""import importlib.util,json,sys,runpy
from pathlib import Path
p=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('readonly_native_binding',p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.bind_native(json.loads(Path(sys.argv[2]).read_text()))
script=sys.argv[3];root=sys.argv[4];sys.argv=[script,root];runpy.run_path(script,run_name='__main__')
"""
# Only import-path binding is called. No case_main, worker_main, model load,
# native registration, reset, rendering or integration is reachable here.
subprocess.run([os.environ['V95_REPLAY_PYTHON'],'-B','-c',code,str(launcher),str(sp),str(replay),str(r)],env=env,check=True)
PY
