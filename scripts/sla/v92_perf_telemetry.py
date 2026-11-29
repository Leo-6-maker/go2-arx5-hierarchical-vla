"""Bounded read-only samples of the already allocated V92 H200 training PID.

No profiler injection, CUDA computation, optimizer, training-source mutation or
resource scheduler. Run on the existing job's allocated node under its owner.
"""
import argparse,csv,datetime,json,os,subprocess,time
from pathlib import Path

FIELDS='uuid,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,temperature.gpu,pstate,mig.mode.current'

def run(output,job,samples,interval):
    assert os.getuid()==22182 and 3<=samples<=120 and .5<=interval<=2
    assert job=='740019.hopper-m-02'and not output.exists()
    root=output.parent;capsule=root/'F2-FORMAL-0000-0250-01'
    started=json.loads((capsule/'GPU_STARTED.json').read_bytes());assert started['job']==job
    pid=started['pid'];process=Path('/proc')/str(pid)
    assert process.stat().st_uid==os.getuid()
    command=(process/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert str(capsule)in command and '/CODE_FORMAL/v92_fast_worker.py'in command
    matches=[]
    for row in csv.reader(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True).splitlines()):
        if int(row[0].strip())==pid:matches.append(row[1].strip())
    assert len(set(matches))==1;uuid=matches[0]
    begin=datetime.datetime.now(datetime.timezone.utc).isoformat();rows=[];rate=os.sysconf('SC_CLK_TCK')
    for index in range(samples):
        if not process.exists():break
        before=time.monotonic();text=subprocess.check_output(['nvidia-smi',f'--id={uuid}',f'--query-gpu={FIELDS}','--format=csv,noheader,nounits'],text=True)
        values=next(csv.reader(text.splitlines()));gpu=dict(zip(FIELDS.split(','),(v.strip()for v in values),strict=True))
        assert gpu['uuid']==uuid and 'H200'in gpu['name']
        stat=(process/'stat').read_text().rsplit(')',1)[1].split();io={}
        try:io={k:int(v)for k,v in(line.split(':',1)for line in(process/'io').read_text().splitlines())}
        except PermissionError:io={'unavailable':'PROC_IO_PERMISSION'}
        rows.append(dict(index=index,monotonic_s=before,query_wall_s=time.monotonic()-before,GPU=gpu,
            process_cpu_seconds=(int(stat[11])+int(stat[12]))/rate,process_threads=int(stat[17]),
            process_RSS_bytes=int(stat[21])*os.sysconf('SC_PAGE_SIZE'),process_io=io))
        if index+1<samples:time.sleep(max(0,interval-(time.monotonic()-before)))
    assert len(rows)>=3
    result=dict(status='LIVE_ALLOCATED_H200_READ_ONLY_TIME_SERIES_NOT_OPERATOR_PROFILE',job=job,host=os.uname().nodename,
        pid=pid,UID=os.getuid(),GPU_uuid=uuid,start_UTC=begin,samples=rows,
        nominal_interval_s=interval,measured_span_s=rows[-1]['monotonic_s']-rows[0]['monotonic_s'],
        CUDA_or_training_mutation=False,new_updates=0,existing_job_updates_not_counted_as_new_by_telemetry=True,
        unavailable=['TENSOR_CORE_ACTIVE_COUNTER','CUDA_KERNEL_TIMELINE','LIVE_JAX_MEMORY_STATS','INTERNAL_PREPROCESS_H2D_D2H_OPTIMIZER_TIME'],
        missing_components_require_isolated_instrumented_qualification=True,
        GPU_util_is_sampled_busy_percent_not_tensor_efficiency=True)
    with output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(output=str(output),samples=len(rows),span=result['measured_span_s'],GPU_uuid=uuid)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('job');p.add_argument('--samples',type=int,default=45);p.add_argument('--interval',type=float,default=1.0);run(**vars(p.parse_args()))
