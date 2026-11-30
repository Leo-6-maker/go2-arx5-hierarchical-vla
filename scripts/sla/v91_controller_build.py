"""Isolated byte-equivalent controller relink and source-object provenance.

No binary is installed or executed, no WBC parameter changes, no simulation.
Every compile/link output stays below this new task's private directory.
"""
import argparse,json,os,subprocess,time
from pathlib import Path
from v91_runtime_audit import BASE,FROZEN,sha,write

RECOVERY=Path('/tmp/sla-controller-frozen-2009-v7-20261114-02')
def execute(argv,cwd,out,name,timeout=120):
    with(out/(name+'.stdout')).open('x')as so,(out/(name+'.stderr')).open('x')as se:
        p=subprocess.run(argv,cwd=cwd,stdout=so,stderr=se,timeout=timeout)
    write(out/(name+'.COMMAND.json'),dict(argv=list(map(str,argv)),cwd=str(cwd),returncode=p.returncode))
    if p.returncode:raise RuntimeError(name+' failed; inspect exact stderr')

def run(root,attempt='01'):
    out=root/('A0_CONTROLLER_BUILD' if attempt=='01' else 'A0_CONTROLLER_BUILD_R2');out.mkdir(mode=0o700);start=time.monotonic()
    frozen=Path('/mnt/local/hdd1/UserData/liuyu-nfs/Projects/GR00T-WBC/WM02/sla-frozen-controller-byte-custody-v7-20261114-01/go2_x5_ocs2_node')
    assert sha(frozen)==FROZEN and sha(RECOVERY/'go2_x5_ocs2_node')==FROZEN
    link=json.loads((RECOVERY/'link_COMMAND.private.json').read_bytes())
    compiler=json.loads((RECOVERY/'compile_COMMAND.private.json').read_bytes())
    cwd=Path(link['cwd']);assert cwd==BASE/'build/go2_x5_ocs2'
    inputs=[]
    for arg in link['argv']:
        if arg.endswith(('.o','.a','.so')):
            p=Path(arg);p=p if p.is_absolute()else cwd/p
            if p.is_file():inputs.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    write(out/'START.json',dict(pid=os.getpid(),code_sha256=sha(Path(__file__)),frozen_controller_sha256=FROZEN,
        original_link_command_sha256=sha(RECOVERY/'link_COMMAND.private.json'),original_compile_command_sha256=sha(RECOVERY/'compile_COMMAND.private.json'),inputs=inputs))
    cmd=list(link['argv']);i=cmd.index('-o');cmd[i+1]=str(out/'BASELINE_RELINK')
    replacements=[]
    if attempt=='02':
        old='/opt/ros/jazzy/lib/libfastcdr.so.2.2.7';new='/opt/ros/jazzy/lib/libfastcdr.so.2.2.8'
        assert old in cmd and not Path(old).exists()and Path(new).is_file()
        cmd=[new if arg==old else arg for arg in cmd]
        replacements.append(dict(missing_old_path=old,current_link_library=new,current_sha256=sha(Path(new)),
            no_system_path_or_symlink_changed=True,byte_exact_relink_still_required=True))
    execute(cmd,cwd,out,'RELINK',60)
    equivalent=sha(out/'BASELINE_RELINK')==FROZEN
    result=dict(status='ISOLATED_BASELINE_RELINK_COMPLETE',baseline_relink_byte_equal_frozen=equivalent,
        frozen_sha256=FROZEN,relinked_sha256=sha(out/'BASELINE_RELINK'),link_input_files=inputs,
        new_controller_executed=False,baseline_runtime_modified=False,physics_ticks=0,optimizer_updates=0,
        bounded_link_path_repairs=replacements)
    if not equivalent:
        result['status']='ISOLATED_RELINK_IDENTITY_MISMATCH_BLOCKED_NO_OBSERVER_BUILD';write(out/'ACTUAL.json',result);return
    # Recompile only the source actually proposed for direct-use instrumentation.
    source=BASE/'src/ctrl/go2_x5_ocs2/src/WbcBridgeCore.cpp'
    old=cwd/'CMakeFiles/go2_x5_ocs2_node.dir/src/WbcBridgeCore.cpp.o'
    cmd=list(compiler['argv']);cmd[cmd.index('-o')+1]=str(out/'WbcBridgeCore.BASELINE.o');cmd[cmd.index('-c')+1]=str(source)
    execute(cmd,compiler['cwd'],out,'CORE_COMPILE',150)
    current=out/'WbcBridgeCore.BASELINE.o';objmatch=sha(current)==sha(old)
    result.update(source_sha256=sha(source),original_object_sha256=sha(old),recompiled_object_sha256=sha(current),source_complete_object_exact=objmatch)
    # Object hash may differ only in compiler-generated file-unit labels. Keep
    # the full disassembly to resolve it; never assume such a mismatch harmless.
    for p,name in((old,'ORIGINAL_CORE_DISASSEMBLY.txt'),(current,'RECOMPILED_CORE_DISASSEMBLY.txt')):
        text=subprocess.check_output(['objdump','-drC',str(p)],text=True);(out/name).open('x').write(text)
    if not objmatch:
        result['status']='BYTE_EXACT_FROZEN_RELINK_PASS_SOURCE_OBJECT_MISMATCH_REQUIRES_FUNCTION_AUDIT'
    else:
        result['status']='BYTE_EXACT_FROZEN_RELINK_AND_CURRENT_CORE_SOURCE_OBJECT_PASS_OBSERVER_NOT_YET_ADDED'
    result.update(wall_seconds=time.monotonic()-start,new_simulator_starts=0,new_native_attempts=0)
    write(out/'ACTUAL.json',result);print(out/'ACTUAL.json',sha(out/'ACTUAL.json'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--attempt',choices=('01','02'),default='01');run(**vars(p.parse_args()))
