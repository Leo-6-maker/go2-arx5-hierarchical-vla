"""Score actual fixed37 FE outputs against the pre-registered physical gates.

This partial E1 score cannot replace the independent TRAIN noise panel, source
retention, original native admission or a real task outcome.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from m38_gpu_preflight_v1 import pin,read,require,sha
from scripts.pi0291_arx5_data.native_dataset import matrix_from10
from scripts.pi0292.durable import write

def run(root):
    registry=read(root/"REGISTRY.json");actual=read(root/"OUTPUT/ACTUAL.json")
    require(actual["complete"]and actual["registry_sha256"]==sha(root/"REGISTRY.json"),"Complete bound output required")
    candidate=registry["model"]["id"]
    old={(r["model"],r["frame"],r["repeat"]):r for r in registry["original_outputs"]["rows"]}
    new={(r["frame"],r["repeat"]):r for r in actual["rows"]}
    require(len(new)==74,"Every returned candidate condition is required")
    values=[];actions={}
    for frame in registry["frames"]:
        prior=old["R4",frame["id"],0]
        with np.load(pin(Path(registry["original_outputs"]["root"])/prior["artifact"],prior["action_sha256"]),allow_pickle=False)as f:
            label=f["teacher_H40"].copy()if"teacher_H40"in f else None
            valid=f["valid"][:10].copy()if"valid"in f else None
        for name in("R4",candidate):
            row=prior if name=="R4"else new[frame["id"],0]
            folder=Path(registry["original_outputs"]["root"])if name=="R4"else root/"OUTPUT"
            digest=row["action_sha256"]if name=="R4"else row["artifact_sha256"]
            with np.load(pin(folder/row["artifact"],digest),allow_pickle=False)as f:action=f["physical_H40"].copy()
            actions[name,frame["id"]]=action
            widths=.002+.040*action[:,9]
            speed=np.abs(np.diff(np.r_[frame["previous_command"]["width_m"],widths]))/.05
            require(abs(float(speed.max())-row["g7"]["maximum_speed_m_s"])<1e-12,"Independent physical speed differs")
            entry=dict(model=name,frame=frame["id"],phase=frame["phase"],episode=frame["episode"],
                first_seam_mm_s=float(1000*speed[0]),full_H40_max_mm_s=float(1000*speed.max()),
                margin_to_40_mm_s=float(40-1000*speed.max()),raw_illegal=bool(speed.max()>.040),
                p10_up_request_mm=row["p10_up_request_mm"])
            if label is not None:
                require(frame["has_real_teacher_label"]and valid.shape==(10,)and valid.any(),"Real supported labels required")
                delta=action[:10]-label[:10]
                angle=np.degrees(Rotation.from_matrix(matrix_from10(action[:10])[:,:3,:3]
                    @np.swapaxes(matrix_from10(label[:10])[:,:3,:3],-1,-2)).magnitude())
                entry.update(xyz_rms_mm=float(1000*np.sqrt(np.mean(delta[valid,:3]**2))),
                    jaw_mae_mm=float(40*np.abs(delta[valid,9]).mean()),so3_mean_deg=float(angle[valid].mean()))
            values.append(entry)
    index={(r["model"],r["frame"]):r for r in values}
    frames=registry["frames"];ids=[f["id"]for f in frames]
    oldillegal={i for i in ids if index["R4",i]["raw_illegal"]}
    newillegal={i for i in ids if index[candidate,i]["raw_illegal"]}
    require(len(ids)==37 and len(oldillegal)==5,"Original37/32legal population changed")
    means={}
    for name in("R4",candidate):
        labels=[r for r in values if r["model"]==name and"xyz_rms_mm"in r]
        require(len(labels)==30,"All30 original Teacher conditions required")
        means[name]=dict(overall={k:float(np.mean([r[k]for r in labels]))for k in("xyz_rms_mm","jaw_mae_mm","so3_mean_deg")},
            phase={phase:dict(conditions=len(part),**{k:float(np.mean([r[k]for r in part]))
                for k in("xyz_rms_mm","jaw_mae_mm","so3_mean_deg")})
                for phase in sorted({r["phase"]for r in labels})for part in[[r for r in labels if r["phase"]==phase]]})
    baseline,fe=means["R4"],means[candidate]
    phases={k:dict(observed=v["xyz_rms_mm"],threshold=max(1.10*baseline["phase"][k]["xyz_rms_mm"],
        baseline["phase"][k]["xyz_rms_mm"]+.02))for k,v in fe["phase"].items()}
    lifts=[f["id"]for f in frames if f["phase"]=="LIFT"and f["has_real_teacher_label"]]
    require(len(lifts)==4,"Original four Teacher lift conditions required")
    liftrows=[dict(frame=i,observed=index[candidate,i]["p10_up_request_mm"],
        threshold=.90*index["R4",i]["p10_up_request_mm"],R4=index["R4",i]["p10_up_request_mm"])for i in lifts]
    safe=index[candidate,"R4_SAFE_LIFT"]
    r3open,=[f for f in frames if f["id"]=="TEACHER-4-OPEN"]
    require(r3open["episode"]=="V64_RECOVERY_TRAIN_02"and r3open["phase"]=="OPEN", "Original R3 OPEN binding changed")
    checks=dict(no_new_raw_illegal_on_R4_legal32=not(newillegal-oldillegal),
        safe_grasp_full_H40=index[candidate,"R4_SAFE_GRASP"]["full_H40_max_mm_s"]<=40,
        R3_OPEN_full_H40=index[candidate,r3open["id"]]["full_H40_max_mm_s"]<=40,
        Query84_positive_and_at_least_95pct_R4=safe["p10_up_request_mm"]>0
            and safe["p10_up_request_mm"]>=.95*index["R4","R4_SAFE_LIFT"]["p10_up_request_mm"],
        all_four_Teacher_lifts_at_least_90pct_R4=all(r["observed"]>=r["threshold"]for r in liftrows),
        Teacher30_XYZ=fe["overall"]["xyz_rms_mm"]<=1.05*baseline["overall"]["xyz_rms_mm"],
        every_Teacher_phase_XYZ=all(v["observed"]<=v["threshold"]for v in phases.values()),
        Teacher30_SO3=fe["overall"]["so3_mean_deg"]<=max(1.05*baseline["overall"]["so3_mean_deg"],baseline["overall"]["so3_mean_deg"]+.005),
        Teacher30_jaw=fe["overall"]["jaw_mae_mm"]<=max(1.05*baseline["overall"]["jaw_mae_mm"],baseline["overall"]["jaw_mae_mm"]+.05),
        identical_repeat_determinism=actual["deterministic_identical_repeats"])
    language=[]
    for task in("PLACE","HOLD"):
        suffix="-right"if task=="PLACE"else""
        red,blue=(f"RED_PREGRASP-{task}-{c}{suffix}"for c in("red","blue"))
        vectors={n:1000*(actions[n,blue][:10,:3]-actions[n,red][:10,:3]).mean(axis=0)for n in("R4",candidate)}
        a,b=vectors["R4"],vectors[candidate];den=float(np.linalg.norm(a)*np.linalg.norm(b))
        language.append(dict(task=task,mean_P10_blue_minus_red_xyz_mm={n:v.tolist()for n,v in vectors.items()},
            angle_from_R4_deg=None if den==0 else float(np.degrees(np.arccos(np.clip(np.dot(a,b)/den,-1,1)))),
            candidate_to_R4_magnitude=None if np.linalg.norm(a)==0 else float(np.linalg.norm(b)/np.linalg.norm(a)),
            object_direction_correctness="MISSING_TARGET_GEOMETRY"))
    result=dict(status="ACTUAL_FE_FIXED37_PARTIAL_E1_SCORED",actual_sha256=sha(root/"OUTPUT/ACTUAL.json"),
        registry_sha256=sha(root/"REGISTRY.json"),metrics_code_sha256=sha(Path(__file__)),rows=values,means=means,
        raw_illegal_R4=sorted(oldillegal),raw_illegal_candidate=sorted(newillegal),new_raw_illegal=sorted(newillegal-oldillegal),
        checks=checks,phase_XYZ_thresholds=phases,Teacher_LIFT_thresholds=liftrows,language_pairs=language,
        independent_EXTRA12="UNEXECUTED_UNALLOCATED",source42="SEPARATE_RESULT_REQUIRED",R3_OPEN_frame=r3open["id"],
        E1_admitted=False,native_admission=False,autonomous_task_success_claimed=False,
        new_model_forwards=0,optimizer_updates=0,physics_integrations=0)
    write(root/"OUTPUT/E1_PARTIAL_METRICS.json",result)
    print(root/"OUTPUT/E1_PARTIAL_METRICS.json",sha(root/"OUTPUT/E1_PARTIAL_METRICS.json"),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);run(**vars(p.parse_args()))
