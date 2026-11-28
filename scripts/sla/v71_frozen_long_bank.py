"""Core CPU bank for the newly requested FE1K/5K continuation, no training.

Preserve the original first250 comparison, first500 sample rows and all
actual label/mask/codecs. The long schedule is explicitly new after250.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from m38_gpu_preflight_v1 import pin,read,sha

END=5000
APPEND_SEED=529715000
SCOPE="V71_FE_REQUESTED_1K_5K_EXPOSURE_EXTENSION_V1"


def run(work,original_bank,original_manifest,output):
    from v71_c1_combined_reader import build
    from v65_recovery_course import target_schedule,demographics,PEAK,BATCH,PARTS
    from v61_source_bank import target_identity
    assert not output.exists()
    pin(original_bank,"a8fde923b6453be823fd8097b8440a7ad8780d6d484bc3d882df8a5b070e64ff")
    manifest=read(pin(original_manifest,"ec5e7436b839e8452b61fc137f4fe6f659af2aabb522165c7604413b12d20024"))
    _,target,_,_=build(work)
    assert len(target)==8031 and target_identity(target)==manifest["reader_order"]["target"]
    with np.load(original_bank,allow_pickle=False)as f:old={k:f[k].copy()for k in f.files}
    source=work.parent/"v61-corrected-retention-20261126-01/SOURCE_EARLY_BANK_01"
    public_receipt=read(source/"ACTUAL.json")
    with np.load(pin(source/"BANK.npz",public_receipt["bank_file_sha256"]),allow_pickle=False)as f:
        public={k:f[k].copy()for k in ("robodojo","libero")}
    assert public["robodojo"].shape==(END,80)and public["libero"].shape==(END,16)
    assert np.array_equal(old["libero"],public["libero"][:500])
    target_tail,aux_tail=target_schedule(target,np.random.default_rng(APPEND_SEED),start=500,end=END)
    # The existing sealed Source bank already contains balanced40/40 dual
    # source visits. Retain an explicitly fixed8/8 subset for the extension.
    dual_base=210398
    assert (public["robodojo"][:,:40]<dual_base).all()and(public["robodojo"][:,40:]>=dual_base).all()
    robo_tail=np.column_stack((public["robodojo"][500:,:8],public["robodojo"][500:,40:48]))
    banks=dict(target=np.concatenate((old["target"],target_tail)),
        robodojo=np.concatenate((old["robodojo"],robo_tail)),libero=public["libero"],
        auxiliary_slots=np.concatenate((old["auxiliary_slots"],aux_tail)))
    assert all(np.array_equal(banks[k][:500],old[k])for k in banks)
    rates=np.empty(END,dtype=np.float64);rates[:250]=old["rates"][:250]
    # No rewarmup. Continue smoothly from the actual250 LR to .1*peak.
    t=np.arange(1,END-250+1,dtype=np.float64)/(END-250)
    rates[250:]=.1*PEAK+.5*(rates[249]-.1*PEAK)*(1+np.cos(np.pi*t))
    assert np.array_equal(rates[:250],old["rates"][:250])and(rates[250:]<=rates[249]).all()
    assert np.isclose(rates[-1],.1*PEAK,atol=0,rtol=1e-15)and(np.diff(rates[249:])<=0).all()
    banks["rates"]=rates
    episodes,phases,groups=demographics(target)
    selected=banks["target"]
    assert selected.shape==(END,96)and selected.min()>=0 and selected.max()<8031
    assert (np.diff(np.sort(selected,axis=1),axis=1)>0).all()
    assert all(((groups[selected]==k).sum(axis=1)==v).all()for k,v in PARTS.items())
    assert (episodes[selected[:,94]]!=episodes[selected[:,95]]).all()
    assert banks["auxiliary_slots"].shape==(END,4)and np.array_equal(banks["auxiliary_slots"],np.tile([0,1,48,49],(END,1)))
    full=np.asarray([target.support(i).all()for i in range(len(target))])
    aux_indices=np.take_along_axis(selected,banks["auxiliary_slots"],axis=1)
    assert full[aux_indices].all()and(groups[aux_indices]==["old","old","new","new"]).all()
    assert ((banks["robodojo"]<dual_base).sum(axis=1)==8).all()
    assert banks["robodojo"].min()>=0 and banks["robodojo"].max()<325621
    assert banks["libero"].min()>=0 and banks["libero"].max()<209146
    assert all(ep["split"]in("TRAIN","TRAIN_RECOVERY")for ep,_ in target.rows)
    output.mkdir(mode=0o700);p=output/"BANK.npz"
    with p.open("xb")as f:np.savez_compressed(f,**banks)
    identity=dict(scope=SCOPE,status="CPU_SEALED_REQUESTED_LONG_COURSE_NO_TRAINING",
        code_sha256=sha(Path(__file__)),original_bank_sha256=sha(original_bank),original_manifest_sha256=sha(original_manifest),
        public_bank_sha256=sha(source/"BANK.npz"),public_receipt_sha256=sha(source/"ACTUAL.json"),
        target_reader_order_sha256=target_identity(target),steps=END,bank_sha256=sha(p),
        first500_sample_and_aux_rows_unchanged=True,first250_LR_and_comparison_unchanged=True,
        original500_LR_not_claimed_after250=True,extension_schedule="Cosine_from_actual250_LR_to_0.1_original_peak_at5000_no_rewarmup",
        LR_at250_251_1000_5000=[float(rates[i-1])for i in(250,251,1000,5000)],append_target_seed=APPEND_SEED,
        public_extension_sampling="Existing_sealed_SOURCE_EARLY_5K_Libero_and_fixed8plus8_of40plus40_Robo",
        MODEL_NOISE_SEED=529202611,random_cursors="Global_step_times_original_domain_batch_no_reset",
        batch=BATCH,parts=PARTS,aux_count=4,aux_coefficient=.375,
        total_FM_visits=END*128,total_Go2_visits=END*96,total_Recovery_visits=END*2,total_aux_visits=END*4,
        recovery_episode_visits=dict(Counter(episodes[selected[:,94:]].ravel())),
        recovery_phase_visits=dict(Counter(phases[selected[:,94:]].ravel())),
        new_data_or_masks_or_codecs=False,new_optimizer_updates=0,new_model_forwards=0,new_physics_integrations=0,
        deployment_or_native_admission=False)
    out=output/"ACTUAL.json";out.write_text(json.dumps(identity,indent=2)+"\n");print(out,sha(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("work","original_bank","original_manifest","output"):p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
