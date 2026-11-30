"""Bounded read-only FM gradient diagnosis at the sealed formal250 endpoint.

Five model forward/backward calls per phase: original all32 objective and four
additive P10/suffix x active7/padded25 components. No optimizer is constructed.
Rows/slot keys are selected from the already sealed bank before model outputs.
"""
import argparse, hashlib, json, os, resource, time
from pathlib import Path
from contextlib import closing, nullcontext
import numpy as np
from v91_runtime_audit import sha, write

PLAN = '3af4c69f74f1e907bc520fc32655918d72cfdd48'
GROUPS = ('APPROACH_DESCEND', 'CLOSE', 'LIFT', 'HOLD')
PARTS = {'P10_ACTIVE7': (0,10,0,7), 'SUFFIX_ACTIVE7': (10,40,0,7),
         'P10_PAD25': (0,10,7,32), 'SUFFIX_PAD25': (10,40,7,32)}


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())


def prepare(root, output):
    from v92_fast_worker import load_data
    data = load_data(root); arrays, _, metadata = data
    bank = np.asarray(arrays['BANK2000'][250]); groups = {}
    for group in GROUPS:
        slots = [i for i,row in enumerate(bank) if metadata[int(row)]['group'] == group][:6]
        assert len(slots) == 6
        rows = bank[slots]
        groups[group] = dict(slots=slots, local_rows=rows.tolist(),
            original_rows=[metadata[int(i)]['original_row'] for i in rows],
            episodes=[metadata[int(i)]['episode'] for i in rows],
            actual_keys_SHA256=hashlib.sha256(np.asarray(arrays['RNG_KEYS2000'][250, slots]).tobytes()).hexdigest())
    specification = dict(schema='V92_FORMAL250_FM_COMPONENTS_READ_ONLY_V1', plan=PLAN,
        endpoint=250, bank_step=250, groups=groups, components=PARTS,
        model_calls_max=20, sample_forward_backward_visits_max=120,
        new_optimizer_updates=0, physics_ticks=0, prior_fixed_offline=82,
        fixed_offline_cap=1800, charged_fixed_offline_after_max=102,
        original_per_sample_supported_time_and32_denominator=True,
        no_state_action_noise_or_dropout_change=True,
        no_new_training_or_native_admission=True,
        F0_ACTUAL_SHA256=sha(root/'F0/ACTUAL.json'),
        source_inference_SHA256='470da454684b5564214300f8ed12bdc786d1598cf611f29948079b77b2f134c6',
        source_code_SHA256=sha(Path(__file__)))
    write(output, specification)
    print(json.dumps(dict(status='FM_COMPONENT_ROSTER_SEALED_CPU_NOT_MODEL_RUN',
                         roster_SHA256=sha(output), groups=groups)))


def component_function(graph, bounds):
    import jax, jax.numpy as jnp
    from flax import nnx
    from openpi.models import pi0
    from v91_sla_single_task import flow_inputs
    t0,t1,c0,c1 = bounds
    def loss(active, frozen, obs, actions, support, noise, tau):
        with jax.default_matmul_precision('highest'):
            policy = nnx.merge(graph,active['expert'],active['io'],active['vlm_lora'],frozen)
            x,u = flow_inputs(actions,support,noise,tau,xp=jnp)
            prefix,pm,pa = policy.embed_prefix(obs)
            suffix,sm,sa,condition = policy.embed_suffix(obs,x,tau)
            valid = jnp.concatenate((pm,sm),axis=1); ar = jnp.concatenate((pa,sa),axis=0)
            (_,out),_ = policy.PaliGemma.llm([prefix,suffix],mask=pi0.make_attn_mask(valid,ar),
                positions=jnp.cumsum(valid,axis=1)-1,adarms_cond=[None,condition])
            velocity = policy.action_out_proj(out[:,-40:])
            error = jnp.where(support[...,None],jnp.square(velocity-u),0.)
            denominator = 32*jnp.sum(support,axis=-1)
            value = jnp.mean(jnp.sum(error[:,t0:t1,c0:c1],axis=(-2,-1))/denominator)
            channels = jnp.mean(jnp.sum(error,axis=1)/jnp.sum(support,axis=-1)[:,None],axis=0)
            return value,channels
    return jax.jit(jax.value_and_grad(loss,has_aux=True))


def dot(a,b):
    import jax
    value = 0.
    for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
        value += float(np.sum(np.asarray(x,dtype=np.float64)*np.asarray(y,dtype=np.float64)))
    return value


def norm(tree):
    return float(np.sqrt(max(0.,dot(tree,tree))))


def run(root, roster, output, site='core'):
    import jax
    from flax import nnx
    from openpi.models import pi0
    from v92_fast_worker import batch,load_data,digest_tree
    from v92_provider import Provider
    from v91_sla_single_task import config,loss_and_grad
    assert os.getuid() == (2009 if site=='core'else 22182)
    if site=='core': assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
    scope = json.loads(roster.read_text()); assert scope['plan'] == PLAN and scope['model_calls_max'] == 20
    assert scope['prior_fixed_offline']+scope['model_calls_max'] <= scope['fixed_offline_cap']
    assert sha(Path(__file__)) == scope['source_code_SHA256'] and not output.exists()
    calls = 0; start = time.monotonic()
    if site=='core':
        from scripts.pi0292.durable import OwnerLock
        from m38_gpu_preflight_v1 import check_gpu
        from v92_diag_eval import LOCK,GPU
        owner=closing(OwnerLock(LOCK))
    else: owner=nullcontext()
    with owner:
        if site=='core':
            resource_check = check_gpu(GPU,25763516416,36*1024**3)
            checkpoint=root/'F3_PROVIDER_STEP0250_STAGING'
        else:
            from hopper_pbs import native
            resource_check=native(os.environ['PBS_JOBID'])
            assert resource_check['job_state']=='R'and resource_check['Job_Owner'].split('@')[0]=='e1192548'
            assert resource_check['project']=='CFP04-CF-007'and resource_check['Resource_List']['ngpus']==1
            assert jax.default_backend()=='gpu'and len(jax.devices())==1 and'H200'in jax.devices()[0].device_kind
            checkpoint=root/'F2-FORMAL-0000-0250-01/STEP0250'
        output.mkdir(mode=0o700)
        write(output/'INTENT.json',dict(scope=scope,roster_SHA256=sha(roster),resources=resource_check,PID=os.getpid()))
        try:
            assets=root/'F0/PACKAGE'
            provider=Provider(checkpoint,inference_sha256=scope['source_inference_SHA256'],
                statistics=assets/'STATISTICS.json',statistics_sha256=sha(assets/'STATISTICS.json'),
                tokenizer=assets/'tokenizer.model',tokenizer_sha256=sha(assets/'tokenizer.model'))
            active,frozen=provider.active,provider.frozen
            box={}
            def shape(key):
                graph,state=nnx.split(pi0.Pi0(config(),rngs=nnx.Rngs(key)));box['graph']=graph;return state
            jax.eval_shape(shape,jax.random.PRNGKey(529910));graph=box['graph']
            initial_frozen=digest_tree(frozen)
            functions={'ALL32':loss_and_grad(graph),**{k:component_function(graph,v)for k,v in PARTS.items()}}
            data=load_data(root); results={}
            for group,selection in scope['groups'].items():
                inputs= batch(data,np.asarray(selection['slots']),250)
                obs,actions,support,noise,tau,rows,dropped=inputs
                assert rows.tolist() == selection['local_rows']
                append(output/'INPUTS.jsonl',dict(group=group,rows=rows.tolist(),drop=dropped.tolist(),
                    noise_SHA256=hashlib.sha256(np.asarray(noise).tobytes()).hexdigest(),
                    tau_SHA256=hashlib.sha256(np.asarray(tau).tobytes()).hexdigest()))
                gradients={}; values={}; channels=None
                for name,function in functions.items():
                    assert time.monotonic()-start < 3300 and calls<20
                    append(output/'MODEL_CALLS.jsonl',dict(kind='START',group=group,objective=name,model_rows=6,PID=os.getpid()))
                    clock=time.monotonic();(loss,aux),gradient=function(active,frozen,obs,actions,support,noise,tau)
                    jax.block_until_ready((loss,gradient)); calls+=1
                    host=jax.tree.map(np.asarray,gradient)
                    assert all(np.isfinite(v).all()for v in jax.tree.leaves(host)) and np.isfinite(float(loss))
                    gradients[name]=host;values[name]=float(loss)
                    if name!='ALL32': channels=np.asarray(aux).tolist()
                    append(output/'MODEL_CALLS.jsonl',dict(kind='COMPLETE',group=group,objective=name,loss=float(loss),
                        group_gradient_norms={k:norm(v)for k,v in host.items()},wall_including_compile_s=time.monotonic()-clock,
                        GPU_memory=jax.devices()[0].memory_stats()))
                    del gradient
                # Leafwise reductions avoid allocating several additional
                # full1.83GB host trees merely to report norms and cosines.
                trees=[jax.tree.leaves(gradients[k])for k in PARTS]
                delta2=0.
                for full,*parts in zip(jax.tree.leaves(gradients['ALL32']),*trees,strict=True):
                    difference=sum(parts)-full
                    delta2+=float(np.sum(difference.astype(np.float64)**2))
                p10,psuf,d10,dsuf=[gradients[k]for k in PARTS]
                np_=float(np.sqrt(max(0.,dot(p10,p10)+dot(psuf,psuf)+2*dot(p10,psuf))))
                nd=float(np.sqrt(max(0.,dot(d10,d10)+dot(dsuf,dsuf)+2*dot(d10,dsuf))))
                cross=sum(dot(p,d)for p in(p10,psuf)for d in(d10,dsuf))
                interaction=dict(physical_gradient_norm=np_,padded_gradient_norm=nd,
                    padded_over_physical=nd/(np_+1e-30),physical_padded_cosine=cross/(np_*nd+1e-30))
                group_norms={name:{k:norm(v)for k,v in grad.items()}for name,grad in gradients.items()}
                results[group]=dict(n=6,losses=values,channel_MSE=channels,gradient_norms=group_norms,interaction=interaction,
                    additive_loss_error=abs(sum(values[k]for k in PARTS)-values['ALL32']),
                    additive_gradient_relative_L2=float(np.sqrt(delta2))/(norm(gradients['ALL32'])+1e-30),
                    rounding_diagnostics_not_elementwise_equivalence_gate=True)
                write(output/(group+'.json'),results[group])
                print('V92_FM_COMPONENT',group,json.dumps(interaction),flush=True)
                del gradients,trees,full,parts,difference,p10,psuf,d10,dsuf,host
            assert calls==20 and digest_tree(frozen)==initial_frozen
            write(output/'ACTUAL.json',dict(status='REAL_FORMAL250_FOUR_PHASE_FM_GRADIENT_COMPONENTS_COMPLETE_READ_ONLY',
                results=results,source_inference_SHA256=scope['source_inference_SHA256'],scope_SHA256=sha(roster),
                actual_model_forward_backward_calls=calls,actual_sample_visits=120,
                fixed_offline_attempts_charged_cumulative=scope['prior_fixed_offline']+calls,
                prior_started_without_completion=scope.get('prior_started_without_completion',0),
                fixed_offline_confirmed_completed_cumulative=scope['prior_fixed_offline']-scope.get('prior_started_without_completion',0)+calls,
                optimizer_updates=0,physics_ticks=0,runtime_site=site,
                frozen_bytes_unchanged=True,full_model_gradient_calls_not_sampler_inferences=True,
                no_native_or_formal500_admission=True,peak_host_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                wall_seconds=time.monotonic()-start,source_SHA256=sha(Path(__file__))))
        except BaseException as exc:
            write(output/'FAILURE.json',dict(error_type=type(exc).__name__,error=str(exc),completed_calls=calls,
                optimizer_updates=0,physics_ticks=0,unknown_started_calls_retained=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('prepare','run'))
    p.add_argument('root',type=Path);p.add_argument('output',type=Path);p.add_argument('--roster',type=Path)
    p.add_argument('--site',choices=('core','hopper'),default='core')
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.root,a.output)
    else:run(a.root,a.roster,a.output,a.site)
