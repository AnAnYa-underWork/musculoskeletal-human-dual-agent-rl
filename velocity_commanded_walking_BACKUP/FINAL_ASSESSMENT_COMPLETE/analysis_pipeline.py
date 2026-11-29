from pathlib import Path
import shutil, hashlib, json
import re
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).parent
EXP={'Baseline':'baseline','Experiment A':'experiment_A','Experiment B':'experiment_B'}
ALL={**EXP,'Final model':'final_stable_model'}
def mkdir(p): p.mkdir(parents=True,exist_ok=True); return p
def save(df,p): mkdir(p.parent); df.to_csv(p,index=False)
def plot(df,x,y,title,path,group=None):
    if x not in df or y not in df:return
    fig,ax=plt.subplots(figsize=(7,4))
    if group and group in df:
        for k,g in df.groupby(group): ax.plot(g[x],g[y],marker='.',label=str(k))
        ax.legend(fontsize=7)
    else: ax.plot(df[x],df[y],marker='.',linewidth=1)
    ax.set(xlabel=x,ylabel=y,title=title); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)

# Put preserved Phase 2 plots in the correctly named folder.
fm=R/'final_stable_model'; mkdir(fm/'plots')
for f in list((fm/'csv').glob('*.png')): shutil.move(str(f),str(fm/'plots'/f.name))
for src in [Path('FINAL_STABLE_WALKING/logs'),Path('FINAL_STABLE_WALKING/evaluation')]:
    if src.exists():
        for f in src.glob('*.csv'): shutil.copy2(f,fm/'csv'/f.name)

training={}; episodes={}; conf=[]; updates=[]; eps=[]
for label,key in EXP.items():
    base=R/'original_experiments'/key
    t=pd.read_csv(base/'logs/training_metrics.csv'); e=pd.read_csv(base/'logs/episode_metrics.csv')
    training[label]=t; episodes[label]=e
    t['experiment']=label; e['experiment']=label; updates.append(t); eps.append(e)
    cfg=(base/'config.yaml').read_text(encoding='utf-8')
    def confval(name):
        m=re.search(r'^  '+re.escape(name)+r':\s*([^\n]+)',cfg,re.M)
        return float(m.group(1)) if m else None
    seedm=re.search(r'^seed:\s*(\d+)',cfg,re.M)
    conf.append({'experiment':label,'learning_rate':confval('learning_rate'),'entropy_coefficient':confval('ent_coef'),'seed':int(seedm.group(1)) if seedm else None,'total_steps':int(t.global_steps.max()),'episodes':len(e),'mean_reward':e.episode_reward.mean(),'mean_length':e.episode_length.mean(),'mean_velocity_mae':e.vel_mae.mean(),'fall_rate':e.termination_reason.ne('time_limit').mean(),'termination_reasons':e.termination_reason.value_counts().to_dict()})
U=pd.concat(updates,ignore_index=True); E=pd.concat(eps,ignore_index=True)
save(pd.DataFrame(conf),R/'final_comparison/tables/experiment_summary.csv')
save(U,R/'convergence_analysis/metrics/ppo_updates_combined.csv'); save(E,R/'performance_analysis/metrics/episodes_combined.csv')

# Experimental exploration measures from logged policy entropy/action scale.
for col,cat in [('entropy','policy_entropy'),('action_std','action_standard_deviation')]:
    if col in U:
        plot(U,'global_steps',col,'Policy '+col,R/'exploration_vs_exploitation/plots'/f'{cat}_over_steps.png','experiment')
        save(U[['experiment','update','global_steps',col]],R/'exploration_vs_exploitation/metrics'/f'{cat}.csv')
for col in ['actor_loss','critic_loss','approx_kl','clip_fraction','explained_variance','grad_norm','fps','mean_episode_reward','mean_episode_length','mean_vel_mae']:
    if col in U: plot(U,'global_steps',col,col.replace('_',' ').title(),R/'convergence_analysis/plots'/f'{col}.png','experiment')
for col in ['episode_reward','episode_length','vel_mae','mean_vx','mean_muscle_act']:
    if col in E: plot(E,'global_steps',col,col.replace('_',' ').title(),R/'performance_analysis/plots'/f'{col}.png','experiment')
for col in ['comp_R_velocity','comp_R_posture','comp_R_gait','comp_R_stability','comp_C_effort','comp_C_fall']:
    if col in E: plot(E,'global_steps',col,col.replace('comp_','').replace('_',' ').title(),R/'performance_analysis/plots'/f'{col}.png','experiment')
for label,e in episodes.items():
    x=e.copy(); x['fall']=x.termination_reason.ne('time_limit').astype(int); x['cumulative_fall_rate']=x.fall.expanding().mean()
    plot(x,'episode','cumulative_fall_rate',label+' cumulative fall rate',R/'stability_analysis/plots'/f'{EXP[label]}_fall_rate.png')
    save(x.groupby('termination_reason').size().rename('episodes').reset_index(),R/'stability_analysis/tables'/f'{EXP[label]}_terminations.csv')

# Common independent evaluation: 5 trials per command per checkpoint.
trials=[]; sums=[]
for label,key in ALL.items():
    p=R/'independent_evaluation/csv'/key/'eval_trials.csv'
    d=pd.read_csv(p); d['model']=label; d['tracking_success_threshold']=d.command_velocity.abs().mul(.15).clip(lower=.08); d['tracking_success']=d.vel_mae.le(d.tracking_success_threshold)
    trials.append(d)
    s=d.groupby(['model','command_velocity'],as_index=False).agg(episodes=('trial_idx','count'),mean_actual_velocity=('mean_actual_vx','mean'),mean_mae=('vel_mae','mean'),mean_duration=('episode_duration_s','mean'),fall_rate=('fell','mean'),success_rate=('tracking_success','mean'))
    sums.append(s)
T=pd.concat(trials,ignore_index=True); S=pd.concat(sums,ignore_index=True)
save(T,R/'independent_evaluation/tables/all_eval_trials.csv'); save(S,R/'independent_evaluation/tables/velocity_summary.csv')
save(S,R/'final_comparison/tables/independent_eval_comparison.csv')
for y in ['mean_mae','mean_actual_velocity','fall_rate','success_rate','mean_duration']:
    plot(S,'command_velocity',y,'Independent evaluation: '+y,R/'independent_evaluation/plots'/f'{y}.png','model')

# Hyperparameter analysis separates measured comparisons from interpretation.
save(pd.DataFrame(conf),R/'hyperparameter_analysis/tables/observed_configurations.csv')
obs=pd.DataFrame(conf)[['experiment','learning_rate','entropy_coefficient','mean_reward','mean_length','mean_velocity_mae','fall_rate']]
save(obs,R/'hyperparameter_analysis/metrics/observed_hyperparameter_outcomes.csv')
for metric in ['mean_reward','mean_length','mean_velocity_mae','fall_rate']:
    plot(obs,'experiment',metric,'Observed '+metric,R/'hyperparameter_analysis/plots'/f'{metric}.png')

# Useful graph coverage: per-experiment views plus combined model comparisons.
for label,e in episodes.items():
    for x,y in [('episode','episode_reward'),('episode','episode_length'),('episode','vel_mae'),('command_velocity','mean_vx')]:
        if x in e and y in e: plot(e,x,y,f'{label}: {y}',R/'all_graphs'/f'{EXP[label]}_{y}_by_{x}.png')
for col in ['episode_reward','episode_length','vel_mae','mean_vx']:
    if col in E: plot(E,'global_steps',col,'Across original experiments: '+col,R/'final_comparison/plots'/f'{col}.png','experiment')

# Essential tables/metrics and explicit observed limitations.
save(E.groupby('experiment',as_index=False).agg(episodes=('episode','count'),mean_reward=('episode_reward','mean'),std_reward=('episode_reward','std'),mean_length=('episode_length','mean'),mean_velocity_mae=('vel_mae','mean'),fall_rate=('termination_reason',lambda x:x.ne('time_limit').mean())),R/'performance_analysis/tables/performance_summary.csv')
save(E.groupby(['experiment','termination_reason']).size().rename('count').reset_index(),R/'stability_analysis/tables/termination_counts.csv')
save(U.groupby('experiment',as_index=False).agg(updates=('update','count'),first_entropy=('entropy','first'),last_entropy=('entropy','last'),first_action_std=('action_std','first'),last_action_std=('action_std','last'),first_mean_reward=('mean_episode_reward','first'),last_mean_reward=('mean_episode_reward','last')),R/'exploration_vs_exploitation/tables/exploration_summary.csv')
findings=[{'finding':'All baseline/A/B training episodes terminated by excessive_pitch.','evidence':'Copied per-episode training CSVs.'},{'finding':'All 100 common evaluation episodes ended from excessive_pitch.','evidence':'25 deterministic episodes per model; five commands and five trials each.'},{'finding':'No successful stable walking was demonstrated in this evidence set.','evidence':'Independent evaluation walking_success and termination fields.'},{'finding':'The final Phase 2 run stopped before its configured step budget; last saved checkpoint is preserved.','evidence':'Copied training logs/checkpoints.'}]
save(pd.DataFrame(findings),R/'limitations_and_observations/observed_findings.csv')
save(pd.DataFrame([{'limitation':'Independent evaluation is deterministic and limited to five commands and five trials per model.'},{'limitation':'Training seeds are single-seed runs; statistical generalisation is not established.'},{'limitation':'The final model selection uses the available saved checkpoint; all tested final-model episodes fell.'}]),R/'limitations_and_observations/limitations.csv')

# Central indexes are copies with stable prefixed names for quick browsing.
for f in R.rglob('*.png'):
    if 'all_graphs' not in f.parts: shutil.copy2(f,R/'all_graphs'/f'{f.parent.name}_{f.name}')
for f in R.rglob('*.csv'):
    if 'all_' not in f.parts and f.name!='file_manifest.csv':
        shutil.copy2(f,R/'all_csv'/f'{f.parent.name}_{f.name}')
        if 'tables' in f.parts: shutil.copy2(f,R/'all_tables'/f'{f.parent.name}_{f.name}')
        if 'metrics' in f.parts: shutil.copy2(f,R/'all_metrics'/f'{f.parent.name}_{f.name}')
for f in R.rglob('*.mp4'):
    if 'all_videos' not in f.parts: shutil.copy2(f,R/'all_videos'/f'{f.parent.name}_{f.name}')
for f in R.rglob('*.pt'):
    if 'all_checkpoints' not in f.parts: shutil.copy2(f,R/'all_checkpoints'/f'{f.parent.name}_{f.name}')
for f in R.rglob('*'):
    if f.is_file() and f.suffix.lower() in ('.yaml','.yml','.json') and not any(s.startswith('all_') for s in f.parts):
        shutil.copy2(f,R/'all_configurations'/f'{f.parent.name}_{f.name}')
try:
    import imageio.v3 as iio
    video_rows=[]
    for v in (R/'all_videos').glob('*.mp4'):
        try:
            meta=iio.immeta(v); video_rows.append({'file':v.name,'frames':meta.get('nframes'),'fps':meta.get('fps'),'duration_s':meta.get('duration'),'bytes':v.stat().st_size})
        except Exception as exc: video_rows.append({'file':v.name,'metadata_error':str(exc),'bytes':v.stat().st_size})
    save(pd.DataFrame(video_rows),R/'all_metrics/video_metadata.csv')
except Exception as exc:
    (R/'all_metrics/video_metadata_error.txt').write_text(str(exc),encoding='utf-8')

# One manifest for reproducibility and copy integrity; source originals remain untouched.
manifest=[]
for f in R.rglob('*'):
    if not f.is_file() or f.name=='file_manifest.csv': continue
    rel=f.relative_to(R).as_posix(); h=hashlib.sha256(f.read_bytes()).hexdigest()
    manifest.append({'relative_path':rel,'bytes':f.stat().st_size,'sha256':h,'kind':'generated' if rel.startswith(('independent_evaluation/','analysis_pipeline.py','all_')) else 'preserved_or_generated'})
save(pd.DataFrame(manifest),R/'file_manifest.csv')
graphs=list(R.rglob('*.png')); csvs=list(R.rglob('*.csv'))
readme=f'''# Final assessment evidence bundle\n\nThis folder preserves copies of the three original PPO experiments and the bounded final stability run. No training was performed during this assessment.\n\n- {len(graphs)} graph files and {len(csvs)} CSV files are included.\n- Common inference-only evaluation: 4 checkpoints × 5 commanded velocities × 5 deterministic trials (100 episodes total).\n- All 100 episodes ended by excessive pitch; successful stable walking was not demonstrated.\n- Evaluation protocol, source copies, checkpoint copies, videos, plots, metrics, and SHA-256 manifest are included.\n- Original source experiment folders were not modified.\n'''
(R/'README.md').write_text(readme,encoding='utf-8')
print(json.dumps({'graphs':len(graphs),'csv':len(csvs),'eval_episodes':len(T),'manifest_entries':len(manifest),'summary':conf},default=str))
