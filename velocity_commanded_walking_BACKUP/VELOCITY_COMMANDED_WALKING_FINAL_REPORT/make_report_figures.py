from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
DATA=Path('FINAL_ASSESSMENT_COMPLETE')
models={'Baseline':'baseline','Experiment A':'experiment_A','Experiment B':'experiment_B','Final attempt':'final_stable_model'}
colors={'Baseline':'#1f77b4','Experiment A':'#ff7f0e','Experiment B':'#2ca02c','Final attempt':'#9467bd'}
def save(fig, rel):
    p=ROOT/rel; p.parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(p,dpi=180,bbox_inches='tight'); plt.close(fig)
def styled(ax): ax.grid(alpha=.23); ax.spines[['top','right']].set_visible(False)
logs={}
for label,key in models.items():
    src=(Path('FINAL_STABLE_WALKING/logs/training_metrics.csv') if key=='final_stable_model' else DATA/'original_experiments'/key/'logs/training_metrics.csv')
    df=pd.read_csv(src); df['model']=label; logs[label]=df
def train_plot(col,title,ylabel,rel):
    fig,ax=plt.subplots(figsize=(7.2,4.0))
    for name,d in logs.items():
        if col in d: ax.plot(d.global_steps,d[col],label=name,color=colors[name],lw=1.5)
    ax.set(title=title,xlabel='Environment steps',ylabel=ylabel); styled(ax); ax.legend(frameon=False,fontsize=8); save(fig,rel)
for col,title,y,folder in [
 ('mean_episode_reward','Training return by environment steps','Mean episode return','training'),
 ('mean_episode_length','Episode length during training','Mean episode length (steps)','training'),
 ('entropy','Policy entropy during training','Entropy (logged PPO metric)','exploration_exploitation'),
 ('action_std','Action standard deviation during training','Mean action standard deviation','exploration_exploitation'),
 ('actor_loss','PPO actor loss during training','Actor loss','convergence'),
 ('critic_loss','PPO critic loss during training','Critic loss','convergence'),
 ('approx_kl','PPO approximate KL during training','Approximate KL','convergence'),
 ('clip_fraction','PPO clipping fraction during training','Clip fraction','convergence'),
 ('explained_variance','Value-function explained variance','Explained variance','convergence'),
 ('learning_rate','Learning rate schedule during training','Learning rate','hyperparameters')]:
    train_plot(col,title,y,f'figures/{folder}/{col}.png')

evals=[]
for label,key in models.items():
    d=pd.read_csv(DATA/'independent_evaluation'/'csv'/key/'eval_trials.csv')
    d['model']=label; evals.append(d)
E=pd.concat(evals,ignore_index=True)
E['command_velocity']=E.command_velocity.round(2)
summary=E.groupby(['model','command_velocity'],as_index=False).agg(actual_vx=('mean_actual_vx','mean'),duration=('episode_duration_s','mean'),fall_rate=('fell','mean'),distance=('distance_x_m','mean'))
summary.to_csv(ROOT/'tables/independent_evaluation_summary.csv',index=False)
def evalplot(col,title,ylabel,rel,ideal=False):
    fig,ax=plt.subplots(figsize=(7.2,4.2))
    for name,d in summary.groupby('model'):
        ax.plot(d.command_velocity,d[col],marker='o',lw=1.7,label=name,color=colors[name])
    if ideal: ax.plot([.2,.8],[.2,.8],'k--',lw=1,label='Ideal tracking')
    ax.set(title=title,xlabel='Commanded forward velocity (m/s)',ylabel=ylabel); styled(ax); ax.legend(frameon=False,fontsize=8); save(fig,rel)
evalplot('actual_vx','Commanded and measured forward velocity','Mean actual forward velocity (m/s)','figures/performance/commanded_vs_actual.png',True)
evalplot('duration','Survival duration by command','Mean episode duration (s)','figures/stability/survival_duration.png')
evalplot('fall_rate','Fall rate by command','Fraction terminated by a fall','figures/stability/fall_rate_by_command.png')
evalplot('distance','Forward displacement by command','Mean displacement along forward axis (m)','figures/performance/forward_displacement.png')

# Actual velocity distributions, one observation per deterministic evaluation trial.
fig,ax=plt.subplots(figsize=(8,4.5)); E.boxplot(column='mean_actual_vx',by=['model','command_velocity'],ax=ax,grid=False,rot=55)
ax.set_title('Actual forward velocity across evaluation trials'); ax.set_xlabel('Model and commanded velocity'); ax.set_ylabel('Mean actual forward velocity (m/s)'); fig.suptitle(''); styled(ax); save(fig,'figures/performance/actual_velocity_distribution.png')

# End-of-run metrics show outcomes; use return/duration/fall, no error measures.
rows=[]
for name,d in logs.items():
    rows.append({'model':name,'steps':int(d.global_steps.max()),'mean_return':float(d.mean_episode_reward.iloc[-1]),'mean_episode_length':float(d.mean_episode_length.iloc[-1]),'policy_entropy':float(d.entropy.iloc[-1]),'action_std':float(d.action_std.iloc[-1])})
end=pd.DataFrame(rows); end.to_csv(ROOT/'tables/training_final_metrics.csv',index=False)
for metric,label,folder in [('mean_return','Last logged mean return','training'),('mean_episode_length','Last logged episode length','stability'),('policy_entropy','Last logged policy entropy','exploration_exploitation'),('action_std','Last logged action standard deviation','exploration_exploitation')]:
    fig,ax=plt.subplots(figsize=(6.5,3.8)); bars=ax.bar(end.model,end[metric],color=[colors[n] for n in end.model]); ax.bar_label(bars,fmt='%.3g',padding=3,fontsize=8); ax.set(title=label,xlabel='Configuration',ylabel=label); styled(ax); save(fig,f'figures/{folder}/final_{metric}.png')
print('figures',len(list((ROOT/'figures').rglob('*.png'))),'eval_rows',len(E))
