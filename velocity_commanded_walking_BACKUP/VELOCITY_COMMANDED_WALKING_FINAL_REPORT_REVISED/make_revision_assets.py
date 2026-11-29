from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R=Path(__file__).parent
OUT=R/'figures'/'revision'
OUT.mkdir(parents=True,exist_ok=True)

def diagram(name, title, boxes, arrows):
    fig,ax=plt.subplots(figsize=(10,5.2)); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
    ax.set_title(title,fontsize=15,weight='bold',pad=14)
    centers={}
    for label,x,y,w,h in boxes:
        p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.12',fc='#eaf1f8',ec='#305777',lw=1.4)
        ax.add_patch(p); ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9,wrap=True)
        centers[label]=(x+w/2,y+h/2)
    for a,b in arrows:
        x1,y1=centers[a]; x2,y2=centers[b]
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,color='#55738c',lw=1.2,connectionstyle='arc3,rad=0.0'))
    fig.tight_layout(); fig.savefig(OUT/name,dpi=170,bbox_inches='tight'); plt.close(fig)

diagram('system_architecture.png','Project system architecture',[
 ('Velocity command\n(2 values)',.2,4.2,1.6,1),('Observation builder\n679 values',2.2,4.2,1.8,1),('PPO actor–critic\nMLP policy + value',4.5,4.2,2,1),('578 muscle controls\nclip + smooth + map',7.1,4.2,2.5,1),
 ('MS-Human-700-Walking.xml\nMuJoCo dynamics/contact',6.8,1.7,2.8,1),('Reward + termination\nlogs / checkpoints',2.8,1.7,2.7,1)],
 [('Velocity command\n(2 values)','Observation builder\n679 values'),('Observation builder\n679 values','PPO actor–critic\nMLP policy + value'),('PPO actor–critic\nMLP policy + value','578 muscle controls\nclip + smooth + map'),('578 muscle controls\nclip + smooth + map','MS-Human-700-Walking.xml\nMuJoCo dynamics/contact'),('MS-Human-700-Walking.xml\nMuJoCo dynamics/contact','Reward + termination\nlogs / checkpoints'),('Reward + termination\nlogs / checkpoints','Observation builder\n679 values')])
diagram('mdp_interaction.png','MDP interaction at each control step',[
 ('State sₜ\nkinematics, contacts, muscle state, command',.3,3.8,2.5,1.2),('Policy πθ(a|s)\n578-D Gaussian',3.7,3.8,2.2,1.2),('Action aₜ\nnormalized → actuator range',7,3.8,2.5,1.2),('MuJoCo transition\n5 physics steps',7,1.2,2.5,1.2),('Reward rₜ + done\nfall reason / episode end',3.7,1.2,2.2,1.2)],
 [('State sₜ\nkinematics, contacts, muscle state, command','Policy πθ(a|s)\n578-D Gaussian'),('Policy πθ(a|s)\n578-D Gaussian','Action aₜ\nnormalized → actuator range'),('Action aₜ\nnormalized → actuator range','MuJoCo transition\n5 physics steps'),('MuJoCo transition\n5 physics steps','Reward rₜ + done\nfall reason / episode end'),('Reward rₜ + done\nfall reason / episode end','State sₜ\nkinematics, contacts, muscle state, command')])
diagram('actor_critic.png','PPO actor–critic used by the project',[
 ('Observation\n679-D normalized',.2,3.7,1.8,1),('Actor MLP\n2 × 256, tanh',2.8,4.3,2,1),('μθ(s)\n578-D',5.8,4.6,1.5,.8),('Learnable log σ\n578-D, clamp [−4,1]',5.5,3.2,2.1,.9),('Normal distribution\ntraining sample / eval mean',8,3.7,1.8,1),('Critic MLP\n2 × 256, tanh',2.8,1.4,2,1),('Vφ(s)\nscalar',5.8,1.4,1.5,.8)],
 [('Observation\n679-D normalized','Actor MLP\n2 × 256, tanh'),('Observation\n679-D normalized','Critic MLP\n2 × 256, tanh'),('Actor MLP\n2 × 256, tanh','μθ(s)\n578-D'),('Learnable log σ\n578-D, clamp [−4,1]','Normal distribution\ntraining sample / eval mean'),('μθ(s)\n578-D','Normal distribution\ntraining sample / eval mean')])
diagram('training_pipeline.png','Training pipeline',[
 ('Reset vectorized\nenvironments',.2,3.5,1.8,1),('Collect 256-step\nrollouts',2.6,3.5,1.8,1),('GAE + return\ntargets',5,3.5,1.8,1),('PPO minibatches\nclipping + entropy',7.4,3.5,2.2,1),('Log metrics + save\nperiodic checkpoint',5,1,2.4,1),('Limited evaluation\ncheckpoint selection',1.8,1,2.4,1)],
 [('Reset vectorized\nenvironments','Collect 256-step\nrollouts'),('Collect 256-step\nrollouts','GAE + return\ntargets'),('GAE + return\ntargets','PPO minibatches\nclipping + entropy'),('PPO minibatches\nclipping + entropy','Log metrics + save\nperiodic checkpoint'),('Log metrics + save\nperiodic checkpoint','Limited evaluation\ncheckpoint selection'),('Limited evaluation\ncheckpoint selection','Reset vectorized\nenvironments')])
diagram('evaluation_pipeline.png','Independent evaluation pipeline',[
 ('Load selected\ncheckpoint',.3,3.7,2,1),('Set command +\nseeded reset',3,3.7,2,1),('Deterministic mean\naction execution',5.8,3.7,2,1),('Record trajectory,\ntermination + video',7.8,1.3,2,1),('Aggregate success,\nduration, velocity, fall',3.2,1.3,3,1)],
 [('Load selected\ncheckpoint','Set command +\nseeded reset'),('Set command +\nseeded reset','Deterministic mean\naction execution'),('Deterministic mean\naction execution','Record trajectory,\ntermination + video'),('Record trajectory,\ntermination + video','Aggregate success,\nduration, velocity, fall'),('Aggregate success,\nduration, velocity, fall','Set command +\nseeded reset')])
diagram('mujoco_control_flow.png','MuJoCo muscle-control flow',[
 ('Policy output\na ∈ [−1,1]⁵⁷⁸',.2,3.5,2,1),('Control-range map\nctrl_low + scale(a)',2.7,3.5,2.2,1),('Action smoothing\nα = 0.25',5.4,3.5,1.9,1),('Clip to ctrlrange\n578 actuators',7.8,3.5,2,1),('MuJoCo step × 5\ncontacts + muscle dynamics',5.4,1,2.6,1),('New observation +\nreward / termination',1.7,1,2.5,1)],
 [('Policy output\na ∈ [−1,1]⁵⁷⁸','Control-range map\nctrl_low + scale(a)'),('Control-range map\nctrl_low + scale(a)','Action smoothing\nα = 0.25'),('Action smoothing\nα = 0.25','Clip to ctrlrange\n578 actuators'),('Clip to ctrlrange\n578 actuators','MuJoCo step × 5\ncontacts + muscle dynamics'),('MuJoCo step × 5\ncontacts + muscle dynamics','New observation +\nreward / termination'),('New observation +\nreward / termination','Policy output\na ∈ [−1,1]⁵⁷⁸')])

# Training evidence: four panels share the same actual source CSVs as the original report.
models={'Baseline':'baseline','Experiment A':'experiment_A','Experiment B':'experiment_B','Final attempt':'final_stable_model'}
colors={'Baseline':'#1f77b4','Experiment A':'#ff7f0e','Experiment B':'#2ca02c','Final attempt':'#9467bd'}
logs={}
for label,key in models.items():
    src=(R.parent/'FINAL_STABLE_WALKING'/'logs'/'training_metrics.csv' if key=='final_stable_model' else R.parent/'FINAL_ASSESSMENT_COMPLETE'/'original_experiments'/key/'logs'/'training_metrics.csv')
    d=pd.read_csv(src); logs[label]=d
fig,axs=plt.subplots(2,2,figsize=(11,7))
for label,d in logs.items():
    for ax,col in zip(axs.flat,['entropy','action_std','mean_episode_reward','mean_episode_length']):
        if col in d: ax.plot(d.global_steps,d[col],label=label,color=colors[label],lw=1.3)
for ax,title,y in zip(axs.flat,['Policy entropy','Action standard deviation','Episode reward','Episode length'],['Logged entropy','Mean action std','Mean return','Steps']):
    ax.set_title(title); ax.set_xlabel('Environment steps'); ax.set_ylabel(y); ax.grid(alpha=.2)
axs[0,0].legend(fontsize=7,ncol=2)
fig.suptitle('Exploration measures alongside learning and survival'); fig.tight_layout(); fig.savefig(OUT/'exploration_learning_context.png',dpi=180,bbox_inches='tight'); plt.close(fig)

summary=pd.read_csv(R/'tables'/'training_final_metrics.csv')
cfg={'Baseline':(.01,-.5),'Experiment A':(.01,-.5),'Experiment B':(.001,-.5),'Final attempt':(.001,-.8)}
summary['entropy_coefficient']=summary.model.map(lambda x:cfg[x][0])
summary['initial_log_std']=summary.model.map(lambda x:cfg[x][1])
summary['initial_action_std']=summary.initial_log_std.map(lambda x:__import__('math').exp(x))
summary.to_csv(R/'tables'/'exploration_comparison.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(9,4))
for ax,y,title in zip(axs,['policy_entropy','action_std'],['Entropy coefficient vs. final policy entropy','Entropy coefficient vs. final action spread']):
    for _,r in summary.iterrows(): ax.scatter(r.entropy_coefficient,r[y],s=55,label=r.model,color=colors[r.model])
    ax.set_xscale('log'); ax.set_xlabel('Entropy coefficient'); ax.set_ylabel('Final logged '+('entropy' if y=='policy_entropy' else 'mean action std')); ax.set_title(title); ax.grid(alpha=.2)
axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT/'entropy_coefficient_outcomes.png',dpi=180,bbox_inches='tight'); plt.close(fig)
print('revision figures created')
