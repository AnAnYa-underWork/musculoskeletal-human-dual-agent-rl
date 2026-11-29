# Final model details

- Best evaluation-selected checkpoint: `checkpoints/best_stable_walking_model.pt` (source `step_8192.pt`).
- Last persisted training checkpoint: `checkpoints/final_model.pt`, saved at step 24576; the process was stopped before a later checkpoint could be saved.
- Model: `D:\velocity_commanded_walking_BACKUP\assets\musculoskeletal_model\MS-Human-700-Walking.xml`; 36 DoF, 578 muscle actuators.
- Config and seed: `training_config/resolved.yaml`, seed 42.
- The checkpoint loads successfully with the existing `PPOAgent.load`; it is not a stable walking policy.

Reproduce a MuJoCo demonstration from the project root:

```python
import yaml
from video.render_trial import render_walking_trial
with open("FINAL_STABLE_WALKING/training_config/resolved.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)
config["environment"]["capture_training_failure"] = False
render_walking_trial(
    config, "FINAL_STABLE_WALKING/videos/reproduced.mp4",
    checkpoint_path="FINAL_STABLE_WALKING/checkpoints/best_stable_walking_model.pt",
    command_velocity=0.2, max_steps=120, seed=42, policy_mode="trained",
)
```
