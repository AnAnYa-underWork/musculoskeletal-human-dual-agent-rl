# Musculoskeletal Human Dual-Agent RL

Deep Reinforcement Learning for full-body musculoskeletal control using the **MS-Human-700 model** in **MuJoCo**.

This repository brings together multiple musculoskeletal-control workstreams, including autonomous bipedal walking, trajectory-based walking, dynamic squatting, and exploratory human–exoskeleton co-adaptation.

> **Note:** Each project module may have its own dependencies, environment configuration, training scripts, checkpoints, and evaluation procedures. Refer to the documentation inside the relevant module before running experiments.

## Repository Structure

```text
musculoskeletal-human-dual-agent-rl/
│
├── Squatting/
│   └── Dynamic squatting and sit-to-stand experiments
│
├── Trajectory-Walking/
│   └── Trajectory-based walking control
│
├── velocity_commanded_walking_BACKUP/
│   └── Velocity-commanded walking using PPO
│
├── .gitignore
├── LICENSE
└── README.md
```

## Project Overview

The primary objective of this repository is to investigate reinforcement learning approaches for controlling high-dimensional musculoskeletal systems in simulation.

The project explores:

- Learning locomotion and whole-body movement policies.
- Controlling muscle-actuated musculoskeletal models.
- Tracking desired walking trajectories and velocity commands.
- Training and evaluating reinforcement learning agents in MuJoCo.
- Exploring coordination between human and assistive/exoskeleton control policies.

## 1. Velocity-Commanded Walking

This module focuses on developing a reinforcement learning controller capable of generating walking behaviour based on a desired forward velocity.

**Core implementation:**
- Model: MS-Human-700 musculoskeletal model.
- Simulator: MuJoCo.
- Algorithm: Proximal Policy Optimization (PPO).
- Architecture: Single-agent actor–critic.
- Observation space: 679 dimensions.
- Action space: 578 continuous muscle-control outputs.

The reward formulation considers velocity tracking, posture, gait/contact behaviour, stability and control effort.

The project investigates how a learned policy can coordinate muscle actuators while responding to different commanded walking speeds.

Refer to the module's project report and experiment documentation for the complete mathematical formulation, training configurations, evaluation methodology and results.

## 2. Trajectory Walking

The trajectory-walking module investigates reinforcement learning-based control for following desired walking trajectories.

It is maintained separately under:

`Trajectory-Walking/`

Refer to its source code and documentation for the algorithm, model configuration, training procedure and evaluation results.

## 3. Squatting

The squatting module investigates reinforcement learning approaches for dynamic musculoskeletal movements, including squat-related and sit-to-stand tasks.

It is maintained separately under:

`Squatting/`

Refer to its internal documentation for implementation and experiment-specific details.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Development and experiment execution |
| MuJoCo | Physics-based musculoskeletal simulation |
| PyTorch | Neural networks and RL implementation |
| PPO | Continuous-control policy optimisation |
| MS-Human-700 | Musculoskeletal human model |

Exact dependencies may vary between modules. Check the corresponding dependency files before installing packages.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/AnAnYa-underWork/musculoskeletal-human-dual-agent-rl.git
cd musculoskeletal-human-dual-agent-rl
```

### 2. Select a project module

Choose the module you want to run:

- `Squatting/`
- `Trajectory-Walking/`
- `velocity_commanded_walking_BACKUP/`

### 3. Create a Python environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies specified by the selected module's requirements file or setup documentation.

Do not assume that all modules share identical package versions or configurations.

### 4. Run experiments

Follow the training, evaluation and demonstration instructions available inside the selected module.

Review configuration files before starting training, particularly when working with saved checkpoints or experiment outputs.

## Experimental Evaluation

Experiments should be evaluated using clearly documented configurations and reproducible conditions.

Recommended information to record:

- Experiment and configuration name.
- Model and checkpoint.
- Random seed.
- Training steps and environment settings.
- Evaluation conditions and number of trials.
- Performance metrics and success criteria.
- Limitations and observed failure cases.

Results from different modules should only be compared when their evaluation protocols are compatible.

## Repository and Git Guidelines

Reinforcement learning experiments can generate large files, including:

- Python virtual environments.
- Model checkpoints.
- Training logs and TensorBoard files.
- Simulation videos.
- Datasets and compressed archives.
- Temporary caches and generated outputs.

Avoid committing virtual environments, temporary files and unnecessary large artifacts.

A typical `.gitignore` should include:

```gitignore
# Python
__pycache__/
*.py[cod]
*.pyo

# Virtual environments
.venv/
venv/
env/

# IDE files
.idea/
.vscode/

# Operating system
.DS_Store
Thumbs.db

# Logs and experiment outputs
*.log
runs/
logs/
tensorboard/
wandb/

# Temporary files
*.tmp
*.bak
```

Add project-specific exclusions for checkpoints, datasets and videos only after deciding which assets need to be shared.

For large assets that must be version-controlled, consider Git LFS or dedicated artifact storage.

## Contributing

When contributing:

1. Work within the relevant project module.
2. Keep module-specific documentation updated.
3. Record experiment configurations and evaluation conditions.
4. Coordinate before overwriting shared checkpoints or results.
5. Avoid committing unnecessary generated files or credentials.
6. Use descriptive Git commit messages.

## References and Acknowledgements

This repository uses the MS-Human-700 musculoskeletal model and MuJoCo-based simulation workflows.

Please acknowledge and cite the original model, simulator, reinforcement learning algorithms and relevant research publications according to their respective citation and licensing requirements.

Project-specific publications and institutional acknowledgements can be added here when finalised.

## License

This repository includes an Apache-2.0 license.

See the [LICENSE](LICENSE) file for details.

Third-party models, datasets, libraries and other assets may have separate licensing and usage conditions.

## Maintainers

For questions about a specific implementation or experiment, refer to the documentation maintained within its respective project module.
