# Project Analysis — Existing Sit-to-Stand / Squat RL Project vs. Verified XML & Codebase

This document records the verified technical inspection of the uploaded Sit-to-Stand / Squatting RL project (`MS-Human-700-main.zip`), the MuJoCo bindings (`mujoco-3.13.0.dist-info.zip` / installed `mujoco 4.0.1`), the Sit-to-Stand Evaluation Report (`Project_Evaluation_and_Results_Report.md` / PDF), and the RL presentation (`RAE23010_RL_Mini_Project.pptx`). All numbers below were directly verified from the actual XML files, Python source code, and runtime `MjModel` inspection (`logs/model_inspection.json`).

---

## 1. Environment & Runtime Verification (Phase 0)

| Component | Verified Value |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python Version | `3.12.4` (dedicated virtual environment `.venv`) |
| CPU Hardware | 12 logical cores, `15.7 GB` RAM |
| GPU / CUDA Status | Physical GPU: NVIDIA GeForce GTX 1650 (4 GB VRAM, Driver `581.83`); PyTorch installed in `.venv` is `2.15.0+cpu` (`torch.cuda.is_available() == False`), matching the original project's CPU execution (`device="cpu"`). |
| MuJoCo Version | `4.0.1` (`mujoco`, `mujoco-core`, `mujoco-studio`); uploaded dist-info archive was `mujoco-3.13.0.dist-info` |
| RL / Sim Packages | `gymnasium==1.4.0`, `numpy==2.5.5`, `scipy==1.18.1`, `stable-baselines3==2.9.2`, `tensorboard==2.21.0`, `matplotlib==3.11.2`, `pandas==3.1.1`, `imageio==2.38.2`, `imageio-ffmpeg==0.8.2`, `opencv-python==5.1.0.95`, `reportlab==5.1.2`, `PyYAML==6.0.4` |
| Offscreen Rendering Fix | Original XMLs specify `<quality shadowsize="8192" offsamples="24" />`. On Windows offscreen OpenGL contexts, 24× MSAA / 8192 shadow map triggers `mujoco.FatalError: Shadow framebuffer is not complete, error 0x8cd6`. Clamping `model.vis.quality.shadowsize <= 2048` and `model.vis.quality.offsamples <= 4` before instantiating `mujoco.Renderer` resolves this cleanly with identical visual fidelity. |

---

## 2. Verified MuJoCo XML Models

Five MuJoCo XML configurations exist in the uploaded `MS-Human-700-main` directory:

| XML File | `nq` | `nv` | `nu` (Actuators) | `na` (Activation States) | `nbody` | `neq` (Equality Constraints) | `nsensor` | `timestep` | Single-Thread FPS | Purpose in Squat Project |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `MS-Human-700-WeldedFeet.xml` | 36 | 36 | 100 | 100 | 81 | 28 | 0 | `0.002 s` | ~9,968 | Phase 1 squat training (legs-only actuators, welded heels, locked pelvis/hip/subtalar) |
| `MS-Human-700-Phase2.xml` | 36 | 36 | 578 | 578 | 81 | 28 | 0 | `0.002 s` | ~4,302 | Phase 2 squat model (adds 478 torso tendons/muscles; retains all 28 squat welds/locks) |
| `MS-Human-700-TrainUnlockedTilt.xml` | 36 | 36 | 578 | 578 | 81 | 27 | 0 | `0.002 s` | ~4,192 | Unlocked `pelvis_tilt` with passive spring-damper (`stiffness=40..80`, `damping=10..15`) |
| `MS-Human-700-Locomotion.xml` | 36 | 36 | 100 | 100 | 81 | 16 | 0 | `0.002 s` | ~9,156 | Official MS-Human-700 locomotion base (legs-only actuators, only 16 knee/patella constraints) |
| `MS-Human-700.xml` | 85 | 85 | 700 | 700 | 81 | 42 | 0 | `0.002 s` | ~2,200 | Full 700-muscle whole-body model including upper-limb joints/muscles |

### Key Kinematic & Coordinate System Findings

1. **Pelvis Orientation & Axis Mapping (`MS-Human-700-Phase2.xml` / `Locomotion.xml`)**:
   - Root body `pelvis` (`body_id = 1`) is initialized at `pos="0 0 0.975"` (`0.95` in `Locomotion.xml`) with `quat="0.707107 0.707107 0 0"` (+90° rotation about world X-axis).
   - Because of this +90° X-rotation in `pelvis` local coordinates:
     - `pelvis_tx` (`qpos[2]`, local axis `1 0 0`) moves along **world +X (forward)**.
     - `pelvis_ty` (`qpos[1]`, local axis `0 1 0`) moves along **world +Z (vertical height)**.
     - `pelvis_tz` (`qpos[0]`, local axis `0 0 1`) moves along **world -Y (lateral)**.
     - `pelvis_tilt` (`qpos[3]`, axis `0 0 1`) is **sagittal pitch**; `pelvis_list` (`qpos[4]`, axis `1 0 0`) is **coronal roll**; `pelvis_rotation` (`qpos[5]`, axis `0 1 0`) is **transverse yaw**.
2. **Degrees of Freedom (`nq = 36, nv = 36`)**:
   - **Pelvis (6 DoFs)**: `pelvis_tz`, `pelvis_ty`, `pelvis_tx`, `pelvis_tilt`, `pelvis_list`, `pelvis_rotation` (all `limited="false"`).
   - **Right Leg (15 joints, indices 6..20)**: `hip_flexion_r` (`[-0.52, 2.0]`), `hip_adduction_r` (`[-0.85, 0.5]`), `hip_rotation_r` (`[-0.65, 0.65]`), 3 knee translations + `knee_angle_r` (`[0.0, 2.4]`) + 2 knee secondary rotations (constrained to `knee_angle_r` via 5 polynomial `<equality>` constraints), `ankle_angle_r` (`[-0.68, 0.52]`), `subtalar_angle_r` (`[-0.34, 0.34]`), `mtp_angle_r` (`[-0.5, 0.5]`), and 3 patellar `beta` joints (constrained via 3 polynomial constraints).
   - **Left Leg (15 joints, indices 21..35)**: Symmetric `*_l` joints.
   - **Torso Bodies (`Body_Torso_Simple.xml`)**: 45 bodies (`sacrum`, `Abdomen`, `lumbar5..1`, `thoracic12..1`, `head_neck`, `sternum`, clavicles/scapulae/humerus/ulna/radius/hand, ribs 1–12 R/L) with **0 moving joints** (`Body_Torso_Simple.xml` rigidly mounts the upper body onto `pelvis`).
3. **Actuators (`nu = 578` in Phase 2 vs `nu = 100` in Locomotion)**:
   - All actuators are `<general class="muscle">` Hill-type muscle-tendon actuators with `ctrllimited="true"` and `ctrlrange="[0.0, 1.0]"`.
   - `Muscle_Leg_r.xml`: 50 muscles; `Muscle_Leg_l.xml`: 50 muscles; `Muscle_Torso.xml`: 478 muscles.
   - All 578 actuators have `na = 578` internal activation states stored in `mjData.act`.
4. **Sensors (`nsensor = 0`)**:
   - None of the XMLs define `<sensor>` elements. Foot contact forces and body states must be read directly from `mjData.contact` (`mj_contactForce`), `mjData.xpos`, `mjData.xquat`, `mjData.cvel`, `mjData.qpos`, `mjData.qvel`, and `mjData.act`.
5. **Contact Geometries (`19` active contact geoms in Lowerbody)**:
   - `floor` (plane on `world`)
   - Right foot: `calcn_skin_1_r`, `calcn_skin_2_r`, `calcn_skin_3_r` (on `calcn_r`); `toes_skin_1_r`, `toes_skin_2_r` (on `toes_r`)
   - Left foot: `calcn_skin_1_l`, `calcn_skin_2_l`, `calcn_skin_3_l` (on `calcn_l`); `toes_skin_1_l`, `toes_skin_2_l` (on `toes_l`)
   - Non-foot collision geoms (fall/ground-strike indicators): `r_pelvis`, `l_pelvis`, `femur_skin_r`, `tibia_skin_r`, `femur_skin_l`, `tibia_skin_l`, `sacrum`, `skull`.
   - `Contact_Lowerbody.xml` excludes self-collision between adjacent limb segments (`pelvis-femur`, `femur-tibia`, `femur-patella`, `tibia-calcn`, `tibia-patella`).
6. **Camera (`record_camera`)**:
   - Defined inside `<body name="pelvis">` as `<camera name="record_camera" pos="2 0.35 2" quat="0.920545 -0.0637322 0.384144 0.0311081" mode="track" />`. Because `mode="track"`, it automatically follows the pelvis during forward locomotion while maintaining the exact reference camera angle.

---

## 3. Existing Squat RL Implementation Details

From `ms_human_squat_env.py`, `train_squat.py`, `train_unlocked_tilt.py`, `finetune_upright.py`, and `render_phase2_video.py`:

- **Observation Space**: `obs_dim = nq + nv + 8 = 36 + 36 + 8 = 80` (`qpos`, `qvel`, plus 8 squat guidance scalars: `target_knee, target_hip, target_ankle, target_h, height_error, sin(phase), cos(phase), current_h`).
- **Action Space**: `Box(-1.0, 1.0, shape=(nu,))`, linearly mapped to muscle excitation `[0.0, 1.0]` via `ctrl = clip((action + 1.0) / 2.0, 0.0, 1.0)`.
- **Simulation Timing**: `timestep = 0.002 s`, `frame_skip = 5` -> control `dt = 0.01 s` (`100 Hz` policy control); `max_episode_steps = 500` (`5.0 s` training), `300` frames rendered at `30 fps`.
- **PPO Implementation & Hyperparameters (`stable_baselines3.PPO`)**:
  - Policy: `MlpPolicy`, `Tanh` activation, `net_arch = dict(pi=[256, 256], vf=[256, 256])`
  - `learning_rate = 3e-4`, `n_steps = 1024`, `batch_size = 256`, `n_epochs = 10`, `gamma = 0.99`, `gae_lambda = 0.95`, `clip_range = 0.2`, `ent_coef = 0.001` (`0.005` in `train_unlocked_tilt.py`, `0.002` in `finetune_upright.py`), `device = "cpu"`.
  - Vectorization: `SubprocVecEnv` with `8` CPU workers.

---

## 4. Verified Discrepancies Between Evaluation Report / Presentation and Source Code

| Aspect | Reported in Evaluation Report / Presentation | Verified Reality in Code & XML | Resolution for Walking Project |
|---|---|---|---|
| **Actuator Count (Phase 1 vs Phase 2)** | Report describes Phase 2 as training 578 active muscles in 85k steps with entropy annealing | `train_squat.py` trained `ms_human_squat_ppo.zip` on `MS-Human-700-WeldedFeet.xml` (**100** leg muscles, **200k** steps, fixed `ent_coef=0.001`). `render_phase2_video.py` loaded `MS-Human-700-Phase2.xml` (578 muscles) and padded the 478 torso muscles with `-1.0` (`ctrl=0.0`). Meanwhile, `train_unlocked_tilt.py` and `finetune_upright.py` trained directly on all **578** muscles. | Walking uses `MS-Human-700-Walking.xml` derived from `MS-Human-700-Phase2.xml` (`nu = 578`, exact visual match) with squat welds/locks removed, and trains all `578` muscles directly (plus optional `legs_only` mask or config toggle if needed). |
| **Observation Dimension** | Report states $s \in \mathbb{R}^{114}$ in Sections 1 & 4; older squat scripts use `80` | `MSHumanSquatEnv` and `TightUprightEnv` both compute `nq + nv + 8 = 36 + 36 + 8 = 80`. Neither uses `114`. | Walking environment constructs observations modularly from verified model indices and computes `obs_dim` dynamically (zero hardcoded dimensions). |
| **Action Interface (PPTX vs XML)** | `RAE23010_RL_Mini_Project.pptx` Slide 7 sketches joint-target PD torque control (`q_target -> PD -> tau`) | `MS-Human-700` XMLs have **no torque/position actuators**; all actuators are Hill-type `<general class="muscle">` with `ctrlrange=[0, 1]`. | Walking policy outputs continuous normalized actions in `[-1, 1]^{578}` mapped to `[0, 1]^{578}` muscle excitations, matching the actual MuJoCo actuators. |
| **Pelvis Quaternion Bug in Squat Env** | `ms_human_squat_env.py` line 173 reads `quat = self.data.qpos[3:7]` for `torso_up_z` | `pelvis` uses 6 separate 1-DoF joints (`tz, ty, tx, tilt, list, rotation`), NOT a `freejoint`. Thus `qpos[3:7]` was `[tilt, list, rotation, hip_flexion_r]`, not a quaternion! | Walking environment reads true world body orientation via `data.xquat[pelvis_id]` / `data.xmat[pelvis_id]` and explicit `pelvis_tilt/list/rotation` joint values. |
| **Synthetic vs Logged Graphs** | `plot_part1_graphs.py` & `generate_phase2_graphs.py` generated idealized exponential curves (`1 - exp(-t/tau)`) rather than parsing training logs | Hardcoded synthetic arrays were plotted in the squat report. | Walking project logs every rollout, episode, reward term, and evaluation trial to CSV/JSON/TensorBoard and plots **actual logged data only**. |
| **Squat Constraints Incompatible with Walking** | `MS-Human-700-Phase2.xml` has `weld_calcn_r/l` and 10 pelvis/hip/subtalar locks (`neq = 28`) | Welded feet prevent stepping; locked `pelvis_tz`, `hip_adduction`, `hip_rotation`, `subtalar` prevent gait weight shifting. | `MS-Human-700-Walking.xml` removes all 12 squat-only welds/locks, retains all 16 anatomical knee/patella constraints (`Equality_Lowerbody.xml`), extends `floor` to `100m x 10m`, and sets realistic ground contact friction. |
