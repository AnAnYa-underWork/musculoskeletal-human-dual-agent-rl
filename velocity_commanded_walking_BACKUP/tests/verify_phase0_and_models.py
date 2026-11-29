import os
import sys
import json
import time
import platform
import numpy as np
import torch
import gymnasium
import mujoco
import imageio
import psutil

print("=== SYSTEM & PACKAGE VERSIONS ===")
print(f"Python: {sys.version.split()[0]} | OS: {platform.platform()}")
print(f"CPU Cores (logical): {os.cpu_count()} | RAM: {psutil.virtual_memory().total / (1024**3):.1f} GB")
print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | CUDA ver: {torch.version.cuda}")
print(f"MuJoCo: {mujoco.__version__} | Gymnasium: {gymnasium.__version__} | NumPy: {np.__version__}")

# 1. Basic MuJoCo simulation + offscreen MP4 rendering test
basic_xml = """
<mujoco>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" rgba="0.2 0.6 0.9 1"/>
    </body>
  </worldbody>
</mujoco>
"""
m_basic = mujoco.MjModel.from_xml_string(basic_xml)
d_basic = mujoco.MjData(m_basic)
renderer = mujoco.Renderer(m_basic, height=240, width=320)
frames = []
for _ in range(30):
    mujoco.mj_step(m_basic, d_basic)
    renderer.update_scene(d_basic)
    frames.append(renderer.render())
renderer.close()
os.makedirs("results/videos", exist_ok=True)
test_mp4 = "results/videos/_phase0_smoke_render.mp4"
imageio.mimsave(test_mp4, frames, fps=30)
print(f"Basic simulation & MP4 render OK: {test_mp4} ({os.path.getsize(test_mp4)} bytes)")
os.remove(test_mp4)

# 2. Load and inspect all MS-Human-700 XML models
model_dir = os.path.abspath("assets/musculoskeletal_model")
xml_files = [
    "MS-Human-700-WeldedFeet.xml",
    "MS-Human-700-Phase2.xml",
    "MS-Human-700-TrainUnlockedTilt.xml",
    "MS-Human-700-Locomotion.xml",
    "MS-Human-700.xml",
]

report = {}
for xf in xml_files:
    path = os.path.join(model_dir, xf)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    joints = []
    for i in range(m.njnt):
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
        jtype = int(m.jnt_type[i])
        jrange = m.jnt_range[i].tolist()
        jlim = bool(m.jnt_limited[i])
        qadr = int(m.jnt_qposadr[i])
        dadr = int(m.jnt_dofadr[i])
        joints.append({"name": jname, "type": jtype, "limited": jlim, "range": jrange, "qposadr": qadr, "dofadr": dadr})

    bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    geoms_contact = []
    for i in range(m.ngeom):
        if m.geom_contype[i] != 0 or m.geom_conaffinity[i] != 0:
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i])
            geoms_contact.append({"geom": gname, "body": bname, "contype": int(m.geom_contype[i]), "conaffinity": int(m.geom_conaffinity[i]), "friction": m.geom_friction[i].tolist()})

    actuators = []
    for i in range(m.nu):
        aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        actuators.append({"name": aname, "ctrlrange": m.actuator_ctrlrange[i].tolist(), "ctrllimited": bool(m.actuator_ctrllimited[i])})

    sensors = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(m.nsensor)]
    cams = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
    eqs = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, i) for i in range(m.neq)]

    # Benchmark 500 steps
    t0 = time.perf_counter()
    for _ in range(500):
        d.ctrl[:] = 0.05
        mujoco.mj_step(m, d)
    dt_bench = time.perf_counter() - t0
    fps = 500.0 / dt_bench

    # Test rendering MS-Human-700 with record_camera
    if xf in ("MS-Human-700-Phase2.xml", "MS-Human-700-Locomotion.xml"):
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        m.vis.quality.shadowsize = min(int(m.vis.quality.shadowsize), 2048)
        m.vis.quality.offsamples = min(int(m.vis.quality.offsamples), 4)
        r = mujoco.Renderer(m, height=480, width=640)
        cam_arg = "record_camera" if "record_camera" in cams else -1
        r.update_scene(d, camera=cam_arg)
        img = r.render()
        r.close()
        out_png = f"results/graphs/_verify_{xf.replace('.xml','.png')}"
        os.makedirs("results/graphs", exist_ok=True)
        imageio.imwrite(out_png, img)
        print(f"  Rendered {xf} ({img.shape}) -> {out_png}")

    info = {
        "nq": int(m.nq),
        "nv": int(m.nv),
        "nu": int(m.nu),
        "na": int(m.na),
        "nbody": int(m.nbody),
        "njnt": int(m.njnt),
        "ngeom": int(m.ngeom),
        "nsensor": int(m.nsensor),
        "neq": int(m.neq),
        "ntendon": int(m.ntendon),
        "timestep": float(m.opt.timestep),
        "fps_single_thread": round(fps, 1),
        "bodies": bodies,
        "cameras": cams,
        "sensors": sensors,
        "equality_constraints": eqs,
        "contact_geoms": geoms_contact,
        "joints": joints,
        "actuator_count": len(actuators),
        "actuators_sample_first5": actuators[:5],
        "actuators_sample_last5": actuators[-5:],
        "ctrlrange_unique": list({tuple(a["ctrlrange"]) for a in actuators}),
    }
    report[xf] = info
    print(f"[{xf}] nq={m.nq}, nv={m.nv}, nu={m.nu}, na={m.na}, nbody={m.nbody}, neq={m.neq}, nsensor={m.nsensor}, timestep={m.opt.timestep}, single_thread_fps={fps:.1f}")

os.makedirs("logs", exist_ok=True)
with open("logs/model_inspection.json", "w") as f:
    json.dump(report, f, indent=2)
print("Saved detailed inspection to logs/model_inspection.json")
