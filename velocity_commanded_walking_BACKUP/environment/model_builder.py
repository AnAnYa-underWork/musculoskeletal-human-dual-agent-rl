"""Builds and verifies the MS-Human-700-Walking.xml model from Phase 2 assets."""

import os
import xml.etree.ElementTree as ET
import mujoco


def build_walking_xml(
    model_dir: str = "assets/musculoskeletal_model",
    source_xml: str = "MS-Human-700-Phase2.xml",
    target_xml: str = "MS-Human-700-Walking.xml",
    floor_half_x: float = 100.0,
    floor_half_y: float = 5.0,
    floor_friction: str = "1.2 0.05 0.01",
    pelvis_init_z: float = 0.96,
) -> str:
    """Create MS-Human-700-Walking.xml from Phase 2 XML with squat locks removed."""
    src_path = os.path.join(model_dir, source_xml)
    dst_path = os.path.join(model_dir, target_xml)
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Source XML not found: {src_path}")

    with open(src_path, "r", encoding="utf-8") as f:
        xml_text = f.read()

    # Remove the squat-only <equality> block (heel welds + pelvis/hip/subtalar locks)
    # while keeping <include file="Equality/Equality_Lowerbody.xml" /> intact.
    eq_start = xml_text.find("<equality>")
    eq_end = xml_text.find("</equality>")
    if eq_start != -1 and eq_end != -1:
        xml_text = xml_text[:eq_start] + xml_text[eq_end + len("</equality>") :]

    # Update floor plane size & friction while preserving grid_vis material
    old_floor = '<geom name="floor" size="10 1 0.1" type="plane" material="grid_vis" />'
    new_floor = (
        f'<geom name="floor" size="{floor_half_x} {floor_half_y} 0.1" '
        f'type="plane" material="grid_vis" friction="{floor_friction}" condim="3" />'
    )
    if old_floor in xml_text:
        xml_text = xml_text.replace(old_floor, new_floor)

    # Set initial pelvis height (0.96m clears ground slightly so feet settle cleanly)
    xml_text = xml_text.replace(
        '<body name="pelvis" pos="0 0 0.975"',
        f'<body name="pelvis" pos="0 0 {pelvis_init_z}"',
    )

    # Expand pelvis_tx metadata range
    xml_text = xml_text.replace(
        'name="pelvis_tx" pos="0 0 0" axis="1 0 0" type="slide" limited="false" range="-5 5"',
        'name="pelvis_tx" pos="0 0 0" axis="1 0 0" type="slide" limited="false" range="-100 100"',
    )

    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(xml_text)

    return os.path.abspath(dst_path)


def prepare_model_for_render(model: mujoco.MjModel, max_shadow: int = 2048, max_offsamples: int = 4) -> None:
    """Clamp offscreen framebuffer settings so MuJoCo rendering succeeds across GPUs/Windows."""
    model.vis.quality.shadowsize = min(int(model.vis.quality.shadowsize), max_shadow)
    model.vis.quality.offsamples = min(int(model.vis.quality.offsamples), max_offsamples)


if __name__ == "__main__":
    out_xml = build_walking_xml()
    m = mujoco.MjModel.from_xml_path(out_xml)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print(f"Walking XML built: {out_xml}")
    print(f"  nq={m.nq}, nv={m.nv}, nu={m.nu}, na={m.na}, neq={m.neq}, nbody={m.nbody}")
    print(f"  pelvis_z={d.xpos[m.body('pelvis').id, 2]:.4f}, calcn_r_z={d.xpos[m.body('calcn_r').id, 2]:.4f}, toes_r_z={d.xpos[m.body('toes_r').id, 2]:.4f}")
    for _ in range(100):
        d.ctrl[:] = 0.05
        mujoco.mj_step(m, d)
    print(f"  After 0.2s (100 steps): ncon={d.ncon}, pelvis_z={d.xpos[m.body('pelvis').id, 2]:.4f}")
    for c in range(d.ncon):
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[c].geom1)
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[c].geom2)
        print(f"    contact[{c}]: {g1} <-> {g2}")
