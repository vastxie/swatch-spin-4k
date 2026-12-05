"""Render all 670 frames of our museum bisque-porcelain sculptural white mannequin ('精致白模') in Blender 5.2.2 LTS
driven 1:1 by person_blueprint.json (exact yaw_deg(f) with true 3D sub-frame rotational motion blur!).
Also outputs Shader AOV 'ZoneMask' (R=Top, G=Shorts, B=Shoes) in the SAME single pass for zero-cost Pantone Track-Matte demo!

Usage:
  blender --background --python render_mannequin_670_blender.py -- --start 0 --end 669
"""
import os
import sys
import json
import math
import time
import bpy

# Parse CLI args after '--'
argv = sys.argv
extra = argv[argv.index("--") + 1:] if "--" in argv else []
start_f = 0
end_f = 669
res_x = 1024
res_y = 2560
samples = 20
for i in range(0, len(extra), 2):
    if extra[i] == "--start": start_f = int(extra[i + 1])
    elif extra[i] == "--end": end_f = int(extra[i + 1])
    elif extra[i] == "--rx": res_x = int(extra[i + 1])
    elif extra[i] == "--ry": res_y = int(extra[i + 1])
    elif extra[i] == "--samples": samples = int(extra[i + 1])

BLEND_PATH = "./mannequin/sculptural_mannequin_v2.blend"
BP_PATH = "./person_blueprint.json"
OUT_BEAUTY = "./mannequin/frames_beauty"
OUT_ZONE = "./mannequin/frames_zone"
os.makedirs(OUT_BEAUTY, exist_ok=True)
os.makedirs(OUT_ZONE, exist_ok=True)

with open(BP_PATH) as f:
    pbp = json.load(f)
yaw_list = pbp["yaw_deg_per_frame"]
N = len(yaw_list)
end_f = min(end_f, N - 1)

bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"

# Clean zero-speckle museum porcelain lighting & shadow settings
for o in bpy.data.objects:
    if o.type == "LIGHT":
        # Keep soft clean shadow ONLY on KeyMain (crisp sculptural shadows, zero multi-light dither!)
        o.data.use_shadow = (o.name == "KeyMain")
        if o.name == "KeyMain":
            o.data.energy = 195.0
            o.data.size = 1.6
        elif o.name == "FillCool":
            o.data.energy = 55.0
        elif o.name == "RimEdgeR":
            o.data.energy = 155.0

if hasattr(scene.eevee, "use_raytracing"):
    scene.eevee.use_raytracing = False
if hasattr(scene.eevee, "use_shadow_jitter_viewport"):
    scene.eevee.use_shadow_jitter_viewport = False
if hasattr(scene.eevee, "shadow_resolution_scale"):
    scene.eevee.shadow_resolution_scale = 2.0
scene.eevee.taa_render_samples = samples

# Add Shader AOV 'ZoneMask' directly inside Mat_SeamlessPorcelain so it renders in the EXACT same pass!
vl = scene.view_layers[0]
aov = None
for a in vl.aovs:
    if a.name == "ZoneMask":
        aov = a
        break
if aov is None:
    aov = vl.aovs.add()
    aov.name = "ZoneMask"
    aov.type = "COLOR"

mat = bpy.data.materials["Mat_SeamlessPorcelain"]
nt = mat.node_tree
# Re-link the 3 existing zone mask sockets (m_top, m_shorts, m_shoes) into an OutputAOV node!
# Actually even cleaner & 100% deterministic: find the 3 Mix nodes for top/shorts/shoes or add tiny clean Zone AOV nodes directly!
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
abs_x = nt.nodes.new("ShaderNodeMath"); abs_x.operation = "ABSOLUTE"
nt.links.new(sep.outputs["X"], abs_x.inputs[0])

def ss_node(sock, edge, w, inv=False):
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHERSTEP"; mr.clamp = True
    mr.inputs["From Min"].default_value = edge - w
    mr.inputs["From Max"].default_value = edge + w
    mr.inputs["To Min"].default_value = 1.0 if inv else 0.0
    mr.inputs["To Max"].default_value = 0.0 if inv else 1.0
    nt.links.new(sock, mr.inputs["Value"])
    return mr.outputs["Result"]

def mul_s(a, b):
    m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"
    nt.links.new(a, m.inputs[0]); nt.links.new(b, m.inputs[1])
    return m.outputs["Value"]

z_shoes  = ss_node(sep.outputs["Z"], 0.135, 0.004, inv=True)
z_shorts = mul_s(mul_s(ss_node(sep.outputs["Z"], 0.765, 0.004, False), ss_node(sep.outputs["Z"], 0.992, 0.004, True)), ss_node(abs_x.outputs["Value"], 0.192, 0.006, True))
z_top    = mul_s(mul_s(ss_node(sep.outputs["Z"], 0.992, 0.004, False), ss_node(sep.outputs["Z"], 1.315, 0.004, True)), ss_node(abs_x.outputs["Value"], 0.156, 0.006, True))

comb_aov = nt.nodes.new("ShaderNodeCombineColor")
nt.links.new(z_top, comb_aov.inputs["Red"])
nt.links.new(z_shorts, comb_aov.inputs["Green"])
nt.links.new(z_shoes, comb_aov.inputs["Blue"])
aov_out = nt.nodes.new("ShaderNodeOutputAOV")
aov_out.aov_name = "ZoneMask"
nt.links.new(comb_aov.outputs["Color"], aov_out.inputs["Color"])

# Keyframe TurntablePivot.rotation_euler.z for ALL 670 frames so Blender's TRUE 3D Motion Blur sees exact sub-frame velocity!
pivot = bpy.data.objects["TurntablePivot"]
pivot.rotation_mode = "XYZ"
scene.frame_start = 0
scene.frame_end = N - 1

for fi in range(N):
    pivot.rotation_euler = (0.0, 0.0, math.radians(yaw_list[fi]))
    pivot.keyframe_insert(data_path="rotation_euler", index=2, frame=fi)

# Set linear interpolation between adjacent 60fps frames (already smooth C² spline!)
if pivot.animation_data and pivot.animation_data.action:
    act = pivot.animation_data.action
    # Blender 5.x layered actions or legacy fcurves
    fcurves = getattr(act, "fcurves", None)
    if fcurves:
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

# Enable TRUE 3D EEVEE Motion Blur (matches the reference video's silky fast-spin blur at 15-18°/f!)
scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.55
if hasattr(scene.eevee, "motion_blur_steps"):
    scene.eevee.motion_blur_steps = 6
if hasattr(scene.eevee, "motion_blur_position"):
    scene.eevee.motion_blur_position = "CENTER"

# Render settings
scene.render.resolution_x = res_x
scene.render.resolution_y = res_y
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.compression = 15  # super fast PNG write!

# Wire Compositor to save ZoneMask AOV alongside Beauty in ONE single pass!
# Check Blender 5.2 compositor API cleanly:
use_comp_aov = False
try:
    scene.use_nodes = True
    ct = getattr(scene, "node_tree", None) or getattr(scene, "compositing_node_group", None)
    if ct is not None:
        ct.nodes.clear()
        rl = ct.nodes.new("CompositorNodeRLayers")
        comp = ct.nodes.new("CompositorNodeComposite")
        ct.links.new(rl.outputs["Image"], comp.inputs["Image"])
        if "ZoneMask" in rl.outputs:
            fo = ct.nodes.new("CompositorNodeOutputFile")
            fo.base_path = OUT_ZONE
            fo.format.file_format = "PNG"
            fo.format.color_mode = "RGB"
            fo.format.compression = 15
            fo.file_slots[0].path = "z_"
            ct.links.new(rl.outputs["ZoneMask"], fo.inputs[0])
            use_comp_aov = True
except Exception as e:
    print("Compositor AOV skipped (will still render crisp Beauty RGBA):", e)

print(f"Rendering frames {start_f}..{end_f} at {res_x}x{res_y} (samples={samples}, 3D_motion_blur=True, aov={use_comp_aov})...")
t0 = time.time()
count = 0
for fi in range(start_f, end_f + 1):
    scene.frame_set(fi)
    scene.render.filepath = os.path.join(OUT_BEAUTY, f"m_{fi:04d}.png")
    bpy.ops.render.render(write_still=True)
    count += 1
    if count % 50 == 0 or fi == end_f:
        dt = time.time() - t0
        print(f"  Rendered {count}/{end_f - start_f + 1} frames (f{fi:03d}, {dt:.1f}s, {count/dt:.2f} fps)", flush=True)
print(f"Finished {count} frames in {time.time() - t0:.1f}s!")
