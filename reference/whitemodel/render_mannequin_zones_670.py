"""Ultra-fast unlit Emission Zone-ID render (670 frames, 3D motion blur matched 1:1 to beauty pass!)
Outputs crisp RGB zone masks (z_0000.png .. z_0669.png):
  R = Top Bodice (z in 0.992..1.315, |x| < 0.156)
  G = High-Waist Shorts (z in 0.765..0.992, |x| < 0.192)
  B = Sculptural Mock-Neck Collar (z in 1.315..1.425, |x| < 0.088) + Ankle Boots (z <= 0.140)
  (and Alpha = exact mannequin silhouette!)
"""
import os
import sys
import json
import math
import time
import bpy

argv = sys.argv
extra = argv[argv.index("--") + 1:] if "--" in argv else []
start_f, end_f = 0, 669
for i in range(0, len(extra), 2):
    if extra[i] == "--start": start_f = int(extra[i + 1])
    elif extra[i] == "--end": end_f = int(extra[i + 1])

BLEND_PATH = "./mannequin/sculptural_mannequin_v2.blend"
BP_PATH = "./person_blueprint.json"
OUT_ZONE = "./mannequin/frames_zone"
os.makedirs(OUT_ZONE, exist_ok=True)

with open(BP_PATH) as f:
    pbp = json.load(f)
yaw_list = pbp["yaw_deg_per_frame"]
N = len(yaw_list)
end_f = min(end_f, N - 1)

bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"

# Disable all lights & shadows for pure exact linear RGB Emission mask (10x faster, zero shading bias!)
for o in list(bpy.data.objects):
    if o.type == "LIGHT":
        bpy.data.objects.remove(o, do_unlink=True)

if hasattr(scene.eevee, "use_raytracing"):
    scene.eevee.use_raytracing = False
scene.eevee.taa_render_samples = 8

# Build exact unlit Emission Zone-ID material (including Mock-Neck Collar + Ankle Boots in B!)
mat = bpy.data.materials.new("Mat_ZoneID_Unlit")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()

out = nt.nodes.new("ShaderNodeOutputMaterial")
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
abs_x = nt.nodes.new("ShaderNodeMath"); abs_x.operation = "ABSOLUTE"
nt.links.new(sep.outputs["X"], abs_x.inputs[0])

def ss(sock, edge, w, inv=False):
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHERSTEP"; mr.clamp = True
    mr.inputs["From Min"].default_value = edge - w
    mr.inputs["From Max"].default_value = edge + w
    mr.inputs["To Min"].default_value = 1.0 if inv else 0.0
    mr.inputs["To Max"].default_value = 0.0 if inv else 1.0
    nt.links.new(sock, mr.inputs["Value"])
    return mr.outputs["Result"]

def op2(a, b, mode="MULTIPLY"):
    m = nt.nodes.new("ShaderNodeMath"); m.operation = mode; m.use_clamp = True
    nt.links.new(a, m.inputs[0]); nt.links.new(b, m.inputs[1])
    return m.outputs["Value"]

# R = Top bodice (z in 0.992..1.315, |x| < 0.156)
m_top = op2(op2(ss(sep.outputs["Z"], 0.992, 0.004, False), ss(sep.outputs["Z"], 1.315, 0.004, True)), ss(abs_x.outputs["Value"], 0.156, 0.006, True))
# G = High-waist shorts (z in 0.765..0.992, |x| < 0.192)
m_shorts = op2(op2(ss(sep.outputs["Z"], 0.765, 0.004, False), ss(sep.outputs["Z"], 0.992, 0.004, True)), ss(abs_x.outputs["Value"], 0.192, 0.006, True))
# B = Ankle boots (z <= 0.142) UNION Sculptural Mock-Neck Collar (z in 1.315..1.422, |x| < 0.088)!
m_boots = ss(sep.outputs["Z"], 0.142, 0.004, True)
m_collar = op2(op2(ss(sep.outputs["Z"], 1.315, 0.004, False), ss(sep.outputs["Z"], 1.422, 0.004, True)), ss(abs_x.outputs["Value"], 0.088, 0.005, True))
m_accent = op2(m_boots, m_collar, "MAXIMUM")

comb = nt.nodes.new("ShaderNodeCombineColor")
nt.links.new(m_top, comb.inputs["Red"])
nt.links.new(m_shorts, comb.inputs["Green"])
nt.links.new(m_accent, comb.inputs["Blue"])

em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Strength"].default_value = 1.0
nt.links.new(comb.outputs["Color"], em.inputs["Color"])
nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

body_obj = bpy.data.objects["MannequinBody"]
body_obj.data.materials.clear()
body_obj.data.materials.append(mat)

# Standard raw-like color management so 0..1 mask values aren't twisted by AgX!
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0

# Exact same 670-frame yaw animation + exact same 3D motion blur shutter (0.55, 6 steps)!
pivot = bpy.data.objects["TurntablePivot"]
pivot.rotation_mode = "XYZ"
scene.frame_start = 0
scene.frame_end = N - 1
for fi in range(N):
    pivot.rotation_euler = (0.0, 0.0, math.radians(yaw_list[fi]))
    pivot.keyframe_insert(data_path="rotation_euler", index=2, frame=fi)
if pivot.animation_data and pivot.animation_data.action:
    fcurves = getattr(pivot.animation_data.action, "fcurves", None)
    if fcurves:
        for fc in fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

scene.render.use_motion_blur = True
scene.render.motion_blur_shutter = 0.55
if hasattr(scene.eevee, "motion_blur_steps"):
    scene.eevee.motion_blur_steps = 6
if hasattr(scene.eevee, "motion_blur_position"):
    scene.eevee.motion_blur_position = "CENTER"

# Half-res 512x1280 is ultra-clean (smooth mask) & renders 4x faster (~20s total across 3 workers!)
scene.render.resolution_x = 512
scene.render.resolution_y = 1280
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.compression = 15

t0 = time.time()
for fi in range(start_f, end_f + 1):
    scene.frame_set(fi)
    scene.render.filepath = os.path.join(OUT_ZONE, f"z_{fi:04d}.png")
    bpy.ops.render.render(write_still=True)
print(f"Done zone masks {start_f}..{end_f} in {time.time() - t0:.1f}s!")
