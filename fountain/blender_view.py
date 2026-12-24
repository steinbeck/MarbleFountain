"""Build a Blender scene from a tested candidate.

blender -b --python fountain/blender_view.py -- RUNS/00001/view.json OUT.blend
view.json comes from: python -m fountain.export_view RUNS/00001
1 Blender unit = 1 mm.
"""
import json
import sys

import bpy

src, dst = sys.argv[sys.argv.index('--') + 1:]
with open(src) as f:
    view = json.load(f)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = view['fps']


def material(name, color, metallic=0.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = color
    m.metallic = metallic
    return m


for name, chains in view['chains'].items():
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = view['rod_radius']
    curve.bevel_resolution = 2
    for pts in chains:
        spline = curve.splines.new('POLY')
        spline.points.add(len(pts) - 1)
        spline.points.foreach_set('co', [c for p in pts for c in (*p, 1.0)])
    curve.materials.append(material(name, view['colors'][name]))
    scene.collection.objects.link(bpy.data.objects.new(name, curve))

steel, red = material('steel', (0.8, 0.8, 0.85, 1), 1.0), material('fault', (1, 0.05, 0.05, 1))
for i, frames in enumerate(view['balls']):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=view['ball_radius'], segments=24, ring_count=12)
    ball = bpy.context.object
    ball.name = f'ball_{i}'
    ball.data.materials.append(steel)
    for n, p in enumerate(frames):
        ball.location = p
        ball.keyframe_insert('location', frame=n + 1)
    scene.frame_end = max(scene.frame_end if i else 1, len(frames))
for i, p in enumerate(view['faults']):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=6, location=p)
    bpy.context.object.name = f'fault_{i}'
    bpy.context.object.data.materials.append(red)
    bpy.context.object.display_type = 'WIRE'
bpy.ops.wm.save_as_mainfile(filepath=dst)
print('saved', dst, len(bpy.data.objects), 'objects')
