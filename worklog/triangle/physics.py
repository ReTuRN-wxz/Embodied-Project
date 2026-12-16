import os
import sys, json, io
from pathlib import Path
out = sys.stdout.buffer
sys.stdout = sys.stderr
import numpy as np
from track1.sort import SortEnv
from track1.lift import GRIPPER_LINKS
from PIL import Image
import sapien

def prism(self, name, color):
    v = np.array([[x, y, z] for z in [-0.015, 0.015] for x, y in [(-0.0205, 0), (0.0205, 0), (0, 0.02)]], dtype=np.float32)
    faces = [[0, 2, 1], [3, 4, 5]]
    for i in range(3):
        j = (i + 1) % 3
        faces.extend([[i, j, j + 3], [i, j + 3, i + 3]])
    verts = v[faces].reshape(-1, 3)
    n = np.cross(verts[1::3] - verts[::3], verts[2::3] - verts[::3])
    n /= np.linalg.norm(n, axis=1)[:, None]
    rb = sapien.render.RenderBodyComponent()
    mat = sapien.render.RenderMaterial(base_color=color + [1.0])
    rb.attach(sapien.render.RenderShapeTriangleMesh(verts, np.arange(len(verts), dtype=np.uint32).reshape(-1, 3), np.repeat(n, 3, axis=0), np.zeros((len(verts), 2), np.float32), mat))
    b = sapien.physx.PhysxRigidDynamicComponent()
    shape = sapien.physx.PhysxCollisionShapeConvexMesh(v, [1.0, 1.0, 1.0], sapien.physx.PhysxMaterial(1.15, 1.0, 0.0))
    shape.density = 500
    b.attach(shape)
    o = sapien.Entity()
    o.name = name
    o.add_component(b)
    o.add_component(rb)
    self.scene.add_entity(o)
    return (o, b)
SortEnv._make_cube = prism
e = SortEnv(urdf=Path(sys.argv[1]), render_mode='rgb_array', front_profile=os.getenv('TRIANGLE_VIEW') or None)

if len(sys.argv) > 2:
    mu = float(sys.argv[2])
    table = next(o for o in e.scene.get_entities() if o.name == 'table')
    shape = table.find_component_by_type(sapien.physx.PhysxRigidStaticComponent).collision_shapes[0]
    shape.set_physical_material(sapien.physx.PhysxMaterial(mu, mu, 0.))


def setup(opts):
    for c, (x, y, angle) in opts.items():
        obj, body = e.cubes[c]
        obj.set_pose(sapien.Pose([x, y, 0.0151], [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]))
        body.set_linear_velocity([0.0, 0.0, 0.0])
        body.set_angular_velocity([0.0, 0.0, 0.0])
e._reset_cubes = setup
e._diagnostics = lambda: {}
for r in e.robots.values():
    r.active_joints[-1].set_drive_properties(stiffness=4, damping=0.2, force_limit=0.16)

def q():
    return e._observation()['state']['arm']

def frame(name, movie=False):
    b = io.BytesIO()
    Image.fromarray(e.render_cameras(name)[name]).save(b, 'JPEG' if movie else 'PNG', quality=92, compress_level=1)
    return b.getvalue()

def xy():
    return {k: np.r_[v[0].pose.p, v[0].pose.to_transformation_matrix()[:2, 0]] for k, v in e.cubes.items()}
for line in sys.stdin:
    a = json.loads(line)
    op = a['op']
    parts = []
    ans = {}
    if op == 'init':
        cam = e.cameras['front']
        ans = dict(k=cam.get_intrinsic_matrix(), ex=cam.get_extrinsic_matrix()[:3], lo=e.action_space.low, hi=e.action_space.high, origins=e.arm_origins, wrist=e.cameras['left_wrist'].get_intrinsic_matrix())
    if op == 'reset':
        e.reset(seed=a['seed'], options=a['points'])
        log = []
        hits = []
        fault = ''
        lift = set()
        ans = dict(q=q())
    if op == 'read':
        parts = [frame(n) for n in a['views']]
    if op == 'step':
        for i in range(a['n']):
            e._targets += np.clip(np.array(a['u']) - e._targets, -e._target_delta, e._target_delta)
            e._set_targets(e._targets)
            for j in range(e.config.substeps):
                e.scene.step()
                pairs = set(e._active_contacts())
                for pair in pairs:
                    if any(o in pair for o in ('red_cube', 'green_cube', 'table')) and any(x.startswith(('left_', 'right_')) for x in pair):
                        hits.append([len(log), sorted(pair)])
                    if any((x.startswith('left_') for x in pair)) and any((x.startswith('right_') for x in pair)):
                        fault = 'arm_contact'
                for side, c in [('left', 'red'), ('right', 'green')]:
                    obj = e.cubes[c][0]
                    if obj.pose.p[2] > 0.025 and all((frozenset([obj.name, side + '_' + jaw]) in pairs for jaw in GRIPPER_LINKS)):
                        lift.add(c)
            still = all((frozenset([o.name, 'table']) in pairs and (not any((o.name in p and any((x.startswith(('left_', 'right_')) for x in p)) for p in pairs))) and (o.pose.to_transformation_matrix()[2, 2] >= 0.99026807) and (np.linalg.norm(b.linear_velocity) <= 0.015) and (np.linalg.norm(b.angular_velocity) <= 0.2) for o, b in e.cubes.values()))
            log.append([xy(), q(), still, len(lift), fault])
            if a['movie'] and len(log) % 2 == 0:
                parts.append(frame('front', True))
            if fault:
                break
        ans = dict(q=q(), stop=bool(fault))
    if op == 'finish':
        ans = dict(log=log, hits=hits)
    ans['sizes'] = list(map(len, parts))
    out.write((json.dumps(ans, default=lambda x: np.asarray(x).tolist()) + '\n').encode())
    for part in parts:
        out.write(part)
    out.flush()
e.close()
