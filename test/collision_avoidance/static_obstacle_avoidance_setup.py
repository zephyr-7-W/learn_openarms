"""Create a fixed obstacle for the convex pick/place planner demo.

Run this in the Isaac Sim Script Editor before loading
collision_aware_pick_place_rrt.py. The obstacle is created at its fixed pose
before Play and never translated by this script.
"""

import builtins

import omni
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf


OBSTACLE_PATH = "/World/GraspDemo/MovingObstacle"
# Derived by the planner from an intermediate attached-cube hull on the
# PREGRASP-to-PLACE joint-space edge. The previous Cartesian-midpoint guess
# did not intersect the modeled joint-space sweep.
OBSTACLE_CENTER = Gf.Vec3d(0.0976, 0.1225, 0.4852)
# 2 cm leaves a useful gap from both carried-cube endpoint poses while still
# forcing a collision check through the middle of the transfer corridor.
OBSTACLE_SIZE_M = 0.020

old = getattr(builtins, "_openarm_moving_obstacle_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_moving_obstacle_subscription = None
old = getattr(builtins, "_openarm_static_obstacle_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_static_obstacle_subscription = None

stage = omni.usd.get_context().get_stage()
if not stage.GetPrimAtPath("/World/GraspDemo").IsValid():
    raise RuntimeError("Load test/10_GRASP_DEMO_SCENE_CREATED.py before this setup.")

cube = UsdGeom.Cube.Define(stage, Sdf.Path(OBSTACLE_PATH))
cube.CreateSizeAttr(OBSTACLE_SIZE_M)
prim = cube.GetPrim()
UsdPhysics.CollisionAPI.Apply(prim)
cube.CreateDisplayColorAttr().Set([Gf.Vec3f(0.95, 0.12, 0.08)])
# Reusing a prim that was moved with the viewport can leave extra rotate/scale
# ops in its xform stack. Clear those ops so the configured pose is an actual
# world translation instead of a local translate composed with stale transforms.
xformable = UsdGeom.Xformable(prim)
xformable.ClearXformOpOrder()
xformable.AddTranslateOp().Set(OBSTACLE_CENTER)

bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
world_box = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
world_min = world_box.GetMin()
world_max = world_box.GetMax()
world_center = Gf.Vec3d(
    (world_min[0] + world_max[0]) * 0.5,
    (world_min[1] + world_max[1]) * 0.5,
    (world_min[2] + world_max[2]) * 0.5,
)
if (world_center - OBSTACLE_CENTER).GetLength() > 0.002:
    raise RuntimeError(
        "Obstacle world pose mismatch: requested %s, measured %s" %
        (tuple(OBSTACLE_CENTER), tuple(world_center)))

paths = list(getattr(builtins, "_openarm_extra_dynamic_obstacle_paths", []))
if OBSTACLE_PATH not in paths:
    paths.append(OBSTACLE_PATH)
builtins._openarm_extra_dynamic_obstacle_paths = paths
print("Static obstacle avoidance setup READY: %s center=%s size=%.3f m. "
      "Verified world center=%s; obstacle is fixed before Play." % (
          OBSTACLE_PATH, tuple(OBSTACLE_CENTER), OBSTACLE_SIZE_M,
          tuple(round(float(value), 4) for value in world_center)))
print("Load collision_aware_pick_place_rrt.py next, then press Play.")

