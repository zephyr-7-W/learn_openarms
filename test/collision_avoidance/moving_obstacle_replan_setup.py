"""Move a collision obstacle into the pregrasp-to-place sweep.

Run this setup in the Isaac Sim Script Editor first, then load
collision_aware_pick_place_rrt.py and press Play. The obstacle starts outside
the workspace, then moves into the transfer route when the place segment starts.
Its destination is offset from the segment endpoints so the planner can replan
around it instead of rejecting a blocked goal.
"""

import builtins

import omni
import omni.kit.app
import omni.timeline
from pxr import Gf, Sdf, UsdGeom, UsdPhysics


OBSTACLE_PATH = "/World/GraspDemo/MovingObstacle"
START_TRANSLATE = Gf.Vec3d(0.75, 0.60, 0.25)
# The block sits on the direct link6 transfer corridor from PREGRASP to PLACE,
# with clearance from both endpoint configurations.
END_TRANSLATE = Gf.Vec3d(0.295, 0.010, 0.360)
OBSTACLE_SIZE_M = 0.04
MOVE_DURATION_S = 0.25

old = getattr(builtins, "_openarm_moving_obstacle_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_moving_obstacle_subscription = None

stage = omni.usd.get_context().get_stage()
if not stage.GetPrimAtPath("/World/GraspDemo").IsValid():
    raise RuntimeError("Load test/10_GRASP_DEMO_SCENE_CREATED.py before this setup.")

cube = UsdGeom.Cube.Define(stage, Sdf.Path(OBSTACLE_PATH))
cube.CreateSizeAttr(OBSTACLE_SIZE_M)
prim = cube.GetPrim()
UsdPhysics.CollisionAPI.Apply(prim)
cube.CreateDisplayColorAttr().Set([Gf.Vec3f(0.95, 0.12, 0.08)])
UsdGeom.XformCommonAPI(prim).SetTranslate(START_TRANSLATE)

paths = list(getattr(builtins, "_openarm_extra_dynamic_obstacle_paths", []))
if OBSTACLE_PATH not in paths:
    paths.append(OBSTACLE_PATH)
builtins._openarm_extra_dynamic_obstacle_paths = paths

moving_obstacle_state = {"elapsed": 0.0, "phase": "wait_for_place"}


def _update(event):
    if moving_obstacle_state["phase"] == "done" or not omni.timeline.get_timeline_interface().is_playing():
        return
    sequence = getattr(builtins, "_openarm_convex_pick_place_state", None)
    if sequence and moving_obstacle_state["phase"] == "wait_for_place":
        if sequence.get("segment_name") == "place" and sequence.get("phase") == "execute":
            moving_obstacle_state["phase"] = "moving_in"
            moving_obstacle_state["elapsed"] = 0.0
            print("Moving obstacle demo: place transfer detected; moving obstacle into route.")

    if (sequence and moving_obstacle_state["phase"] == "wait_to_return" and
            sequence.get("segment_name") == "place" and
            sequence.get("phase") in ("place_settle", "open_gripper")):
        moving_obstacle_state["phase"] = "moving_out"
        moving_obstacle_state["elapsed"] = 0.0
        print("Moving obstacle demo: place complete; clearing route before retreat.")

    if moving_obstacle_state["phase"] not in ("moving_in", "moving_out"):
        return
    moving_obstacle_state["elapsed"] += max(0.0, float(getattr(event, "dt", 1.0 / 60.0)))
    alpha = min(1.0, moving_obstacle_state["elapsed"] / MOVE_DURATION_S)
    if moving_obstacle_state["phase"] == "moving_in":
        position = START_TRANSLATE * (1.0 - alpha) + END_TRANSLATE * alpha
    else:
        position = END_TRANSLATE * (1.0 - alpha) + START_TRANSLATE * alpha
    current_stage = omni.usd.get_context().get_stage()
    obstacle = current_stage.GetPrimAtPath(OBSTACLE_PATH)
    if not obstacle.IsValid():
        raise RuntimeError("Moving obstacle prim disappeared: " + OBSTACLE_PATH)
    UsdGeom.XformCommonAPI(obstacle).SetTranslate(position)
    if alpha >= 1.0:
        if moving_obstacle_state["phase"] == "moving_in":
            moving_obstacle_state["phase"] = "wait_to_return"
            print("Moving obstacle demo: obstacle is in the transfer corridor.")
        else:
            moving_obstacle_state["phase"] = "done"
            print("Moving obstacle demo: obstacle returned outside the workspace.")


app = omni.kit.app.get_app()
moving_obstacle_state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Moving_Obstacle_Replan_Demo")
builtins._openarm_moving_obstacle_subscription = moving_obstacle_state["subscription"]
print("Moving obstacle avoidance demo READY: %s, size=%.3f m, moves from %s to %s "
      "when the place transfer starts." % (
          OBSTACLE_PATH, OBSTACLE_SIZE_M, tuple(START_TRANSLATE), tuple(END_TRANSLATE)))
print("Load collision_aware_pick_place_rrt.py next, then press Play.")
