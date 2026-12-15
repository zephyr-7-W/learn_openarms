"""Low-friction dynamic target test for Isaac Sim 4.5.0.

Run with the timeline stopped, then press Play.
Only the Table and GraspCube receive an explicit Physics Material.
Cube mass, collision geometry, rigid-body type, and motion command are unchanged.
"""

import math
import numpy as np
import carb
import omni
import omni.timeline
import omni.usd
import omni.physx
from pxr import UsdPhysics, UsdShade
from omni.isaac.dynamic_control import _dynamic_control

TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"
MATERIAL_PATH = "/World/PhysicsMaterials/LowFriction_001"
FRICTION = 0.001
RESTITUTION = 0.0
SPEED_MPS = 0.015
DURATION_S = 2.50
SETTLE_S = 0.75
LOG_INTERVAL_S = 0.25
EXPECTED_DISPLACEMENT_M = SPEED_MPS * DURATION_S
PASS_RATIO = 0.80

_stage = None
_dc = None
_rb = None
_physx_subscription = None
_start_position = None
_elapsed_motion = 0.0
_elapsed_settle = 0.0
_log_elapsed = 0.0
_step_count = 0
_started = False
_finished = False


def _vec3(v):
    return np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float64)


def _get_pose_position():
    pose = _dc.get_rigid_body_pose(_rb)
    return _vec3(pose.p)


def _get_velocity():
    return _vec3(_dc.get_rigid_body_linear_velocity(_rb))


def _bind_material(stage):
    material = UsdShade.Material.Define(stage, MATERIAL_PATH)
    material_prim = material.GetPrim()
    physics_material = UsdPhysics.MaterialAPI.Apply(material_prim)
    physics_material.CreateStaticFrictionAttr().Set(FRICTION)
    physics_material.CreateDynamicFrictionAttr().Set(FRICTION)
    physics_material.CreateRestitutionAttr().Set(RESTITUTION)

    for path in (TABLE_PATH, CUBE_PATH):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Required prim not found: " + path)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
        print("Low-friction material bound:", path, "->", MATERIAL_PATH)

    print("Material parameters: staticFriction=%.6f dynamicFriction=%.6f restitution=%.6f" %
          (FRICTION, FRICTION, RESTITUTION))


def _stop_and_report():
    global _finished
    if _finished:
        return
    _finished = True
    try:
        _dc.set_rigid_body_linear_velocity(_rb, carb.Float3(0.0, 0.0, 0.0))
    except Exception as exc:
        print("WARNING: Could not zero cube velocity:", repr(exc))

    final_position = _get_pose_position()
    final_velocity = _get_velocity()
    displacement = final_position - _start_position
    dx = float(displacement[0])
    ratio = dx / EXPECTED_DISPLACEMENT_M if EXPECTED_DISPLACEMENT_M else 0.0
    passed = dx >= EXPECTED_DISPLACEMENT_M * PASS_RATIO

    print("\n" + "=" * 68)
    print("LOW-FRICTION DYNAMIC TARGET TEST RESULT")
    print("=" * 68)
    print("Start position (m):", tuple(np.round(_start_position, 6)))
    print("Final position (m):", tuple(np.round(final_position, 6)))
    print("Measured displacement (m):", tuple(np.round(displacement, 6)))
    print("Expected +X displacement (m): %.6f" % EXPECTED_DISPLACEMENT_M)
    print("Measured +X displacement (m): %.6f" % dx)
    print("Displacement ratio: %.1f%%" % (100.0 * ratio))
    print("Final velocity after settle (m/s):", tuple(np.round(final_velocity, 6)))
    print("Physics steps:", _step_count)
    print("RESULT:", "PASS" if passed else "FAIL")
    print("=" * 68)


def _on_physics_step(dt):
    global _rb, _start_position, _started
    global _elapsed_motion, _elapsed_settle, _log_elapsed, _step_count

    if _finished:
        return
    try:
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return

        # Acquire the rigid-body handle only after PhysX has started.
        if _rb is None:
            _rb = _dc.get_rigid_body(CUBE_PATH)
            if not _rb:
                raise RuntimeError("Dynamic Control could not resolve rigid body: " + CUBE_PATH)
            _start_position = _get_pose_position()
            print("Dynamic Control rigid-body interface READY:", CUBE_PATH)
            print("Cube start position (m):", tuple(np.round(_start_position, 6)))
            print("Motion command: +X %.3f m/s for %.2f s; expected displacement %.5f m" %
                  (SPEED_MPS, DURATION_S, EXPECTED_DISPLACEMENT_M))

        _step_count += 1
        if not _started:
            _started = True
            print("Low-friction motion started at physics step", _step_count)

        if _elapsed_motion < DURATION_S:
            _dc.set_rigid_body_linear_velocity(_rb, carb.Float3(SPEED_MPS, 0.0, 0.0))
            _elapsed_motion += dt
            _log_elapsed += dt
            if _log_elapsed >= LOG_INTERVAL_S or _elapsed_motion >= DURATION_S:
                _log_elapsed = 0.0
                position = _get_pose_position()
                velocity = _get_velocity()
                displacement = position - _start_position
                print("PhysX sample: sim_t=%.3f s step=%d position=%s displacement=%s velocity=%s speed=%.5f m/s" %
                      (min(_elapsed_motion, DURATION_S), _step_count,
                       tuple(np.round(position, 6)), tuple(np.round(displacement, 6)),
                       tuple(np.round(velocity, 6)), float(np.linalg.norm(velocity))))
            if _elapsed_motion >= DURATION_S:
                _dc.set_rigid_body_linear_velocity(_rb, carb.Float3(0.0, 0.0, 0.0))
                print("Cube motion command stopped at physics step", _step_count)
                print("Cube position at stop (m):", tuple(np.round(_get_pose_position(), 6)))
        else:
            _elapsed_settle += dt
            if _elapsed_settle >= SETTLE_S:
                _stop_and_report()
    except Exception as exc:
        print("LOW-FRICTION TEST ERROR:", type(exc).__name__ + ":", str(exc))
        try:
            if _rb is not None:
                _dc.set_rigid_body_linear_velocity(_rb, carb.Float3(0.0, 0.0, 0.0))
        except Exception:
            pass
        if _rb is not None and _start_position is not None:
            _stop_and_report()


def _initialize():
    global _stage, _dc, _physx_subscription
    if omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Press Stop before loading this test script.")

    _stage = omni.usd.get_context().get_stage()
    if _stage is None:
        raise RuntimeError("No USD stage is currently open.")
    table_prim = _stage.GetPrimAtPath(TABLE_PATH)
    cube_prim = _stage.GetPrimAtPath(CUBE_PATH)
    if not table_prim.IsValid() or not cube_prim.IsValid():
        raise RuntimeError("Table or GraspCube prim is missing from the stage.")

    mass_api = UsdPhysics.MassAPI(cube_prim)
    if mass_api and mass_api.GetMassAttr().HasAuthoredValueOpinion():
        print("Cube authored mass (kg):", mass_api.GetMassAttr().Get())
    print("Cube rigid body enabled:", bool(UsdPhysics.RigidBodyAPI(cube_prim)))
    _bind_material(_stage)

    _dc = _dynamic_control.acquire_dynamic_control_interface()
    if _dc is None:
        raise RuntimeError("Could not acquire Isaac Sim Dynamic Control interface.")
    print("Dynamic Control interface acquired. Rigid-body handle will be resolved after Play.")

    physx_interface = omni.physx.get_physx_interface()
    _physx_subscription = physx_interface.subscribe_physics_step_events(_on_physics_step)
    if _physx_subscription is None:
        raise RuntimeError("Could not subscribe to PhysX physics-step events.")
    print("PhysX physics-step callback READY.")
    print("Test settings: friction=0.001, +X 0.015 m/s for 2.50 s; expected displacement=0.03750 m.")
    print("Press Play to start. No robot, camera, IK, or grasp-controller commands are issued.")


try:
    _initialize()
except Exception as exc:
    print("LOW-FRICTION TEST INITIALIZATION ERROR:", type(exc).__name__ + ":", str(exc))
