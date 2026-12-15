"""Dynamic Target V1 OpenArm pick/place demo with V13 close gating, V16 alignment records, and V18 geometric center/IK/joint tracking diagnostics.

Run test/10_GRASP_DEMO_SCENE_CREATED.py first, then execute this file in the
Isaac Sim Script Editor with the timeline stopped, then press Play. The target
is settled, moved along +X, stopped and settled again before fresh RGB-D
localization. The arm motion is computed online with
a damped-least-squares Jacobian from the USD revolute-joint frames. The cube target
is localized from wrist-camera instance-ID segmentation and depth. The tool
orientation is captured at startup and held through the waypoints.

Arm drive targets pass through velocity and acceleration limits before being
sent to PhysX, including Cartesian IK moves and the PREGRASP/HOME joint moves.
V11 audits Drive Targets. V12 adds read-only contact records during close,
cube-between-fingers geometry diagnostics, corrected USD property-stack reads,
and generic F2 mimic metadata inspection. V13 changes only the close-completion criterion: both fingers must report
GraspCube contact and both finger velocities must remain below the existing
tolerance for a consecutive PhysX-frame window. V14 adds read-only LIFT tracing.
V15 adds read-only contact-normal, local contact-position, normal/tangent impulse,
contact migration, and bilateral symmetry diagnostics. V16 adds read-only A/B/C/D
alignment records for vision center, PREGRASP finger geometry, GRASP contact center,
and per-frame LIFT relative motion. No drive, material, collision, or arm trajectory
settings are changed.

V18 computes area centroids of the inward-facing collision-mesh support surfaces and reports their midpoint in link7 coordinates. It also logs per-joint GRASP tracking and limiter diagnostics. The result is report-only: the configured TCP offset, waypoints, drives, materials, collision settings, and trajectories are unchanged. This script is an educational demo, not a
collision-aware planner. It does not modify the existing joint-space scripts.
"""

import asyncio
import builtins
import contextlib
import io
import json
import os
import time

import numpy as np
import carb
import omni
import omni.kit.app
import omni.physx
import omni.timeline
import omni.usd
from omni.isaac.dynamic_control import _dynamic_control
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


ARM_ROOT = "/openarm"
JOINT_NAMES = ["openarm_joint%d" % i for i in range(1, 8)]
JOINT_PATHS = [ARM_ROOT + "/joints/" + name for name in JOINT_NAMES]
GRIPPER_NAME = "openarm_finger_joint1"
GRIPPER_PATH = ARM_ROOT + "/joints/" + GRIPPER_NAME
TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"
CAMERA_PATH = "/openarm/openarm_link7/Camera"

# Camera calibration from the existing 640x480 RGB-D camera setup.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FX = 274.87473
CAMERA_FY = 274.87473
CAMERA_CX = 320.0
CAMERA_CY = 240.0
VISION_DEPTH_MIN_M = 0.03
VISION_DEPTH_MAX_M = 1.0
VISION_MIN_MASK_PIXELS = 100
VISION_PIXEL_STRIDE = 3
VISION_FRAME_TIMEOUT_SECONDS = 10.0
VISION_REQUIRED_FRESH_FRAMES = 2

# Dynamic target V1: move, stop, settle, then relocalize from fresh wrist-camera data.
DYNAMIC_MATERIAL_PATH = "/World/PhysicsMaterials/LowFriction_001"
DYNAMIC_FRICTION = 0.001
DYNAMIC_RESTITUTION = 0.0

# Grasp friction is applied to GraspCube only after target motion has stopped.
GRASP_MATERIAL_PATH = "/World/PhysicsMaterials/GraspFriction_100"
GRASP_FRICTION = 100.0
GRASP_RESTITUTION = 0.0
DYNAMIC_TARGET_SPEED_M_S = 0.015
DYNAMIC_TARGET_DURATION_S = 2.50
DYNAMIC_TARGET_EXPECTED_DX_M = DYNAMIC_TARGET_SPEED_M_S * DYNAMIC_TARGET_DURATION_S
DYNAMIC_START_STABLE_FRAMES = 30
DYNAMIC_STOP_STABLE_FRAMES = 45
DYNAMIC_START_TIMEOUT_S = 10.0
DYNAMIC_STOP_TIMEOUT_S = 5.0
DYNAMIC_VELOCITY_TOLERANCE_M_S = 0.002
DYNAMIC_TABLE_HEIGHT_TOLERANCE_M = 0.003
DYNAMIC_DISPLACEMENT_MIN_RATIO = 0.80
DYNAMIC_DISPLACEMENT_MAX_RATIO = 1.20
DYNAMIC_MAX_Y_DRIFT_M = 0.005

# The controlled point equals link7's origin plus this local offset. When
# enabled, initialization estimates it from the world-space bounds of the two
# finger-link subtrees. The result is printed so it can be checked/calibrated.
TOOL_OFFSET_IN_LINK7_M = np.array([0.000, 0.000, 0.145], dtype=float)
AUTO_ESTIMATE_TOOL_OFFSET = False

# Cartesian targets in world coordinates. Grasp is aligned to the cube center;
# place XY follows the already validated destination from the prior demo.
PREGRASP_HEIGHT_M = 0.12
PLACE_XY_M = (0.477, 0.121)
PLACE_APPROACH_HEIGHT_M = 0.12
CUBE_SIZE_M = 0.04
# The TCP is the estimated center of the finger links, not the cube center.
# Keep it above the cube center so the finger tips have clearance from the table.
GRASP_TCP_ABOVE_CUBE_CENTER_M = 0.00
PREGRASP_DEG = np.array([-0.030, 0.062, 0.051, 67.715, 0.035, 0.265, -62.001], dtype=float)
HOME_DEG = np.array([90.0, 0.0, -90.0, 90.0, 0.0, 0.0, 0.0], dtype=float)
ALIGN_PREGRASP_SECONDS = 6.0
STARTUP_HOLD_SECONDS = 0.5
STARTUP_STABLE_FRAMES_REQUIRED = 30
STARTUP_SETTLE_TIMEOUT_SECONDS = 5.0
STARTUP_POSITION_TOLERANCE_DEG = 0.25
STARTUP_VELOCITY_TOLERANCE_DEG_S = 0.5
JOINT_POSITION_TOLERANCE_DEG = 1.5
JOINT_VELOCITY_TOLERANCE_DEG_S = 4.0

OPEN_POSITION_M = 0.043
CLOSE_POSITION_M = 0.001
# Limit how quickly the drive target moves, regardless of the USD drive gain.
GRIPPER_OPEN_TARGET_RATE_M_S = 0.012
GRIPPER_CLOSE_TARGET_RATE_M_S = 0.040
INITIAL_GRIPPER_POSITION_M = CLOSE_POSITION_M
GRIPPER_VELOCITY_TOL_M_S = 0.01
GRIPPER_STABLE_FRAMES = 12
CLOSE_TIMEOUT_SECONDS = 7.0
OPEN_TIMEOUT_SECONDS = 8.0

POSITION_TOLERANCE_M = 0.008
ORIENTATION_TOLERANCE_RAD = 0.10
STABLE_FRAMES_REQUIRED = 15
MAX_JOINT_STEP_RAD = 0.025
# Joint-space command limits applied after IK and during joint-space moves.
# These limit the commanded trajectory; tune them to the robot and payload.
# 1.5 rad/s matches the prior MAX_JOINT_STEP_RAD at a 60 Hz update rate;
# acceleration remains bounded so the target ramps up instead of stepping.
MAX_JOINT_VELOCITY_RAD_S = 1.50
MAX_JOINT_ACCELERATION_RAD_S2 = 3.00
# Correct command tracking lag without discarding the accumulated trajectory.
JOINT_COMMAND_TRACKING_GAIN = 0.25
JOINT_TRANSITION_EXTRA_TIMEOUT_SECONDS = 60.0
CARTESIAN_REFERENCE_SPEED_M_S = 0.08
CARTESIAN_MIN_SEGMENT_SECONDS = 2.0
DAMPING = 0.08
ROTATION_WEIGHT_M_PER_RAD = 0.15
MAX_WAYPOINT_SECONDS = 90.0
PLACE_WAYPOINT_TIMEOUT_SECONDS = 150.0
PLACE_SETTLE_SECONDS = 1.0
RELEASE_SETTLE_SECONDS = 1.0
RELEASE_CLEARANCE_M = 0.03
GRASP_VERIFY_SECONDS = 0.6
CONTACT_VERIFY_TIMEOUT_SECONDS = 1.5
CONTACT_STABLE_FRAMES_REQUIRED = 6
MIN_CUBE_LIFT_M = 0.025
MAX_PLACE_DRIFT_M = 0.02
MIN_START_TCP_CLEARANCE_M = 0.08

# V8 records every PhysX frame during LIFT and highlights the original failure window.
LIFT_V8_FOCUS_START_FRAME = 45
LIFT_V8_FOCUS_END_FRAME = 60
LIFT_CONTACT_DIAGNOSTICS_ENABLED = True

# V8 read-only diagnostics. These values are used only for analysis/logging.
V8_ZERO_IMPULSE_EPS = 1.0e-10

# V12/V13 read-only contact diagnostics and bilateral-contact close gate.
CLOSE_CONTACT_LOG_INTERVAL_FRAMES = 5
CLOSE_CONTACT_STABLE_FRAMES_REQUIRED = 12

# V14 read-only LIFT diagnostics. The threshold is a log marker only; it never
# changes controller commands, physics settings, or the LIFT trajectory.
V14_RELATIVE_SLIP_MARKER_M = 0.0005

# V15 read-only contact geometry diagnostics. These values affect logging only.
V15_FOCUS_FRAMES = (15, 40, 45, 48, 52)
V15_VECTOR_EPS = 1.0e-10


# V15.1: durable per-frame diagnostic output. This file is overwritten at the
# beginning of each LIFT attempt and flushed after every PhysX frame.
V15_LIFT_LOG_PATH = os.path.abspath(os.path.expanduser(
    "~/openarm_v15_1_lift_diagnostics.log"
))


# V16 read-only alignment diagnostics. This is a separate durable JSONL log;
# it does not feed measurements back into the existing controller.
V16_DIAGNOSTIC_LOG_PATH = os.path.abspath(os.path.expanduser(
    "~/openarm_v16_alignment_diagnostics.jsonl"
))
V16_SCHEMA_VERSION = "16.0"



def _v16_json_safe(value):
    """Convert NumPy/Python diagnostic values to JSON-safe primitives."""
    if isinstance(value, np.ndarray):
        return [_v16_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.integer,)):
        value = int(value)
    if isinstance(value, (np.bool_,)):
        value = bool(value)
    if isinstance(value, dict):
        return {str(key): _v16_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_v16_json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _v16_clock_fields():
    """Return a shared simulation-time and PhysX-frame stamp for each record."""
    return {
        "wall_time_perf_counter_s": float(time.perf_counter()),
        "simulation_time_s": float(state.get("v16_sim_time_s", 0.0)),
        "physx_frame_global": int(state.get("v16_physx_frame", 0)),
        "phase": str(state.get("phase", "unknown")),
    }


def _v16_write_record(stage_name, payload):
    """Append one structured record and flush it immediately to disk."""
    if not state.get("v16_log_initialized", False):
        return False
    record = {
        "schema_version": V16_SCHEMA_VERSION,
        "stage": str(stage_name),
        "clock": _v16_clock_fields(),
        "data": _v16_json_safe(payload),
    }
    try:
        with open(state["v16_log_path"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        return True
    except Exception as exc:
        state["v16_log_error"] = "%s: %s" % (type(exc).__name__, exc)
        print("[V16 LOG ERROR]", state["v16_log_error"])
        return False


def _v16_reset_log():
    """Start a new V16 diagnostic file without touching simulation state."""
    try:
        folder = os.path.dirname(V16_DIAGNOSTIC_LOG_PATH)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        with open(V16_DIAGNOSTIC_LOG_PATH, "w", encoding="utf-8") as handle:
            header = {
                "schema_version": V16_SCHEMA_VERSION,
                "record_type": "header",
                "title": "OPENARM V16 READ-ONLY VISUAL-TO-GRASP ALIGNMENT DIAGNOSTICS",
                "policy": [
                    "Read-only measurements and logging only.",
                    "No changes to vision algorithms, visual servoing, targets, drives, trajectories, materials, collision settings, or rigid-body state.",
                    "World coordinates are recorded alongside relevant local coordinates.",
                    "Every record carries wall-clock, accumulated simulation time, and global PhysX frame.",
                ],
                "log_path": V16_DIAGNOSTIC_LOG_PATH,
            }
            handle.write(json.dumps(header, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        state["v16_log_initialized"] = True
        state["v16_log_path"] = V16_DIAGNOSTIC_LOG_PATH
        state["v16_log_error"] = None
        state["v16_physx_frame"] = 0
        state["v16_sim_time_s"] = 0.0
        print("[V16 LOG] Read-only alignment log initialized:", V16_DIAGNOSTIC_LOG_PATH)
    except Exception as exc:
        state["v16_log_initialized"] = False
        state["v16_log_error"] = "%s: %s" % (type(exc).__name__, exc)
        print("[V16 LOG ERROR] Could not initialize diagnostics:", state["v16_log_error"])


def _v16_capture_vision_center(estimated_center_world, camera_frame=None):
    """Stage A: compare RGB-D center with USD/PhysX cube center."""
    try:
        estimated = np.asarray(estimated_center_world, dtype=float)
        camera_local = _v15_world_point_to_local(estimated, CAMERA_PATH)
        camera_optical = (np.array([camera_local[0], -camera_local[1], -camera_local[2]], dtype=float)
                          if camera_local is not None else None)
        cube_usd = _world_position(CUBE_PATH)
        cube_physx, cube_velocity = _physx_cube_state()
        payload = {
            "capture_point": "fresh_RGBD_target_localization_after_target_stop",
            "camera_rendering_frame": (camera_frame.get("rendering_frame") if isinstance(camera_frame, dict) else None),
            "camera_rendering_time": (camera_frame.get("rendering_time") if isinstance(camera_frame, dict) else None),
            "camera_prim_path": CAMERA_PATH,
            "cube_prim_path": CUBE_PATH,
            "vision_center_world_m": estimated,
            "vision_center_camera_usd_local_m": camera_local,
            "vision_center_camera_optical_m": camera_optical,
            "cube_center_usd_world_m": cube_usd,
            "cube_center_physx_world_m": cube_physx,
            "cube_center_usd_camera_local_m": _v15_world_point_to_local(cube_usd, CAMERA_PATH),
            "cube_center_physx_camera_local_m": _v15_world_point_to_local(cube_physx, CAMERA_PATH),
            "cube_linear_velocity_world_m_s": cube_velocity,
            "vision_minus_usd_xyz_m": estimated - cube_usd,
            "vision_minus_physx_xyz_m": estimated - cube_physx,
            "vision_error_norm_vs_usd_mm": 1000.0 * float(np.linalg.norm(estimated - cube_usd)),
            "vision_error_norm_vs_physx_mm": 1000.0 * float(np.linalg.norm(estimated - cube_physx)),
            "camera_world_position_m": _world_position(CAMERA_PATH),
        }
        _v16_write_record("A_VISION_CENTER", payload)
        print("[V16 A] Vision center and USD/PhysX reference centers recorded.")
    except Exception as exc:
        _v16_write_record("A_VISION_CENTER_ERROR", {"error": "%s: %s" % (type(exc).__name__, exc)})
        print("[V16 A ERROR]", type(exc).__name__, exc)


def _v16_capture_pregrasp_geometry():
    """Stage B: read finger collision-union bounds at settled PREGRASP."""
    try:
        tcp_world, tcp_rotation = _tool_pose()
        cube_usd = _world_position(CUBE_PATH)
        cube_physx, cube_velocity = _physx_cube_state()
        stage = omni.usd.get_context().get_stage()
        finger_data = {}
        centers = []
        for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
            joint_path = ARM_ROOT + "/joints/" + joint_name
            joint_prim = stage.GetPrimAtPath(joint_path)
            relationship = joint_prim.GetRelationship("physics:body1") if joint_prim.IsValid() else None
            targets = relationship.GetTargets() if relationship else []
            if not targets:
                finger_data[joint_name] = {"available": False, "error": "missing physics:body1"}
                continue
            body_path = str(targets[0])
            bounds, _ = _collision_geometry_world_bounds(body_path, "V16_PREGRASP_" + joint_name)
            if bounds is None:
                finger_data[joint_name] = {"available": False, "body_path": body_path, "error": "no collision bounds"}
                continue
            center = np.asarray(bounds["center"], dtype=float)
            centers.append((joint_name, center))
            finger_data[joint_name] = {
                "available": True,
                "body_path": body_path,
                "collision_union_aabb_min_world_m": bounds["min"],
                "collision_union_aabb_max_world_m": bounds["max"],
                "collision_union_aabb_center_world_m": center,
                "collision_union_aabb_center_finger_local_m": _v15_world_point_to_local(center, body_path),
                "collision_union_aabb_extent_world_m": bounds["extent"],
            }
        midpoint = None
        midpoint_error = None
        inner_gap_center_world = None
        inner_gap_center_link7_local = None
        inner_gap_estimate_m = None
        finger_centers_link7_local = {}
        if len(centers) == 2:
            midpoint = 0.5 * (centers[0][1] + centers[1][1])
            midpoint_error = midpoint - cube_physx
            tool_matrix = _world_transform(state["tool_body_path"])
            tool_inverse = tool_matrix.GetInverse()
            center1_local = _v15_world_point_to_local(centers[0][1], state["tool_body_path"])
            center2_local = _v15_world_point_to_local(centers[1][1], state["tool_body_path"])
            if center1_local is not None and center2_local is not None:
                finger_centers_link7_local = {
                    centers[0][0]: center1_local,
                    centers[1][0]: center2_local,
                }
                separation_axis = center2_local - center1_local
                axis_norm = float(np.linalg.norm(separation_axis))
                if axis_norm > 1.0e-9:
                    separation_axis /= axis_norm
                    projected_bounds = []
                    for joint_name, _center_world in centers:
                        item = finger_data[joint_name]
                        bmin = np.asarray(item["collision_union_aabb_min_world_m"], dtype=float)
                        bmax = np.asarray(item["collision_union_aabb_max_world_m"], dtype=float)
                        local_corners = []
                        for x in (bmin[0], bmax[0]):
                            for y in (bmin[1], bmax[1]):
                                for z in (bmin[2], bmax[2]):
                                    local_point = Gf.Vec3d(float(x), float(y), float(z)) * tool_inverse
                                    local_corners.append([float(local_point[0]), float(local_point[1]), float(local_point[2])])
                        projections = np.asarray(local_corners, dtype=float) @ separation_axis
                        projected_bounds.append((float(np.min(projections)), float(np.max(projections))))
                    # Axis is defined from finger_joint1 toward finger_joint2.
                    inner_face_1 = projected_bounds[0][1]
                    inner_face_2 = projected_bounds[1][0]
                    inner_gap_estimate_m = inner_face_2 - inner_face_1
                    centerline_mid = 0.5 * (center1_local + center2_local)
                    transverse_mid = centerline_mid - separation_axis * float(np.dot(centerline_mid, separation_axis))
                    inner_gap_center_link7_local = transverse_mid + separation_axis * (0.5 * (inner_face_1 + inner_face_2))
                    world_point = tool_matrix.Transform(Gf.Vec3d(*inner_gap_center_link7_local.tolist()))
                    inner_gap_center_world = np.array([float(world_point[0]), float(world_point[1]), float(world_point[2])], dtype=float)
        payload = {
            "capture_point": "PREGRASP_waypoint_reached_and_settled_before_finger_closure",
            "tcp_world_m": tcp_world,
            "tcp_link7_local_offset_m": TOOL_OFFSET_IN_LINK7_M,
            "tcp_orientation_world_basis": tcp_rotation,
            "cube_center_usd_world_m": cube_usd,
            "cube_center_physx_world_m": cube_physx,
            "cube_linear_velocity_world_m_s": cube_velocity,
            "finger_collision_geometry": finger_data,
            "midpoint_of_finger_collision_union_aabb_centers_world_m": midpoint,
            "finger_collision_union_aabb_centers_link7_local_m": finger_centers_link7_local,
            "midpoint_minus_cube_physx_xyz_m": midpoint_error,
            "midpoint_error_norm_mm": (1000.0 * float(np.linalg.norm(midpoint_error)) if midpoint_error is not None else None),
            "oriented_aabb_inner_gap_center_world_m": inner_gap_center_world,
            "oriented_aabb_inner_gap_center_link7_local_m": inner_gap_center_link7_local,
            "oriented_aabb_inner_gap_estimate_m": inner_gap_estimate_m,
            "inner_gap_center_minus_cube_physx_xyz_m": (inner_gap_center_world - cube_physx if inner_gap_center_world is not None else None),
            "center_definition_note": "The first center is the midpoint of collision-union world-AABB centers. The second is an oriented projection estimate of the two world-AABB corner sets onto the link7-local finger-separation axis. Both are geometric proxies, not exact mesh-surface or contact centers.",
        }
        _v16_write_record("B_PREGRASP_GEOMETRY", payload)
        print("[V16 B] PREGRASP finger collision geometry and midpoint proxy recorded.")
    except Exception as exc:
        _v16_write_record("B_PREGRASP_GEOMETRY_ERROR", {"error": "%s: %s" % (type(exc).__name__, exc)})
        print("[V16 B ERROR]", type(exc).__name__, exc)


def _v16_capture_grasp_contacts():
    """Stage C: record bilateral Cube contact points in world and local frames."""
    try:
        cube_physx, cube_velocity = _physx_cube_state()
        cube_usd = _world_position(CUBE_PATH)
        tcp_world, _ = _tool_pose()
        finger_body_paths = {
            name: state.get("gripper_contact_sensors", {}).get(name, {}).get("body_path")
            for name in ("openarm_finger_joint1", "openarm_finger_joint2")
        }
        details = {
            name: _finger_contact_diagnostics(name, state.get("control_dt", 1.0 / 60.0))
            for name in ("openarm_finger_joint1", "openarm_finger_joint2")
        }
        enriched = _v15_enrich_contact_records(details, finger_body_paths)
        finger_summary = {}
        all_world_points = []
        for name, records in enriched.items():
            world_points = [np.asarray(item["point"], dtype=float) for item in records
                            if item.get("point") is not None]
            centroid_world = np.mean(world_points, axis=0) if world_points else None
            if centroid_world is not None:
                all_world_points.append(centroid_world)
            finger_summary[name] = {
                "contact_count": len(records),
                "contact_centroid_world_m": centroid_world,
                "contact_centroid_cube_local_m": _v15_world_point_to_local(centroid_world, CUBE_PATH) if centroid_world is not None else None,
                "contact_points": records,
            }
        bilateral_midpoint = (0.5 * (all_world_points[0] + all_world_points[1])
                              if len(all_world_points) == 2 else None)
        payload = {
            "capture_point": "after_bilateral_close_gate_passed_before_LIFT",
            "cube_center_usd_world_m": cube_usd,
            "cube_center_physx_world_m": cube_physx,
            "cube_linear_velocity_world_m_s": cube_velocity,
            "tcp_world_m": tcp_world,
            "cube_minus_tcp_world_m": cube_physx - tcp_world,
            "finger_contacts": finger_summary,
            "midpoint_of_left_right_contact_centroids_world_m": bilateral_midpoint,
            "contact_midpoint_minus_cube_physx_xyz_m": (bilateral_midpoint - cube_physx if bilateral_midpoint is not None else None),
            "contact_midpoint_error_norm_mm": (1000.0 * float(np.linalg.norm(bilateral_midpoint - cube_physx)) if bilateral_midpoint is not None else None),
            "contact_midpoint_note": "Computed only when both fingers have at least one decoded Cube contact point; otherwise null.",
        }
        _v16_write_record("C_GRASP_CONTACT_CENTER", payload)
        print("[V16 C] GRASP contact points and bilateral contact-centroid midpoint recorded.")
    except Exception as exc:
        _v16_write_record("C_GRASP_CONTACT_CENTER_ERROR", {"error": "%s: %s" % (type(exc).__name__, exc)})
        print("[V16 C ERROR]", type(exc).__name__, exc)


def _v16_capture_lift_frame(lift_frame, dt):
    """Stage D: persist per-PhysX-frame Cube/TCP and contact migration data."""
    try:
        samples = state.get("lift_samples", [])
        if not samples:
            raise RuntimeError("V15 lift sample is not available for this frame.")
        sample = samples[-1]
        cube_world = np.asarray(sample["cube_xyz"], dtype=float)
        tcp_world = np.asarray(sample["tcp_xyz"], dtype=float)
        tool_path = state.get("tool_body_path")
        cube_link7_local = _v15_world_point_to_local(cube_world, tool_path) if tool_path else None
        tcp_link7_local = _v15_world_point_to_local(tcp_world, tool_path) if tool_path else None
        payload = {
            "lift_frame": int(lift_frame),
            "dt_s": float(dt),
            "cube_center_world_m": cube_world,
            "cube_center_link7_local_m": cube_link7_local,
            "tcp_world_m": tcp_world,
            "tcp_link7_local_m": tcp_link7_local,
            "cube_minus_tcp_world_m": sample.get("cube_tcp_offset_xyz"),
            "cube_minus_tcp_link7_local_m": (cube_link7_local - tcp_link7_local
                                               if cube_link7_local is not None and tcp_link7_local is not None else None),
            "cube_minus_tcp_change_from_lift_start_world_m": sample.get("cube_tcp_offset_delta_from_lift_start_xyz"),
            "cube_minus_tcp_change_norm_mm": 1000.0 * float(sample.get("cube_tcp_offset_change_from_lift_start_m", 0.0)),
            "cube_linear_velocity_world_m_s": sample.get("cube_velocity"),
            "finger_body_centers_world_m": sample.get("finger_body_xyz"),
            "cube_contact_summary_by_finger": {
                name: sample.get("v14_contact_summary", {}).get(name, {}).get("cube", {})
                for name in ("openarm_finger_joint1", "openarm_finger_joint2")
            },
            "contact_centroids_local": sample.get("v15_contact_centroids"),
            "contact_migration_from_first_valid_frame_local": sample.get("v15_contact_migration_from_first_valid_frame"),
            "contact_geometry_records": sample.get("v15_cube_contacts"),
        }
        _v16_write_record("D_LIFT_FRAME", payload)
    except Exception as exc:
        _v16_write_record("D_LIFT_FRAME_ERROR", {
            "lift_frame": int(lift_frame),
            "error": "%s: %s" % (type(exc).__name__, exc),
        })


def _v15_reset_lift_log(start_usd, start_physx, start_tcp, velocity_start):
    """Start a fresh persistent log for this LIFT attempt."""
    try:
        folder = os.path.dirname(V15_LIFT_LOG_PATH)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        with open(V15_LIFT_LOG_PATH, "w", encoding="utf-8") as handle:
            handle.write("OPENARM V15.1 COMPLETE LIFT DIAGNOSTIC LOG\n")
            handle.write("Capture policy: every PhysX frame from LIFT Frame 1 through verify_lift.\n")
            handle.write("Focus frames: %s\n" % (V15_FOCUS_FRAMES,))
            handle.write("No robot targets, drives, materials, collision settings, or trajectories are changed by V15.1 logging.\n")
            handle.write("LIFT BASELINE\n")
            handle.write("  Cube USD XYZ (m): %s\n" % (tuple(np.round(start_usd, 8)),))
            handle.write("  Cube PhysX XYZ (m): %s\n" % (tuple(np.round(start_physx, 8)),))
            handle.write("  Cube linear velocity (m/s): %s\n" % (tuple(np.round(velocity_start, 8)),))
            handle.write("  TCP XYZ (m): %s\n\n" % (tuple(np.round(start_tcp, 8)),))
            handle.flush()
        state["v15_log_initialized"] = True
        state["v15_log_path"] = V15_LIFT_LOG_PATH
        print("[V15.1 LOG] Fresh complete LIFT log initialized:", V15_LIFT_LOG_PATH)
    except Exception as exc:
        state["v15_log_initialized"] = False
        state["v15_log_error"] = "%s: %s" % (type(exc).__name__, exc)
        print("[V15.1 LOG ERROR] Could not initialize persistent LIFT log:", state["v15_log_error"])


def _v15_append_lift_log(payload):
    """Append and flush text immediately so earlier frames survive console truncation."""
    if not state.get("v15_log_initialized", False):
        return False
    try:
        with open(state["v15_log_path"], "a", encoding="utf-8") as handle:
            handle.write(payload)
            if not payload.endswith("\n"):
                handle.write("\n")
            handle.flush()
        return True
    except Exception as exc:
        state["v15_log_error"] = "%s: %s" % (type(exc).__name__, exc)
        print("[V15.1 LOG ERROR] Append failed:", state["v15_log_error"])
        return False


def _v15_finalize_lift_log():
    """Write a frame-continuity audit and final sample count to the persistent log."""
    samples = state.get("lift_samples", [])
    frames = [int(item.get("frame", -1)) for item in samples]
    last_frame = max(frames) if frames else 0
    present = set(frames)
    missing = [frame for frame in range(1, last_frame + 1) if frame not in present]
    focus_status = {
        frame: (frame in present) for frame in V15_FOCUS_FRAMES
    }
    footer = (
        "\n[V15.1 CAPTURE AUDIT]\n"
        "  samples=%d first_frame=%s last_frame=%s\n"
        "  missing_frames=%s\n"
        "  focus_frame_present=%s\n"
        "  contact geometry records are emitted for every frame; zero-contact frames explicitly report count=0 and empty record lists.\n"
        % (len(samples), min(frames) if frames else None, last_frame, missing, focus_status)
    )
    ok = _v15_append_lift_log(footer)
    print("[V15.1 LOG] Capture audit: samples=%d first=%s last=%s missing=%s focus=%s" % (
        len(samples), min(frames) if frames else None, last_frame, missing, focus_status))
    print("[V15.1 LOG] Persistent complete log:", state.get("v15_log_path", V15_LIFT_LOG_PATH))
    if state.get("v15_log_error"):
        print("[V15.1 LOG] Last write error:", state["v15_log_error"])
    return ok


_old = getattr(builtins, "_openarm_cartesian_pick_place_subscription", None)
if _old is not None:
    _old.unsubscribe()
    builtins._openarm_cartesian_pick_place_subscription = None

state = {
    "phase": "wait_for_play",
    "subscription": None,
    "finished": False,
    "robot": None,
    "joint_indices": None,
    "joint_command_position": None,
    "joint_command_velocity": None,
    "gripper_index": None,
    "gripper_joint_indices": None,
    "dof_names": None,
    "drives": None,
    "gripper_attr": None,
    "gripper_target_position": None,
    "v11_last_drive_targets": None,
    "v11_drive_frame": 0,
    "v12_contact_frame": 0,
    "v12_mimic_metadata": None,
    "v13_close_contact_stable_frames": 0,
    "v13_close_gate_state": {
        "finger1_cube_contact": False,
        "finger2_cube_contact": False,
        "finger1_slow": False,
        "finger2_slow": False,
        "finger1_contact_count": 0,
        "finger2_contact_count": 0,
        "finger1_available": False,
        "finger2_available": False,
        "error": None,
    },
    "v13_close_gate_last_report_time": 0.0,
    "control_dt": 1.0 / 60.0,
    "startup_stable_frames": 0,
    "startup_last_report_time": 0.0,
    "gripper_contact_sensors": {},
    "contact_sensor_interface": None,
    "contact_sensor_prepare_error": None,
    "contact_stable_frames": 0,
    "grasp_geometry_diagnostic_done": False,
    "last_contact_report_time": 0.0,
    "joint_prims": None,
    "tool_body_path": None,
    "start_position": None,
    "start_rotation": None,
    "phase_target_position": None,
    "phase_target_rotation": None,
    "phase_start_position": None,
    "phase_start_rotation": None,
    "cartesian_segment_duration": CARTESIAN_MIN_SEGMENT_SECONDS,
    "phase_time": 0.0,
    "stable_frames": 0,
    "last_time": None,
    "last_report_time": 0.0,
    "cube_initial_position": None,
    "cube_start_z": None,
    "cube_max_lift_z": None,
    "lift_physics_frame": 0,
    "lift_sample_count": 0,
    "lift_start_usd_xyz": None,
    "lift_start_physx_xyz": None,
    "lift_start_tcp_xyz": None,
    "lift_samples": [],
    "lift_last_report": None,
    "v14_previous_contact_impulses": {},
    "v14_lift_start_cube_tcp_offset": None,
    "v14_first_contact_loss_frame": None,
    "v14_first_relative_motion_frame": None,
    "v15_initial_contact_centroids": {},
    "v15_last_contact_centroids": {},
    "v15_contact_geometry_frame_count": 0,
    "v15_log_initialized": False,
    "v15_log_path": None,
    "v15_log_error": None,
    "v16_log_initialized": False,
    "v16_log_path": None,
    "v16_log_error": None,
    "v17_ik_last_log_time": 0.0,
    "v18_last_speed_limit_hit": np.zeros(7, dtype=bool),
    "v18_last_accel_limit_hit": np.zeros(7, dtype=bool),
    "v18_last_requested_velocity": np.zeros(7, dtype=float),
    "v18_last_speed_clipped_velocity": np.zeros(7, dtype=float),
    "v18_last_requested_delta_velocity": np.zeros(7, dtype=float),
    "v18_last_limited_command_velocity": np.zeros(7, dtype=float),
    "v18_speed_limit_hit_count": np.zeros(7, dtype=int),
    "v18_accel_limit_hit_count": np.zeros(7, dtype=int),
    "v18_grasp_joint_last_log_time": 0.0,
    "v18_grasp_joint_log_initialized": False,
    "v18_grasp_joint_log_path": None,
    "v18_prev_log_actual_velocity": None,
    "v18_prev_log_command_velocity": None,
    "v18_prev_log_time": None,
    "v18_grasp_joint_sample_count": 0,
    "v17_gripper_center_world": None,
    "v17_gripper_center_local": None,
    "v17_gripper_center_delta_world": None,
    "v16_physx_frame": 0,
    "v16_sim_time_s": 0.0,
    "v8_previous_cube_velocity": None,
    "v8_previous_cube_angular_velocity": None,
    "v8_previous_tcp_xyz": None,
    "v8_previous_lateral_velocity": None,
    "v8_max_lift_frame": None,
    "lift_contact_loss_first_frame": None,
    "lift_lateral_motion_first_frame": None,
    "table_min": None,
    "table_max": None,
    "release_sample": None,
    "release_clearance_attempted": False,
    "gripper_stable_frames": 0,
    "v9_audit_start": None,
    "v9_phase_audit": [],
    "v9_control_tick": 0,
    "v9_physx_tick": 0,
    "v9_close_target_write_time": None,
    "align_start_deg": None,
    "align_target_deg": None,
    "last_joint_report_time": 0.0,
    "orientation_weight": ROTATION_WEIGHT_M_PER_RAD,
    "orientation_tolerance": ORIENTATION_TOLERANCE_RAD,
    "position_tolerance": POSITION_TOLERANCE_M,
    "waypoint_timeout": MAX_WAYPOINT_SECONDS,
    "vision_camera": None,
    "vision_last_frame_id": None,
    "vision_fresh_frame_count": 0,
    "vision_center_samples": [],
    "vision_wait_elapsed": 0.0,
    "vision_task": None,
    "dynamic_control": None,
    "dynamic_cube_handle": None,
    "dynamic_physics_subscription": None,
    "dynamic_elapsed": 0.0,
    "dynamic_total_elapsed": 0.0,
    "dynamic_stable_frames": 0,
    "dynamic_start_position": None,
    "dynamic_stop_position": None,
    "dynamic_final_position": None,
    "dynamic_error": None,
    "dynamic_log_elapsed": 0.0,
}


def _vec3(value):
    return np.array([float(value[0]), float(value[1]), float(value[2])], dtype=float)


def _normalize(value):
    norm = float(np.linalg.norm(value))
    if norm < 1.0e-10:
        raise RuntimeError("Encountered a zero-length vector while building the Jacobian.")
    return value / norm


def _world_transform(prim_path):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        raise RuntimeError("Missing prim: " + prim_path)
    return UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)


def _world_position(prim_path):
    matrix = _world_transform(prim_path)
    return _vec3(matrix.ExtractTranslation())


def _initialize_vision_camera():
    """Initialize the existing wrist camera and its instance-ID annotator."""
    from omni.isaac.sensor import Camera

    stage = omni.usd.get_context().get_stage()
    camera_prim = stage.GetPrimAtPath(CAMERA_PATH)
    if not camera_prim.IsValid():
        raise RuntimeError("Camera prim not found: " + CAMERA_PATH)

    camera = Camera(
        prim_path=CAMERA_PATH,
        # -1 processes every rendered frame and avoids assuming a fixed
        # relationship between the sensor rate and Kit render-rate setting.
        frequency=-1,
        resolution=(CAMERA_WIDTH, CAMERA_HEIGHT),
    )
    camera.initialize()
    # Attach the depth annotator explicitly. RGB (rgba) and instance-ID
    # segmentation do not include depth unless this annotator is attached.
    camera.add_distance_to_image_plane_to_frame()
    camera.add_instance_id_segmentation_to_frame(
        init_params={"colorize": False}
    )
    state["vision_camera"] = camera
    state["vision_last_frame_id"] = None
    state["vision_fresh_frame_count"] = 0
    state["vision_center_samples"] = []
    print("Vision camera READY:", CAMERA_PATH)
    print("Vision annotator READY: distance_to_image_plane")
    print("Vision annotator READY: instance_id_segmentation")
    # Frame capture is deliberately deferred until the arm reaches PREGRASP.
    # The wrist camera points toward the cube only from that known pose.


def _instance_segmentation_parts(packet):
    """Return segmentation data and labels without assuming info is non-null."""
    if packet is None:
        raise RuntimeError("instance_id_segmentation packet is None.")
    if not isinstance(packet, dict):
        raise RuntimeError(
            "instance_id_segmentation packet has unexpected type: %s"
            % type(packet).__name__
        )
    if "data" not in packet or packet["data"] is None:
        raise RuntimeError(
            "instance_id_segmentation packet has no data array; packet keys=%s"
            % sorted(packet.keys())
        )
    info = packet.get("info")
    if info is None:
        labels = {}
    elif isinstance(info, dict):
        labels = info.get("idToLabels") or {}
        if not isinstance(labels, dict):
            labels = {}
    else:
        labels = {}
    return packet["data"], labels


def _estimate_cube_center_from_frame(frame):
    """Estimate the world-space center of the axis-aligned cube from RGB-D."""
    if not frame or "distance_to_image_plane" not in frame:
        raise RuntimeError("Camera frame has no distance_to_image_plane data.")
    if "instance_id_segmentation" not in frame:
        raise RuntimeError("Camera frame has no instance_id_segmentation data.")
    if frame["distance_to_image_plane"] is None:
        raise RuntimeError("distance_to_image_plane annotator returned None.")

    depth = np.asarray(frame["distance_to_image_plane"], dtype=np.float32)
    packet = frame["instance_id_segmentation"]
    segmentation_data, labels = _instance_segmentation_parts(packet)
    segmentation = np.asarray(segmentation_data)

    expected_shape = (CAMERA_HEIGHT, CAMERA_WIDTH)
    if depth.shape != expected_shape or segmentation.shape != expected_shape:
        raise RuntimeError(
            "Unexpected camera image shapes: depth=%s segmentation=%s"
            % (str(depth.shape), str(segmentation.shape))
        )

    target_ids = [
        int(instance_id)
        for instance_id, label in labels.items()
        if label == CUBE_PATH
    ]
    if not target_ids:
        raise RuntimeError(
            "Target cube is absent from instance_id_segmentation idToLabels: "
            + CUBE_PATH
        )

    # Diagnose segmentation visibility and depth validity separately. A zero
    # intersection can mean that the cube is outside the camera view, that
    # instance IDs do not match the label map, or that its depth is invalid.
    mask = np.isin(segmentation, target_ids)
    mask_pixel_count = int(np.count_nonzero(mask))
    finite_depth = np.isfinite(depth)
    depth_in_range = (
        finite_depth
        & (depth > VISION_DEPTH_MIN_M)
        & (depth < VISION_DEPTH_MAX_M)
    )
    valid = mask & depth_in_range
    pixel_count = int(np.count_nonzero(valid))

    if pixel_count < VISION_MIN_MASK_PIXELS:
        unique_ids = np.unique(segmentation)
        unique_ids_preview = unique_ids[:30].tolist()
        finite_values = depth[finite_depth]
        if finite_values.size:
            depth_min = float(np.min(finite_values))
            depth_max = float(np.max(finite_values))
            depth_median = float(np.median(finite_values))
        else:
            depth_min = depth_max = depth_median = None
        if mask_pixel_count:
            target_depth_values = depth[mask & finite_depth]
            if target_depth_values.size:
                target_depth_min = float(np.min(target_depth_values))
                target_depth_max = float(np.max(target_depth_values))
                target_depth_median = float(np.median(target_depth_values))
            else:
                target_depth_min = target_depth_max = target_depth_median = None
            target_finite_count = int(np.count_nonzero(mask & finite_depth))
            target_in_range_count = int(np.count_nonzero(mask & depth_in_range))
        else:
            target_depth_min = target_depth_max = target_depth_median = None
            target_finite_count = 0
            target_in_range_count = 0
        raise RuntimeError(
            "Too few valid cube pixels: %d (minimum %d). "
            "Vision mask diagnostics: target_ids=%s, mask_pixels=%d, "
            "target_finite_depth_pixels=%d, target_in_range_depth_pixels=%d, "
            "global_finite_depth_pixels=%d, global_depth_min/median/max=%s, "
            "target_depth_min/median/max=%s, segmentation_dtype=%s, "
            "segmentation_unique_ids=%s, idToLabels=%s"
            % (
                pixel_count,
                VISION_MIN_MASK_PIXELS,
                str(target_ids),
                mask_pixel_count,
                target_finite_count,
                target_in_range_count,
                int(np.count_nonzero(finite_depth)),
                str((depth_min, depth_median, depth_max)),
                str((target_depth_min, target_depth_median, target_depth_max)),
                str(segmentation.dtype),
                str(unique_ids_preview),
                str(labels),
            )
        )

    v_all, u_all = np.where(valid)
    stride = max(1, int(VISION_PIXEL_STRIDE))
    u = u_all[::stride].astype(np.float64)
    v = v_all[::stride].astype(np.float64)
    z = depth[v.astype(int), u.astype(int)].astype(np.float64)

    # Optical camera coordinates: +X right, +Y down, +Z forward.
    camera_points = np.column_stack((
        (u - CAMERA_CX) * z / CAMERA_FX,
        (v - CAMERA_CY) * z / CAMERA_FY,
        z,
    ))

    # USD camera coordinates: +X right, +Y up, camera looks along -Z.
    camera_points[:, 1] *= -1.0
    camera_points[:, 2] *= -1.0

    camera_matrix = _world_transform(CAMERA_PATH)
    camera_position = _vec3(camera_matrix.ExtractTranslation())
    camera_rotation = Gf.Transform(camera_matrix).GetRotation()
    rotation_matrix = np.column_stack((
        _vec3(camera_rotation.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))),
        _vec3(camera_rotation.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0))),
        _vec3(camera_rotation.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))),
    ))
    world_points = camera_position[None, :] + (rotation_matrix @ camera_points.T).T

    finite = np.all(np.isfinite(world_points), axis=1)
    world_points = world_points[finite]
    if len(world_points) < VISION_MIN_MASK_PIXELS // stride:
        raise RuntimeError("Too few finite world-space points from cube depth mask.")

    # Estimate each world axis independently. When the camera has a meaningful
    # component along an axis, infer the cube center from that visible face.
    # For near-tangential axes, use the midpoint of the robust point-cloud span.
    cloud_center = np.median(world_points, axis=0)
    view_direction = camera_position - cloud_center
    view_norm = float(np.linalg.norm(view_direction))
    if view_norm < 1.0e-8:
        raise RuntimeError("Camera is coincident with the estimated cube point cloud.")
    view_direction /= view_norm

    lower = np.quantile(world_points, 0.05, axis=0)
    upper = np.quantile(world_points, 0.95, axis=0)
    estimated_center = cloud_center.copy()
    visible_faces = []
    for axis in range(3):
        if abs(view_direction[axis]) > 0.25:
            if view_direction[axis] > 0.0:
                visible_face = float(upper[axis])
                estimated_center[axis] = visible_face - CUBE_SIZE_M * 0.5
            else:
                visible_face = float(lower[axis])
                estimated_center[axis] = visible_face + CUBE_SIZE_M * 0.5
            visible_faces.append((axis, visible_face))
        else:
            estimated_center[axis] = 0.5 * (lower[axis] + upper[axis])

    print("Vision target instance IDs:", target_ids)
    print("Vision valid target pixels:", pixel_count)
    print("Vision sampled 3D points:", len(world_points))
    print("Vision camera world position (m):", tuple(np.round(camera_position, 5)))
    print("Vision visible faces (axis, coordinate m):", visible_faces)
    print("Vision estimated cube center (m):", tuple(np.round(estimated_center, 5)))
    return estimated_center


def _lock_visual_target_from_frame(frame):
    """Lock the target and transition to startup settling after fresh frames."""
    center = _estimate_cube_center_from_frame(frame)
    _v16_capture_vision_center(center, frame)
    state["cube_initial_position"] = center.copy()
    state["cube_start_z"] = float(center[2])

    current_tcp, _ = _tool_pose()
    start_clearance = float(np.linalg.norm(current_tcp - center))
    print("Visual TCP-to-cube distance (m): %.4f" % start_clearance)
    if start_clearance < MIN_START_TCP_CLEARANCE_M:
        raise RuntimeError(
            "Startup blocked: visually estimated TCP-to-cube distance is %.3f m. "
            "Stop the timeline and move/reset the arm to a clear pose before rerunning."
            % start_clearance
        )

    actual = np.asarray(
        state["robot"].get_joint_positions(state["joint_indices"]), dtype=float
    )
    state["align_start_deg"] = np.degrees(actual)
    _sync_joint_trajectory_to_measurement()
    print("Visual target locked; cube center (m):", tuple(np.round(center, 5)))
    print("PREGRASP camera localization complete; preparing visual Cartesian waypoints.")
    _prepare_cartesian_waypoints()


async def _capture_fresh_vision_frames():
    """Advance Kit asynchronously and report why fresh camera frames are unavailable."""
    camera = state["vision_camera"]
    if camera is None:
        _stop("Vision capture failed: camera was not initialized.")
        return

    app = omni.kit.app.get_app()
    start_time = time.perf_counter()
    last_frame_id = None
    fresh_count = 0
    diagnostics = {
        "kit_updates": 0,
        "empty_frames": 0,
        "frames_without_depth": 0,
        "frames_without_instance_segmentation": 0,
        "invalid_instance_segmentation_packets": 0,
        "frames_without_cube_label": 0,
        "repeated_frame_ids": 0,
        "new_frame_ids": 0,
        "frames_with_invalid_cube_mask_or_depth": 0,
        "last_valid_cube_pixels": 0,
    }
    last_frame_keys = []
    last_frame_id_seen = None
    last_labels = []
    last_packet_type = None
    last_packet_keys = []
    last_info_type = None

    try:
        while state["phase"] == "vision_wait" and not state["finished"]:
            if time.perf_counter() - start_time > VISION_FRAME_TIMEOUT_SECONDS:
                raise RuntimeError(
                    "Vision frame timeout. Diagnostics: %s; last frame keys=%s; "
                    "last frame id=%s; packet_type=%s; packet_keys=%s; "
                    "info_type=%s; last segmentation labels=%s."
                    % (
                        diagnostics, last_frame_keys, last_frame_id_seen,
                        last_packet_type, last_packet_keys, last_info_type,
                        last_labels[:20],
                    )
                )

            await app.next_update_async()
            diagnostics["kit_updates"] += 1
            frame = camera.get_current_frame()
            if not frame:
                diagnostics["empty_frames"] += 1
                continue

            last_frame_keys = sorted(list(frame.keys()))
            if "distance_to_image_plane" not in frame:
                diagnostics["frames_without_depth"] += 1
                continue
            if "instance_id_segmentation" not in frame:
                diagnostics["frames_without_instance_segmentation"] += 1
                continue

            packet = frame["instance_id_segmentation"]
            last_packet_type = type(packet).__name__
            last_packet_keys = sorted(packet.keys()) if isinstance(packet, dict) else []
            info = packet.get("info") if isinstance(packet, dict) else None
            last_info_type = type(info).__name__
            try:
                segmentation_data, labels = _instance_segmentation_parts(packet)
            except Exception:
                diagnostics["invalid_instance_segmentation_packets"] += 1
                continue
            last_labels = list(labels.values())
            target_ids = [int(instance_id) for instance_id, label in labels.items() if label == CUBE_PATH]
            if not target_ids:
                diagnostics["frames_without_cube_label"] += 1
                continue

            # Do not count a newly rendered frame as usable until both the
            # target instance mask and its depth pixels are actually present.
            depth_array = np.asarray(frame["distance_to_image_plane"], dtype=np.float32)
            segmentation_array = np.asarray(segmentation_data)
            if depth_array.shape != (CAMERA_HEIGHT, CAMERA_WIDTH) or segmentation_array.shape != (CAMERA_HEIGHT, CAMERA_WIDTH):
                diagnostics["frames_with_invalid_cube_mask_or_depth"] += 1
                continue
            target_mask = np.isin(segmentation_array, target_ids)
            valid_target_pixels = target_mask & np.isfinite(depth_array)
            valid_target_pixels &= (depth_array > VISION_DEPTH_MIN_M) & (depth_array < VISION_DEPTH_MAX_M)
            valid_pixel_count = int(np.count_nonzero(valid_target_pixels))
            diagnostics["last_valid_cube_pixels"] = valid_pixel_count

            # Temporary raw camera diagnostics. These inspect the actual image
            # buffers before the minimum-valid-pixel filter rejects the frame.
            if diagnostics["kit_updates"] == 1 or diagnostics["kit_updates"] % 120 == 0:
                rgba_array = np.asarray(frame.get("rgba", []))
                finite_depth = depth_array[np.isfinite(depth_array)]
                unique_segmentation_ids = np.unique(segmentation_array)
                cube_mask_pixels = int(np.count_nonzero(target_mask))

                print("\n========== RAW CAMERA DIAGNOSTICS ==========")
                print("Kit update:", diagnostics["kit_updates"])
                print("Rendering frame:", frame.get("rendering_frame"))
                print("Rendering time:", frame.get("rendering_time"))
                print("RGBA shape:", rgba_array.shape)
                if rgba_array.size:
                    print(
                        "RGBA min/max/mean:",
                        float(np.min(rgba_array)),
                        float(np.max(rgba_array)),
                        float(np.mean(rgba_array)),
                    )
                print("Depth shape:", depth_array.shape)
                print("Depth finite pixels:", int(finite_depth.size))
                if finite_depth.size:
                    print(
                        "Depth min/median/max:",
                        float(np.min(finite_depth)),
                        float(np.median(finite_depth)),
                        float(np.max(finite_depth)),
                    )
                print("Segmentation shape:", segmentation_array.shape)
                print("Segmentation unique IDs:", unique_segmentation_ids[:30].tolist())
                print("Cube target IDs:", target_ids)
                print("Cube mask pixels:", cube_mask_pixels)
                print("Cube valid pixels:", valid_pixel_count)
                print("============================================\n")

            if valid_pixel_count < VISION_MIN_MASK_PIXELS:
                diagnostics["frames_with_invalid_cube_mask_or_depth"] += 1
                continue

            frame_id = frame.get("rendering_frame")
            if frame_id is None:
                frame_id = frame.get("rendering_time")
            last_frame_id_seen = frame_id
            if frame_id is None:
                raise RuntimeError(
                    "Camera returned RGB-D and target segmentation but no rendering_frame "
                    "or rendering_time identifier. Frame keys=%s" % last_frame_keys
                )
            if frame_id == last_frame_id:
                diagnostics["repeated_frame_ids"] += 1
                continue

            last_frame_id = frame_id
            diagnostics["new_frame_ids"] += 1
            fresh_count += 1
            state["vision_fresh_frame_count"] = fresh_count
            print(
                "Vision frame received: id=%s fresh=%d/%d depth_shape=%s segmentation_shape=%s"
                % (
                    str(frame_id), fresh_count, VISION_REQUIRED_FRESH_FRAMES,
                    str(np.asarray(frame["distance_to_image_plane"]).shape),
                    str(np.asarray(segmentation_data).shape),
                )
            )
            if fresh_count < VISION_REQUIRED_FRESH_FRAMES:
                continue

            _lock_visual_target_from_frame(frame)
            return

    except Exception as exc:
        import traceback
        print("\n" + "=" * 70)
        print("VISION CAPTURE FULL TRACEBACK")
        print("=" * 70)
        traceback.print_exc()
        print("Current phase:", state.get("phase"))
        print("Robot object:", repr(state.get("robot")))
        print("=" * 70)
        if not state["finished"]:
            _stop("VISION CAPTURE ERROR: %s: %s" % (type(exc).__name__, exc))


def _set_gripper_target(target_position):
    """Slew the finger drive target toward its endpoint at a limited rate."""
    target_position = float(target_position)
    current = float(state["gripper_target_position"])
    dt = min(max(float(state["control_dt"]), 0.0), 0.05)
    rate = GRIPPER_OPEN_TARGET_RATE_M_S if target_position > current else GRIPPER_CLOSE_TARGET_RATE_M_S
    max_step = rate * dt
    delta = target_position - current
    if abs(delta) > max_step:
        target_position = current + np.sign(delta) * max_step
    state["gripper_target_position"] = target_position
    state["gripper_attr"].Set(target_position)


def _sync_joint_trajectory_to_measurement():
    """Start the next trajectory from measured joint velocity."""
    actual_position = np.asarray(
        state["robot"].get_joint_positions(state["joint_indices"]), dtype=float
    )
    actual_velocity = np.asarray(
        state["robot"].get_joint_velocities(), dtype=float
    )[state["joint_indices"]]
    state["joint_command_position"] = actual_position.copy()
    state["joint_command_velocity"] = np.clip(
        actual_velocity, -MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_VELOCITY_RAD_S
    )


def _advance_joint_command(target_position, dt):
    """Advance a continuous command position under joint speed/acceleration limits."""
    dt = min(max(float(dt), 1.0e-4), 0.05)
    target_position = np.asarray(target_position, dtype=float)
    desired_velocity = (target_position - state["joint_command_position"]) / dt
    limited_velocity = _limit_joint_velocity(desired_velocity, dt)
    state["joint_command_position"] += limited_velocity * dt
    return state["joint_command_position"].copy()


def _limit_joint_velocity(desired_velocity, dt):
    """Apply the existing limits unchanged and record which joints were clipped."""
    dt = min(max(float(dt), 1.0e-4), 0.05)
    requested_velocity = np.asarray(desired_velocity, dtype=float)
    speed_clipped = np.clip(
        requested_velocity, -MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_VELOCITY_RAD_S
    )
    speed_hit = np.abs(requested_velocity - speed_clipped) > V18_LIMIT_EPS_RAD
    previous = state["joint_command_velocity"]
    max_delta_v = MAX_JOINT_ACCELERATION_RAD_S2 * dt
    requested_delta_v = speed_clipped - previous
    accel_clipped_delta = np.clip(requested_delta_v, -max_delta_v, max_delta_v)
    accel_hit = np.abs(requested_delta_v - accel_clipped_delta) > V18_LIMIT_EPS_RAD
    limited = previous + accel_clipped_delta
    limited = np.clip(limited, -MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_VELOCITY_RAD_S)

    # Diagnostics only: do not feed these flags back into the command path.
    if state.get("phase") == "grasp":
        state["v18_last_requested_velocity"] = requested_velocity.copy()
        state["v18_last_speed_clipped_velocity"] = speed_clipped.copy()
        state["v18_last_requested_delta_velocity"] = requested_delta_v.copy()
        state["v18_last_limited_command_velocity"] = limited.copy()
        state["v18_last_speed_limit_hit"] = np.asarray(speed_hit, dtype=bool)
        state["v18_last_accel_limit_hit"] = np.asarray(accel_hit, dtype=bool)
        state["v18_speed_limit_hit_count"] = state.get("v18_speed_limit_hit_count", np.zeros(7, dtype=int)) + speed_hit.astype(int)
        state["v18_accel_limit_hit_count"] = state.get("v18_accel_limit_hit_count", np.zeros(7, dtype=int)) + accel_hit.astype(int)
    else:
        state["v18_last_speed_limit_hit"] = np.zeros(7, dtype=bool)
        state["v18_last_accel_limit_hit"] = np.zeros(7, dtype=bool)
    state["joint_command_velocity"] = limited
    return limited


def _rotation_matrix(matrix):
    # Gf uses row-vector transforms; transpose its basis for NumPy column vectors.
    return np.array([[float(matrix[j][i]) for j in range(3)] for i in range(3)], dtype=float)


def _interpolate_rotation(start, end, amount):
    """Interpolate two rotation matrices along the shortest axis-angle arc."""
    relative = start.T @ end
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1.0e-7:
        return start.copy()
    if abs(np.sin(angle)) < 1.0e-6:
        # Near 180 degrees, use the diagonal terms for a numerically stable axis.
        axis = np.sqrt(np.maximum((np.diag(relative) + 1.0) * 0.5, 0.0))
        axis[1] = np.copysign(axis[1], relative[0, 1] + relative[1, 0])
        axis[2] = np.copysign(axis[2], relative[0, 2] + relative[2, 0])
    else:
        axis = np.array([
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ], dtype=float) / (2.0 * np.sin(angle))
    axis = _normalize(axis)
    scaled_angle = angle * float(np.clip(amount, 0.0, 1.0))
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    step = np.eye(3) + np.sin(scaled_angle) * skew + (1.0 - np.cos(scaled_angle)) * (skew @ skew)
    return start @ step


def _rotation_error(target, current):
    return 0.5 * (
        np.cross(current[:, 0], target[:, 0])
        + np.cross(current[:, 1], target[:, 1])
        + np.cross(current[:, 2], target[:, 2])
    )


def _joint_world_axis_and_origin(joint_prim):
    rel0 = joint_prim.GetRelationship("physics:body0")
    bodies = rel0.GetTargets() if rel0 else []
    if not bodies:
        raise RuntimeError("Joint has no physics:body0: " + str(joint_prim.GetPath()))
    body_matrix = _world_transform(str(bodies[0]))

    joint_api = UsdPhysics.RevoluteJoint(joint_prim)
    axis_value = joint_api.GetAxisAttr().Get()
    if isinstance(axis_value, str):
        axis_map = {
            "X": np.array([1.0, 0.0, 0.0]),
            "Y": np.array([0.0, 1.0, 0.0]),
            "Z": np.array([0.0, 0.0, 1.0]),
        }
        axis_token = axis_value.upper()
        if axis_token not in axis_map:
            raise RuntimeError("Unsupported revolute joint axis: " + axis_value)
        axis_local = axis_map[axis_token]
    else:
        axis_local = _vec3(axis_value)

    local_pos = joint_api.GetLocalPos0Attr().Get()
    local_rot = joint_api.GetLocalRot0Attr().Get()
    if local_pos is None or local_rot is None:
        raise RuntimeError("Incomplete joint frame: " + str(joint_prim.GetPath()))
    rotated_axis = local_rot.Transform(Gf.Vec3f(*axis_local.tolist()))
    world_axis = _normalize(_vec3(body_matrix.TransformDir(rotated_axis)))
    world_origin = _vec3(body_matrix.Transform(Gf.Vec3d(*_vec3(local_pos).tolist())))
    return world_axis, world_origin


def _tool_pose():
    matrix = _world_transform(state["tool_body_path"])
    offset = Gf.Vec3d(*TOOL_OFFSET_IN_LINK7_M.tolist())
    return _vec3(matrix.Transform(offset)), _rotation_matrix(matrix)


def _estimate_tool_offset_from_fingers(stage):
    """Return a legacy AABB-based candidate offset without applying it."""
    finger_centers = []
    for finger_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        path = ARM_ROOT + "/joints/" + finger_name
        joint_prim = stage.GetPrimAtPath(path)
        if not joint_prim.IsValid():
            raise RuntimeError("Cannot estimate TCP: finger joint missing: " + path)
        relationship = joint_prim.GetRelationship("physics:body1")
        bodies = relationship.GetTargets() if relationship else []
        if not bodies:
            raise RuntimeError("Cannot estimate TCP: no child link on " + path)
        finger_prim = stage.GetPrimAtPath(str(bodies[0]))
        if not finger_prim.IsValid():
            raise RuntimeError("Cannot find finger child body: " + str(bodies[0]))

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        world_range = cache.ComputeWorldBound(finger_prim).ComputeAlignedRange()
        if world_range.IsEmpty():
            center = _world_position(str(bodies[0]))
        else:
            center = 0.5 * (_vec3(world_range.GetMin()) + _vec3(world_range.GetMax()))
        if not np.all(np.isfinite(center)):
            raise RuntimeError("Non-finite finger bound for " + str(bodies[0]))
        finger_centers.append(center)

    center_world = 0.5 * (finger_centers[0] + finger_centers[1])
    link7_world = _world_transform(state["tool_body_path"])
    local_center = link7_world.GetInverse().Transform(Gf.Vec3d(*center_world.tolist()))
    candidate_offset = _vec3(local_center)
    print("Legacy finger-link AABB candidate center (world m):", tuple(np.round(center_world, 4)))
    print("Legacy candidate TCP offset in link7 (m; NOT APPLIED):", tuple(np.round(candidate_offset, 4)))
    return candidate_offset



# V17: geometric gripper-center calibration and read-only IK diagnostics.
# Calibration is intentionally REPORT-ONLY: it does not overwrite the
# configured TOOL_OFFSET_IN_LINK7_M or alter any waypoint/drive/physics value.
V17_SURFACE_BAND_M = 0.0015
V17_IK_LOG_INTERVAL_S = 1.0
V18_GRASP_JOINT_LOG_INTERVAL_S = 0.25
V18_LIMIT_EPS_RAD = 1.0e-8


def _v17_mesh_world_points(stage, body_path):
    """Collect collision-mesh vertices in world coordinates below a finger body."""
    body = stage.GetPrimAtPath(body_path)
    if not body or not body.IsValid():
        raise RuntimeError("V17 finger body is missing: " + str(body_path))

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    collision_meshes = []
    fallback_meshes = []

    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if not points:
            continue

        world = cache.GetLocalToWorldTransform(prim)
        transformed = np.asarray([
            _vec3(world.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2]))))
            for p in points
        ], dtype=float)
        if transformed.size == 0 or not np.all(np.isfinite(transformed)):
            continue

        fallback_meshes.append((str(prim.GetPath()), transformed))
        current = prim
        collision_enabled = False
        while current and current.IsValid() and current.GetPath() != body.GetPath().GetParentPath():
            api = UsdPhysics.CollisionAPI(current)
            if api:
                enabled_attr = api.GetCollisionEnabledAttr()
                collision_enabled = enabled_attr.Get() is not False
                if collision_enabled:
                    break
            current = current.GetParent()
        if collision_enabled:
            collision_meshes.append((str(prim.GetPath()), transformed))

    selected = collision_meshes if collision_meshes else fallback_meshes
    if not selected:
        raise RuntimeError("No readable mesh vertices below finger body " + str(body_path))
    return np.concatenate([item[1] for item in selected], axis=0), [item[0] for item in selected], bool(collision_meshes)


def _v18_convex_hull_2d(points):
    """Return a counter-clockwise 2-D convex hull using the monotonic chain."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise RuntimeError("V18 requires at least three 2-D support points")
    unique = sorted(set((float(p[0]), float(p[1])) for p in pts))
    if len(unique) < 3:
        raise RuntimeError("V18 support points are collinear or duplicated")

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1.0e-14:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1.0e-14:
            upper.pop()
        upper.append(point)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=float)
    if len(hull) < 3:
        raise RuntimeError("V18 convex hull has fewer than three vertices")
    return hull


def _v18_polygon_area_centroid(hull):
    """Return polygon area and area centroid for a 2-D convex polygon."""
    x = hull[:, 0]
    y = hull[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    twice_area = float(np.sum(cross))
    if abs(twice_area) <= 1.0e-16:
        raise RuntimeError("V18 support polygon has negligible area")
    cx = float(np.sum((x + x_next) * cross) / (3.0 * twice_area))
    cy = float(np.sum((y + y_next) * cross) / (3.0 * twice_area))
    return abs(twice_area) * 0.5, np.array([cx, cy], dtype=float)


def _v18_support_surface_geometry(points_world, inward_axis, support_projection, select_max):
    """Compute the planar convex-hull area centroid of one inward support face."""
    points = np.asarray(points_world, dtype=float)
    projection = points @ inward_axis
    band = float(V17_SURFACE_BAND_M)
    if select_max:
        selected = points[projection >= float(support_projection) - band]
    else:
        selected = points[projection <= float(support_projection) + band]
    if len(selected) < 3:
        raise RuntimeError("V18 inward support surface has fewer than three points")

    # Construct a stable orthonormal basis in the plane perpendicular to the jaw axis.
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, inward_axis))) > 0.90:
        reference = np.array([0.0, 1.0, 0.0])
    basis_u = _normalize(np.cross(inward_axis, reference))
    basis_v = _normalize(np.cross(inward_axis, basis_u))
    if basis_u is None or basis_v is None:
        raise RuntimeError("V18 cannot construct support-plane basis")

    projected_2d = np.column_stack((selected @ basis_u, selected @ basis_v))
    hull = _v18_convex_hull_2d(projected_2d)
    area, centroid_2d = _v18_polygon_area_centroid(hull)
    centroid_world = (
        centroid_2d[0] * basis_u
        + centroid_2d[1] * basis_v
        + float(support_projection) * inward_axis
    )
    return {
        "centroid_world": centroid_world,
        "area_m2": float(area),
        "selected_point_count": int(len(selected)),
        "convex_hull_face_vertex_count": int(len(hull)),
        "support_projection_m": float(support_projection),
        "mesh_vertex_count": int(len(points)),
        "band_m": band,
    }


def _v18_calibrate_gripper_center(stage):
    """Report area-centroid gripping geometry; never changes the configured TCP."""
    finger_body_paths = []
    for finger_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        joint = stage.GetPrimAtPath(ARM_ROOT + "/joints/" + finger_name)
        rel = joint.GetRelationship("physics:body1") if joint and joint.IsValid() else None
        targets = rel.GetTargets() if rel else []
        if not targets:
            raise RuntimeError("V18 cannot resolve finger child body for " + finger_name)
        finger_body_paths.append(str(targets[0]))

    p1, meshes1, collision1 = _v17_mesh_world_points(stage, finger_body_paths[0])
    p2, meshes2, collision2 = _v17_mesh_world_points(stage, finger_body_paths[1])
    c1 = np.mean(p1, axis=0)
    c2 = np.mean(p2, axis=0)
    axis = _normalize(c2 - c1)
    if axis is None or not np.all(np.isfinite(axis)):
        raise RuntimeError("V18 cannot determine the finger-to-finger axis")

    proj1 = p1 @ axis
    proj2 = p2 @ axis
    inner1 = float(np.max(proj1))
    inner2 = float(np.min(proj2))
    surface1 = _v18_support_surface_geometry(p1, axis, inner1, True)
    surface2 = _v18_support_surface_geometry(p2, axis, inner2, False)
    face_center1 = surface1["centroid_world"]
    face_center2 = surface2["centroid_world"]
    center_world = 0.5 * (face_center1 + face_center2)

    link7_world = _world_transform(state["tool_body_path"])
    inv_link7 = link7_world.GetInverse()
    center_local = _vec3(inv_link7.Transform(Gf.Vec3d(*center_world.tolist())))
    face1_local = _vec3(inv_link7.Transform(Gf.Vec3d(*face_center1.tolist())))
    face2_local = _vec3(inv_link7.Transform(Gf.Vec3d(*face_center2.tolist())))
    configured_world, _ = _tool_pose()
    delta_world = center_world - configured_world
    delta_local = center_local - TOOL_OFFSET_IN_LINK7_M

    print("\n" + "=" * 78)
    print("V18 GEOMETRIC GRIPPING-CENTER CALIBRATION (READ-ONLY)")
    print("  F1 body:", finger_body_paths[0], "meshes:", len(meshes1), "collision-filtered:", collision1)
    print("  F2 body:", finger_body_paths[1], "meshes:", len(meshes2), "collision-filtered:", collision2)
    print("  inward jaw axis world:", tuple(np.round(axis, 7)))
    for label, surface, local in (("F1", surface1, face1_local), ("F2", surface2, face2_local)):
        print("  %s inward support centroid world (m):" % label, tuple(np.round(surface["centroid_world"], 7)))
        print("  %s inward support centroid link7-local (m):" % label, tuple(np.round(local, 7)))
        print("  %s support area (m^2): %.9e | selected_points=%d hull_vertices=%d | support_plane=%.7f m" % (
            label, surface["area_m2"], surface["selected_point_count"],
            surface["convex_hull_face_vertex_count"], surface["support_projection_m"]))
        print("  %s source meshes=%s collision_filtered=%s" % (
            label, (meshes1 if label == "F1" else meshes2), (collision1 if label == "F1" else collision2)))
    print("  geometric midpoint world (m):", tuple(np.round(center_world, 7)))
    print("  geometric midpoint link7-local (m):", tuple(np.round(center_local, 7)))
    print("  configured TCP offset link7-local (m):", tuple(np.round(TOOL_OFFSET_IN_LINK7_M, 7)))
    print("  midpoint minus configured TCP offset link7-local (mm):", tuple(np.round(delta_local * 1000.0, 3)))
    print("  midpoint minus configured TCP position world (mm):", tuple(np.round(delta_world * 1000.0, 3)))
    print("  offset discrepancy norm (mm): %.3f" % (float(np.linalg.norm(delta_world)) * 1000.0))
    print("  NOTE: report only. TOOL_OFFSET_IN_LINK7_M remains unchanged; no automatic correction is applied.")
    print("=" * 78 + "\n")

    state["v17_gripper_center_world"] = center_world.copy()
    state["v17_gripper_center_local"] = center_local.copy()
    state["v17_gripper_center_delta_world"] = delta_world.copy()
    state["v18_gripper_surface_f1"] = surface1
    state["v18_gripper_surface_f2"] = surface2
    state["v18_gripper_surface_f1_local"] = face1_local.copy()
    state["v18_gripper_surface_f2_local"] = face2_local.copy()
    state["v18_gripper_center_delta_local"] = delta_local.copy()
    return center_world, center_local


def _v17_log_ik_diagnostics(jacobian, weighted_jacobian, position_error,
                            orientation_error, delta_q, now):
    """Read-only conditioning and task-space diagnostics for the current IK solve."""
    last = state.get("v17_ik_last_log_time", 0.0)
    if now - last < V17_IK_LOG_INTERVAL_S:
        return
    state["v17_ik_last_log_time"] = now

    try:
        singular_values = np.linalg.svd(weighted_jacobian, compute_uv=False)
        sigma_max = float(np.max(singular_values)) if len(singular_values) else 0.0
        sigma_min = float(np.min(singular_values)) if len(singular_values) else 0.0
        condition = (sigma_max / sigma_min) if sigma_min > 1.0e-12 else float("inf")
        manipulability = float(np.prod(singular_values))
        rank = int(np.linalg.matrix_rank(weighted_jacobian, tol=1.0e-8))
        task_error = np.concatenate((position_error,
                                     state["orientation_weight"] * orientation_error))
        achieved = weighted_jacobian @ delta_q
        residual = task_error - achieved
        print(
            "V17 IK DIAG phase=%s rank=%d sigma=[%s] cond=%s manipulability=%.6e "
            "pos_err=%.6f m rot_err=%.6f rad dq_norm=%.6f rad "
            "task_residual=%.6f" % (
                state.get("phase"), rank,
                ",".join("%.4e" % x for x in singular_values),
                ("inf" if not np.isfinite(condition) else "%.4e" % condition),
                manipulability, float(np.linalg.norm(position_error)),
                float(np.linalg.norm(orientation_error)),
                float(np.linalg.norm(delta_q)), float(np.linalg.norm(residual))
            )
        )
    except Exception as exc:
        print("V17 IK DIAG unavailable:", repr(exc))


def _build_jacobian(tool_position):
    jacobian = np.zeros((6, 7), dtype=float)
    for index, joint_prim in enumerate(state["joint_prims"]):
        axis, origin = _joint_world_axis_and_origin(joint_prim)
        jacobian[:3, index] = np.cross(axis, tool_position - origin)
        jacobian[3:, index] = axis
    return jacobian


def _table_contains_cube(position):
    half = CUBE_SIZE_M * 0.5
    return (
        state["table_min"][0] + half <= position[0] <= state["table_max"][0] - half
        and state["table_min"][1] + half <= position[1] <= state["table_max"][1] - half
        and state["table_max"][2] - 0.025 <= position[2] <= state["table_max"][2] + 0.12
    )


def _configure_gripper_contact_sensors(stage):
    """Enable PhysX contact reports on each finger rigid body."""
    from isaacsim.sensors.physics import _sensor

    finger_reports = {}
    contact_interface = _sensor.acquire_contact_sensor_interface()
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        joint_path = ARM_ROOT + "/joints/" + joint_name
        joint_prim = stage.GetPrimAtPath(joint_path)
        relationship = joint_prim.GetRelationship("physics:body1") if joint_prim.IsValid() else None
        body_paths = relationship.GetTargets() if relationship else []
        if not body_paths:
            raise RuntimeError("Cannot attach contact sensor; finger joint has no child body: " + joint_path)

        body_path = str(body_paths[0])
        sensor_path = body_path + "/grasp_contact_sensor"
        body_prim = stage.GetPrimAtPath(body_path)
        if not body_prim.IsValid() or not body_prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError("Finger child is not a rigid body for contact reporting: " + body_path)
        # Remove the wrapper-based sensor prim created by the previous version.
        if stage.GetPrimAtPath(sensor_path).IsValid():
            stage.RemovePrim(Sdf.Path(sensor_path))
        PhysxSchema.PhysxContactReportAPI.Apply(body_prim)
        finger_reports[joint_name] = {"body_path": body_path}
        print("Finger contact report READY:", body_path)

    state["gripper_contact_sensors"] = finger_reports
    state["contact_sensor_interface"] = contact_interface


def _finger_contacts_cube(joint_name):
    """Use the current rigid-body contact report to find this finger's cube contact."""
    entry = state["gripper_contact_sensors"][joint_name]
    interface = state["contact_sensor_interface"]
    raw_contacts = interface.get_rigid_body_raw_data(entry["body_path"])

    touching_cube = False
    other_bodies = []
    for contact in raw_contacts:
        body0 = interface.decode_body_name(int(contact["body0"]))
        body1 = interface.decode_body_name(int(contact["body1"]))
        if body0 == entry["body_path"]:
            other_body = body1
        elif body1 == entry["body_path"]:
            other_body = body0
        else:
            other_body = body0 + " | " + body1
        other_bodies.append(str(other_body))
        if other_body == CUBE_PATH or str(other_body).startswith(CUBE_PATH + "/"):
            touching_cube = True

    return touching_cube, other_bodies


def _raw_contact_field(contact, names):
    """Read a contact field from structured NumPy records, mappings, or objects."""
    available = getattr(getattr(contact, "dtype", None), "names", None) or ()
    available_lookup = {str(field).lower(): field for field in available}
    for name in names:
        if name in available_lookup:
            return contact[available_lookup[name]]
        if isinstance(contact, dict) and name in contact:
            return contact[name]
        try:
            value = getattr(contact, name)
            if value is not None:
                return value
        except Exception:
            pass
    return None


def _structured_xyz(value):
    """Extract x/y/z from a nested NumPy void/structured scalar."""
    names = getattr(getattr(value, "dtype", None), "names", None) or ()
    if not names:
        return None
    lookup = {str(name).lower(): name for name in names}
    for keys in (("x", "y", "z"), ("px", "py", "pz")):
        if all(key in lookup for key in keys):
            try:
                return np.array([float(value[lookup[key]]) for key in keys], dtype=float)
            except Exception:
                pass
    # Some SDK builds wrap the vector in a single nested field.
    if len(names) == 1:
        try:
            return _contact_vector(value[names[0]])
        except Exception:
            return None
    return None


def _contact_vector(value):
    """Convert PhysX vector fields, including nested structured voids, to XYZ."""
    if value is None:
        return None
    structured = _structured_xyz(value)
    if structured is not None and np.all(np.isfinite(structured)):
        return structured
    if isinstance(value, dict):
        lowered = {str(k).lower(): v for k, v in value.items()}
        if all(k in lowered for k in ("x", "y", "z")):
            try:
                return np.array([float(lowered[k]) for k in ("x", "y", "z")], dtype=float)
            except Exception:
                pass
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size >= 3:
            result = arr[:3].astype(float, copy=True)
            return result if np.all(np.isfinite(result)) else None
    except Exception:
        pass
    try:
        result = np.array([float(value.x), float(value.y), float(value.z)], dtype=float)
        return result if np.all(np.isfinite(result)) else None
    except Exception:
        return None


def _contact_scalar(value):
    """Convert scalar-like structured contact fields without raising."""
    if value is None:
        return None
    try:
        if getattr(getattr(value, "dtype", None), "names", None):
            names = value.dtype.names or ()
            if len(names) == 1:
                value = value[names[0]]
        arr = np.asarray(value).reshape(-1)
        if arr.size:
            result = float(arr[0])
            return result if np.isfinite(result) else None
    except Exception:
        pass
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except Exception:
        return None


def _finger_contact_diagnostics(joint_name, dt):
    """Return decoded Cube/Table contact geometry and impulse-derived estimates."""
    entry = state["gripper_contact_sensors"][joint_name]
    interface = state["contact_sensor_interface"]
    raw_contacts = interface.get_rigid_body_raw_data(entry["body_path"])
    result = {"cube": [], "table": [], "field_names": []}
    field_names = getattr(getattr(raw_contacts, "dtype", None), "names", None)
    result["field_names"] = list(field_names or [])
    if raw_contacts is None:
        result["raw_data_unavailable"] = True
        return result

    for contact_index, contact in enumerate(raw_contacts):
        try:
            body0 = interface.decode_body_name(int(contact["body0"]))
            body1 = interface.decode_body_name(int(contact["body1"]))
        except Exception as exc:
            result.setdefault("decode_errors", []).append("record %d: %s" % (contact_index, exc))
            continue
        if body0 == entry["body_path"]:
            other_body = str(body1)
        elif body1 == entry["body_path"]:
            other_body = str(body0)
        else:
            continue

        target = None
        if other_body == CUBE_PATH or other_body.startswith(CUBE_PATH + "/"):
            target = "cube"
        elif other_body == TABLE_PATH or other_body.startswith(TABLE_PATH + "/"):
            target = "table"
        if target is None:
            continue

        point_raw = _raw_contact_field(contact, ("position", "point", "contact_position", "pos"))
        normal_raw = _raw_contact_field(contact, ("normal", "contact_normal", "n"))
        impulse_raw = _raw_contact_field(contact, ("impulse", "contact_impulse"))
        separation_raw = _raw_contact_field(contact, ("separation", "distance"))
        point = _contact_vector(point_raw)
        normal = _contact_vector(normal_raw)
        impulse = _contact_vector(impulse_raw)
        separation = _contact_scalar(separation_raw)
        force = None
        if impulse is not None and dt and float(dt) > 0.0:
            force = float(np.linalg.norm(impulse) / float(dt))
        result[target].append({
            "record_index": contact_index,
            "body0": str(body0),
            "body1": str(body1),
            "other_body": other_body,
            "point": point,
            "normal": normal,
            "impulse": impulse,
            "force": force,
            "separation": separation,
            "point_decoded": point is not None,
            "normal_decoded": normal is not None,
            "impulse_decoded": impulse is not None,
            "raw_point_type": type(point_raw).__name__ if point_raw is not None else None,
            "raw_normal_type": type(normal_raw).__name__ if normal_raw is not None else None,
            "raw_impulse_type": type(impulse_raw).__name__ if impulse_raw is not None else None,
        })
    return result




def _v12_read_finger_contact_records(joint_name):
    """Read raw contact records and decoded opposing-body paths without mutation."""
    entry = state["gripper_contact_sensors"].get(joint_name)
    interface = state.get("contact_sensor_interface")
    if entry is None or interface is None:
        return {"available": False, "error": "CONTACT_SENSOR_NOT_READY", "records": [],
                "other_bodies": [], "cube_records": []}

    try:
        raw_contacts = interface.get_rigid_body_raw_data(entry["body_path"])
    except Exception as exc:
        return {"available": False, "error": "%s: %s" % (type(exc).__name__, exc),
                "records": [], "other_bodies": [], "cube_records": []}

    if raw_contacts is None:
        return {"available": False, "error": "RAW_CONTACT_DATA_NONE", "records": [],
                "other_bodies": [], "cube_records": []}

    records = []
    other_bodies = []
    cube_records = []
    decode_errors = []
    for index, contact in enumerate(raw_contacts):
        try:
            body0 = str(interface.decode_body_name(int(contact["body0"])))
            body1 = str(interface.decode_body_name(int(contact["body1"])))
        except Exception as exc:
            decode_errors.append("record %d: %s" % (index, exc))
            continue

        if body0 == entry["body_path"]:
            other_body = body1
        elif body1 == entry["body_path"]:
            other_body = body0
        else:
            other_body = "%s | %s" % (body0, body1)

        point = _contact_vector(_raw_contact_field(
            contact, ("position", "point", "contact_position", "pos")))
        normal = _contact_vector(_raw_contact_field(
            contact, ("normal", "contact_normal", "n")))
        impulse = _contact_vector(_raw_contact_field(
            contact, ("impulse", "contact_impulse")))
        separation = _contact_scalar(_raw_contact_field(
            contact, ("separation", "distance")))
        is_cube = other_body == CUBE_PATH or other_body.startswith(CUBE_PATH + "/")
        record = {
            "index": index,
            "body0": body0,
            "body1": body1,
            "other_body": other_body,
            "is_cube": is_cube,
            "point": point,
            "normal": normal,
            "impulse": impulse,
            "separation": separation,
        }
        records.append(record)
        other_bodies.append(other_body)
        if is_cube:
            cube_records.append(record)

    return {
        "available": True,
        "error": None,
        "raw_count": len(raw_contacts),
        "decoded_count": len(records),
        "records": records,
        "other_bodies": other_bodies,
        "cube_records": cube_records,
        "decode_errors": decode_errors,
    }


def _v13_update_close_contact_gate(f1, f2):
    """Update the close gate from bilateral Cube contacts and low finger speeds."""
    data1 = _v12_read_finger_contact_records("openarm_finger_joint1")
    data2 = _v12_read_finger_contact_records("openarm_finger_joint2")
    available1 = bool(data1.get("available"))
    available2 = bool(data2.get("available"))
    contact1 = available1 and len(data1.get("cube_records", [])) > 0
    contact2 = available2 and len(data2.get("cube_records", [])) > 0
    slow1 = np.isfinite(float(f1["velocity"])) and abs(float(f1["velocity"])) <= GRIPPER_VELOCITY_TOL_M_S
    slow2 = np.isfinite(float(f2["velocity"])) and abs(float(f2["velocity"])) <= GRIPPER_VELOCITY_TOL_M_S
    ready = contact1 and contact2 and slow1 and slow2
    state["v13_close_contact_stable_frames"] = (
        int(state.get("v13_close_contact_stable_frames", 0)) + 1 if ready else 0
    )
    error_parts = []
    if not available1:
        error_parts.append("F1:" + str(data1.get("error", "CONTACT_DATA_UNAVAILABLE")))
    if not available2:
        error_parts.append("F2:" + str(data2.get("error", "CONTACT_DATA_UNAVAILABLE")))
    result = {
        "finger1_cube_contact": bool(contact1),
        "finger2_cube_contact": bool(contact2),
        "finger1_slow": bool(slow1),
        "finger2_slow": bool(slow2),
        "finger1_contact_count": len(data1.get("cube_records", [])),
        "finger2_contact_count": len(data2.get("cube_records", [])),
        "finger1_available": available1,
        "finger2_available": available2,
        "error": "; ".join(error_parts) if error_parts else None,
    }
    state["v13_close_gate_state"] = result
    return result


def _v12_finger_world_center(body_path):
    """Read a finger body's world AABB center; fall back to its Xform origin."""
    try:
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(body_path)
        if prim.IsValid():
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            world_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not world_range.IsEmpty():
                return 0.5 * (_vec3(world_range.GetMin()) + _vec3(world_range.GetMax()))
    except Exception:
        pass
    return _world_position(body_path)


def _v12_cube_between_fingers(finger1_body, finger2_body, cube_position):
    """Report whether the cube center projects between the two finger AABB centers."""
    center1 = _v12_finger_world_center(finger1_body)
    center2 = _v12_finger_world_center(finger2_body)
    axis = center2 - center1
    denom = float(np.dot(axis, axis))
    if denom <= 1.0e-12:
        return {"between": None, "projection": None, "lateral_m": None,
                "finger1_center": center1, "finger2_center": center2}
    rel = cube_position - center1
    projection = float(np.dot(rel, axis) / denom)
    closest = center1 + projection * axis
    lateral = float(np.linalg.norm(cube_position - closest))
    return {
        "between": 0.0 <= projection <= 1.0,
        "projection": projection,
        "lateral_m": lateral,
        "finger1_center": center1,
        "finger2_center": center2,
    }


def _v12_log_close_contact_snapshot(frame_number, f1, f2):
    """Log bilateral raw contacts, body paths, finger state, and cube-between-fingers geometry."""
    names = ("openarm_finger_joint1", "openarm_finger_joint2")
    contacts = {name: _v12_read_finger_contact_records(name) for name in names}
    cube_position = _world_position(CUBE_PATH)

    print("[V12 CLOSE CONTACT %05d] cube_xyz=%s" % (
        frame_number, tuple(np.round(cube_position, 6))))
    for name, finger in ((names[0], f1), (names[1], f2)):
        data = contacts[name]
        if not data["available"]:
            print("[V12 FINGER CONTACT %05d] %s available=False error=%s | pos=%.6f vel=%.6f" % (
                frame_number, name, data.get("error"), finger["position"], finger["velocity"]))
            continue
        unique_paths = sorted(set(data["other_bodies"]))
        print("[V12 FINGER CONTACT %05d] %s raw=%d decoded=%d cube_contacts=%d other_paths=%s | pos=%.6f vel=%.6f" % (
            frame_number, name, data.get("raw_count", 0), data.get("decoded_count", 0),
            len(data["cube_records"]), unique_paths, finger["position"], finger["velocity"]))
        for record in data["cube_records"]:
            point = record.get("point")
            normal = record.get("normal")
            impulse = record.get("impulse")
            print("[V12 CUBE CONTACT %05d] %s record=%d other=%s point=%s normal=%s impulse=%s separation=%s" % (
                frame_number, name, record["index"], record["other_body"],
                None if point is None else tuple(np.round(point, 6)),
                None if normal is None else tuple(np.round(normal, 6)),
                None if impulse is None else tuple(np.round(impulse, 8)),
                record.get("separation")))
        table_records = [record for record in data["records"]
                         if record.get("other_body") == TABLE_PATH
                         or str(record.get("other_body", "")).startswith(TABLE_PATH + "/")]
        for record in table_records:
            point = record.get("point")
            normal = record.get("normal")
            impulse = record.get("impulse")
            print("[V13 TABLE CONTACT %05d] %s record=%d other=%s point=%s normal=%s impulse=%s separation=%s" % (
                frame_number, name, record["index"], record["other_body"],
                None if point is None else tuple(np.round(point, 6)),
                None if normal is None else tuple(np.round(normal, 6)),
                None if impulse is None else tuple(np.round(impulse, 8)),
                record.get("separation")))
        for error in data.get("decode_errors", []):
            print("[V12 CONTACT DECODE ERROR %05d] %s %s" % (frame_number, name, error))

    try:
        body1 = state["gripper_contact_sensors"][names[0]]["body_path"]
        body2 = state["gripper_contact_sensors"][names[1]]["body_path"]
        between = _v12_cube_between_fingers(body1, body2, cube_position)
        print("[V12 CUBE BETWEEN %05d] between_centers=%s projection=%s lateral_m=%s | F1_center=%s F2_center=%s" % (
            frame_number, between["between"],
            None if between["projection"] is None else round(between["projection"], 5),
            None if between["lateral_m"] is None else round(between["lateral_m"], 6),
            tuple(np.round(between["finger1_center"], 6)),
            tuple(np.round(between["finger2_center"], 6))))
    except Exception as exc:
        print("[V12 CUBE BETWEEN %05d] unavailable: %s: %s" % (
            frame_number, type(exc).__name__, exc))


def _v12_read_mimic_metadata(stage):
    """Inspect authored mimic schemas, attributes, and relationships without requiring F2 DriveAPI."""
    matches = []
    f2_path = ARM_ROOT + "/joints/openarm_finger_joint2"
    for prim in stage.Traverse():
        try:
            schemas = [str(x) for x in prim.GetAppliedSchemas()]
            mimic_schemas = [x for x in schemas if "mimic" in x.lower()]
            mimic_attrs = []
            for attr in prim.GetAuthoredAttributes():
                if "mimic" in str(attr.GetName()).lower():
                    try:
                        value = attr.Get()
                    except Exception as exc:
                        value = "READ_ERROR:%s" % exc
                    mimic_attrs.append((str(attr.GetName()), repr(value)))
            mimic_rels = []
            for rel in prim.GetRelationships():
                if "mimic" in str(rel.GetName()).lower():
                    try:
                        targets = [str(x) for x in rel.GetTargets()]
                    except Exception as exc:
                        targets = ["READ_ERROR:%s" % exc]
                    mimic_rels.append((str(rel.GetName()), targets))
            is_f2 = str(prim.GetPath()) == f2_path
            if is_f2 or mimic_schemas or mimic_attrs or mimic_rels:
                matches.append({
                    "prim": str(prim.GetPath()),
                    "is_f2_joint": is_f2,
                    "schemas": mimic_schemas,
                    "attributes": mimic_attrs,
                    "relationships": mimic_rels,
                })
        except Exception:
            continue
    return matches


def _v12_log_mimic_metadata(stage):
    """Print F2's authored mimic metadata; absence of an independent drive is not failure."""
    matches = _v12_read_mimic_metadata(stage)
    state["v12_mimic_metadata"] = matches
    print("[V12 MIMIC] F2 independent DriveAPI is not required; authored mimic metadata entries=%d" % len(matches))
    for item in matches:
        print("[V12 MIMIC] prim=%s F2_joint=%s schemas=%s attrs=%s rels=%s" % (
            item["prim"], item["is_f2_joint"], item["schemas"],
            item["attributes"], item["relationships"]))
    if not matches:
        print("[V12 MIMIC] No authored mimic-named schema/attribute/relationship found on stage; F2 DOF state will still be read from articulation measurements.")
    return matches


def _mesh_world_points(prim, xform_cache):
    """Read mesh points (including instance proxies) and transform them to world space."""
    points_attr = prim.GetAttribute("points")
    if points_attr and points_attr.IsValid():
        points = points_attr.Get()
        if points is not None and len(points):
            matrix = xform_cache.GetLocalToWorldTransform(prim)
            transformed = []
            for point in points:
                world_point = matrix.Transform(Gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
                transformed.append((float(world_point[0]), float(world_point[1]), float(world_point[2])))
            arr = np.asarray(transformed, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 3 and np.all(np.isfinite(arr)):
                return arr, "mesh_points_world_transform"
    return None, None


def _extent_world_points(prim, xform_cache):
    """Fallback: transform the eight corners of a local extent into world space."""
    extent_attr = prim.GetAttribute("extent")
    if not extent_attr or not extent_attr.IsValid():
        return None
    extent = extent_attr.Get()
    if extent is None or len(extent) < 2:
        return None
    lo = np.asarray(extent[0], dtype=float)
    hi = np.asarray(extent[1], dtype=float)
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        return None
    matrix = xform_cache.GetLocalToWorldTransform(prim)
    corners = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                q = matrix.Transform(Gf.Vec3d(float(x), float(y), float(z)))
                corners.append((float(q[0]), float(q[1]), float(q[2])))
    arr = np.asarray(corners, dtype=float)
    return arr if np.all(np.isfinite(arr)) else None


def _collision_geometry_world_bounds(body_path, label):
    """Read collider hierarchy and compute world bounds from instance-proxy mesh points."""
    stage = omni.usd.get_context().get_stage()
    body_prim = stage.GetPrimAtPath(body_path)
    if not body_prim.IsValid():
        raise RuntimeError("Finger rigid-body prim is invalid: " + body_path)

    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True
    )
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    try:
        traversal = Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies())
    except Exception:
        traversal = Usd.PrimRange(body_prim)

    records = []
    union_min = np.array([np.inf, np.inf, np.inf], dtype=float)
    union_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
    print("\n[%s] V8 COLLISION SHAPE TYPE + WORLD BOUNDS" % label)
    print("  Rigid body:", body_path)

    for prim in traversal:
        ancestor = prim
        collision_ancestor = None
        while ancestor and ancestor.IsValid():
            schemas = list(ancestor.GetAppliedSchemas())
            has_marker = ancestor.HasAPI(UsdPhysics.CollisionAPI)
            has_collection = any("CollectionAPI:collisionmeshes" in str(x) for x in schemas)
            has_approximation = any(
                bool(ancestor.GetAttribute(a) and ancestor.GetAttribute(a).IsValid()
                     and ancestor.GetAttribute(a).HasAuthoredValueOpinion())
                for a in ("physics:approximation", "physxCollision:approximation")
            )
            if has_marker or has_collection or has_approximation:
                collision_ancestor = ancestor
                break
            if ancestor == body_prim:
                break
            ancestor = ancestor.GetParent()
        if collision_ancestor is None:
            continue

        type_name = str(prim.GetTypeName()) or "<no-type>"
        applied = list(prim.GetAppliedSchemas())
        is_instance = bool(prim.IsInstance())
        is_proxy = bool(prim.IsInstanceProxy())
        approx = None
        for attr_name in ("physics:approximation", "physxCollision:approximation"):
            attr = prim.GetAttribute(attr_name)
            if attr and attr.IsValid():
                try:
                    approx = str(attr.Get())
                except Exception:
                    pass
        print("  SHAPE path=%s type=%s collision_api=%s instance=%s proxy=%s approximation=%s" % (
            str(prim.GetPath()), type_name, prim.HasAPI(UsdPhysics.CollisionAPI),
            is_instance, is_proxy, approx))
        print("    applied_schemas=%s collision_ancestor=%s" % (applied, str(collision_ancestor.GetPath())))

        try:
            points, source = _mesh_world_points(prim, xform_cache) if type_name == "Mesh" else (None, None)
        except Exception as exc:
            points, source = None, None
            print("    [WARN] mesh-point world transform failed: %s: %s" % (type(exc).__name__, exc))
        if points is None:
            try:
                points = _extent_world_points(prim, xform_cache)
                if points is not None:
                    source = "extent_corners_world_transform"
            except Exception as exc:
                points = None
                print("    [WARN] extent world transform failed: %s: %s" % (type(exc).__name__, exc))
        if points is None:
            try:
                world_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not world_range.IsEmpty():
                    bmin = _vec3(world_range.GetMin())
                    bmax = _vec3(world_range.GetMax())
                    if np.all(np.isfinite(bmin)) and np.all(np.isfinite(bmax)):
                        points = np.vstack([bmin, bmax])
                        source = "usd_bbox_cache"
            except Exception:
                pass
        if points is None or len(points) == 0:
            print("    [WARN] no usable points/extent/world bound on this prim")
            continue

        bmin = np.min(points, axis=0)
        bmax = np.max(points, axis=0)
        center = 0.5 * (bmin + bmax)
        extent = bmax - bmin
        records.append({"path": str(prim.GetPath()), "type": type_name,
                        "min": bmin, "max": bmax, "center": center,
                        "extent": extent, "source": source, "point_count": int(len(points))})
        union_min = np.minimum(union_min, bmin)
        union_max = np.maximum(union_max, bmax)
        print("    bounds_source=%s points=%d world_min=%s world_max=%s center=%s extent=%s" % (
            source, len(points), tuple(np.round(bmin, 6)), tuple(np.round(bmax, 6)),
            tuple(np.round(center, 6)), tuple(np.round(extent, 6))))

    print("  Collider-related prims with usable bounds=%d" % len(records))
    if not records:
        print("  [WARN] No usable world bounds found; no collision geometry conclusion can be drawn.")
        return None, records
    union_center = 0.5 * (union_min + union_max)
    union_extent = union_max - union_min
    print("  UNION world AABB min=%s max=%s center=%s extent=%s" % (
        tuple(np.round(union_min, 6)), tuple(np.round(union_max, 6)),
        tuple(np.round(union_center, 6)), tuple(np.round(union_extent, 6))))
    return {"min": union_min, "max": union_max, "center": union_center,
            "extent": union_extent, "records": records}, records



def _visual_geometry_world_bounds(body_path, label):
    """Read visible Mesh prims below a finger body, excluding collider hierarchies."""
    stage = omni.usd.get_context().get_stage()
    body_prim = stage.GetPrimAtPath(body_path)
    if not body_prim.IsValid():
        print("  [VISUAL] Missing body prim:", body_path)
        return None
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    try:
        traversal = Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies())
    except Exception:
        traversal = Usd.PrimRange(body_prim)

    records = []
    union_min = np.array([np.inf, np.inf, np.inf], dtype=float)
    union_max = np.array([-np.inf, -np.inf, -np.inf], dtype=float)
    for prim in traversal:
        if str(prim.GetTypeName()) != "Mesh":
            continue
        ancestor = prim
        in_collision_hierarchy = False
        while ancestor and ancestor.IsValid():
            schemas = list(ancestor.GetAppliedSchemas())
            if (ancestor.HasAPI(UsdPhysics.CollisionAPI)
                    or any("CollectionAPI:collisionmeshes" in str(x) for x in schemas)
                    or any(bool(ancestor.GetAttribute(a) and ancestor.GetAttribute(a).IsValid()
                                and ancestor.GetAttribute(a).HasAuthoredValueOpinion())
                           for a in ("physics:approximation", "physxCollision:approximation"))):
                in_collision_hierarchy = True
                break
            if ancestor == body_prim:
                break
            ancestor = ancestor.GetParent()
        if in_collision_hierarchy:
            continue
        try:
            points, source = _mesh_world_points(prim, xform_cache)
        except Exception as exc:
            print("  [VISUAL][WARN] %s mesh read failed: %s" % (prim.GetPath(), exc))
            points, source = None, None
        if points is None:
            try:
                points = _extent_world_points(prim, xform_cache)
                source = "extent_corners_world_transform" if points is not None else None
            except Exception:
                points = None
        if points is None or len(points) == 0:
            continue
        bmin = np.min(points, axis=0)
        bmax = np.max(points, axis=0)
        records.append({"path": str(prim.GetPath()), "min": bmin, "max": bmax,
                        "center": 0.5 * (bmin + bmax), "extent": bmax - bmin,
                        "source": source})
        union_min = np.minimum(union_min, bmin)
        union_max = np.maximum(union_max, bmax)

    print("\n[%s] V8 VISIBLE MESH WORLD BOUNDS" % label)
    print("  Rigid body:", body_path)
    print("  Visible mesh prims with usable bounds=%d" % len(records))
    for rec in records:
        print("  MESH path=%s source=%s min=%s max=%s center=%s extent=%s" % (
            rec["path"], rec["source"], tuple(np.round(rec["min"], 6)),
            tuple(np.round(rec["max"], 6)), tuple(np.round(rec["center"], 6)),
            tuple(np.round(rec["extent"], 6))))
    if not records:
        print("  [WARN] No visible Mesh prims found outside collision hierarchies.")
        return None
    return {"min": union_min, "max": union_max,
            "center": 0.5 * (union_min + union_max),
            "extent": union_max - union_min, "records": records}


def _v8_report_contact_offsets_from_cube_faces(finger_contacts):
    """Measure contact offsets on the cube's WORLD-space faces (read only).

    The previous version treated ComputeLocalBound() coordinates as cube-local
    and transformed them a second time. In this stage those bounds already
    matched the world-space cube bounds, which produced incorrect X/Z face
    selection and inflated offsets. Use ComputeWorldBound() consistently here.
    """
    stage = omni.usd.get_context().get_stage()
    cube_prim = stage.GetPrimAtPath(CUBE_PATH)
    if not cube_prim.IsValid():
        print("[FACE ALIGNMENT][ERROR] Cube prim missing:", CUBE_PATH)
        return
    try:
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        world_range = bbox_cache.ComputeWorldBound(cube_prim).ComputeAlignedRange()
        world_min = _vec3(world_range.GetMin())
        world_max = _vec3(world_range.GetMax())
        world_center = 0.5 * (world_min + world_max)
        half_extent = 0.5 * (world_max - world_min)
    except Exception as exc:
        print("[FACE ALIGNMENT][ERROR] Could not read cube world bounds: %s" % exc)
        return

    print("\n[V8 CONTACT-TO-CUBE-FACE ALIGNMENT — READ ONLY]")
    print("  Cube world AABB min=%s max=%s" % (
        tuple(np.round(world_min, 6)), tuple(np.round(world_max, 6))))
    print("  Cube world AABB center=%s half_extent=%s" % (
        tuple(np.round(world_center, 6)), tuple(np.round(half_extent, 6))))

    for finger_name, contacts in finger_contacts.items():
        print("  %s:" % finger_name)
        if not contacts:
            print("    No decoded Cube contact points.")
            continue
        for index, contact in enumerate(contacts):
            point = contact.get("point")
            if point is None:
                print("    Contact %02d: point unavailable; offset not computed." % index)
                continue
            point = np.asarray(point, dtype=float)
            candidates = []
            for axis, axis_name in enumerate(("X", "Y", "Z")):
                for sign, side in ((-1.0, "-"), (1.0, "+")):
                    face_coord = world_min[axis] if sign < 0 else world_max[axis]
                    candidates.append((abs(point[axis] - face_coord), axis, sign,
                                       axis_name, face_coord))
            _, axis, sign, axis_name, face_coord = min(candidates, key=lambda x: x[0])
            face_center = world_center.copy()
            face_center[axis] = face_coord
            delta = point - face_center
            tangential = delta.copy()
            tangential[axis] = 0.0
            offset_mm = 1000.0 * float(np.linalg.norm(tangential))
            other_axes = [i for i in range(3) if i != axis]
            within_face = all(
                world_min[i] - 1.0e-5 <= point[i] <= world_max[i] + 1.0e-5
                for i in other_axes
            )
            normal = np.zeros(3, dtype=float)
            normal[axis] = sign
            print("    Contact %02d world=%s nearest_face=%s%s center=%s "
                  "tangential_offset=%.3f mm within_face_bounds=%s" % (
                      index, tuple(np.round(point, 6)), axis_name,
                      "+" if sign > 0 else "-", tuple(np.round(face_center, 6)),
                      offset_mm, bool(within_face)))
            print("      tangential_delta=%s face_normal_world=%s" % (
                tuple(np.round(tangential, 6)), tuple(np.round(normal, 6))))


def _run_grasp_geometry_diagnostics():
    """Read-only snapshot immediately after the gripper has closed and settled."""
    if state.get("grasp_geometry_diagnostic_done"):
        return
    state["grasp_geometry_diagnostic_done"] = True

    print("\n" + "=" * 78)
    print("GRASP GEOMETRY DIAGNOSTIC — READ ONLY")
    print("Capture point: GRASP reached, gripper closed and velocity settled")
    print("No joint targets, materials, collision settings, or rigid-body states are changed.")
    print("=" * 78)

    # PhysX Dynamic Control pose is the measurement reference for the cube.
    cube_physx, cube_velocity = _physx_cube_state()
    cube_usd = _world_position(CUBE_PATH)
    print("[CUBE] PhysX rigid-body center (m):", tuple(np.round(cube_physx, 6)))
    print("[CUBE] PhysX linear velocity (m/s):  ", tuple(np.round(cube_velocity, 6)))
    print("[CUBE] USD transform position (m):   ", tuple(np.round(cube_usd, 6)))
    print("[CUBE] USD-PhysX difference (m): %.6f" % float(np.linalg.norm(cube_usd - cube_physx)))

    # Finger-joint body1 mapping is taken from the same USD relationships used
    # by the existing contact-report setup.
    stage = omni.usd.get_context().get_stage()
    finger_specs = [
        ("openarm_finger_joint1", "openarm_finger_joint1"),
        ("openarm_finger_joint2", "openarm_finger_joint2"),
    ]
    bounds = {}
    for label, joint_name in finger_specs:
        joint_path = ARM_ROOT + "/joints/" + joint_name
        joint_prim = stage.GetPrimAtPath(joint_path)
        if not joint_prim.IsValid():
            print("[ERROR] Missing finger joint:", joint_path)
            bounds[joint_name] = None
            continue
        relationship = joint_prim.GetRelationship("physics:body1")
        body_targets = relationship.GetTargets() if relationship else []
        if not body_targets:
            print("[ERROR] No physics:body1 target for:", joint_path)
            bounds[joint_name] = None
            continue
        body_path = str(body_targets[0])
        result, _ = _collision_geometry_world_bounds(body_path, label)
        bounds[joint_name] = result

    left = bounds.get("openarm_finger_joint1")
    right = bounds.get("openarm_finger_joint2")
    if left is not None and right is not None:
        left_center = left["center"]
        right_center = right["center"]
        midpoint = 0.5 * (left_center + right_center)
        separation_vector = right_center - left_center
        separation = float(np.linalg.norm(separation_vector))
        midpoint_error = midpoint - cube_physx
        print("\n[GRIPPER GEOMETRY SUMMARY]")
        print("  Left collision-union center (m): ", tuple(np.round(left_center, 6)))
        print("  Right collision-union center (m):", tuple(np.round(right_center, 6)))
        print("  Midpoint between finger centers (m):", tuple(np.round(midpoint, 6)))
        print("  Midpoint minus PhysX cube center (m):", tuple(np.round(midpoint_error, 6)))
        print("  Midpoint offset magnitude (mm): %.3f" % (1000.0 * float(np.linalg.norm(midpoint_error))))
        print("  Left-to-right center vector (m):", tuple(np.round(separation_vector, 6)))
        print("  Center-to-center finger spacing (mm): %.3f" % (1000.0 * separation))
        print("  NOTE: spacing is between union-AABB centers, not the inner-face gap.")
    else:
        print("\n[GRIPPER GEOMETRY SUMMARY] Cannot compute midpoint: one or both bounds are missing.")

    print("\n[PHYSX CONTACT GEOMETRY]")
    dt = max(float(state.get("control_dt", 1.0 / 60.0)), 1.0e-6)
    v8_contacts_by_finger = {}
    for label, joint_name in finger_specs:
        print("  %s" % label)
        try:
            data = _finger_contact_diagnostics(joint_name, dt)
            cube_contacts = data.get("cube", [])
            v8_contacts_by_finger[joint_name] = cube_contacts
            print("    Cube contact count:", len(cube_contacts))
            print("    Raw contact fields:", data.get("field_names", []))
            for index, contact in enumerate(cube_contacts):
                point = contact.get("point")
                normal = contact.get("normal")
                impulse = contact.get("impulse")
                print("    Contact %02d other body: %s" % (index, contact.get("other_body")))
                print("      body0/body1 order:", contact.get("body0"), "/", contact.get("body1"))
                print("      contact point (world m):", None if point is None else tuple(np.round(point, 6)))
                print("      contact normal (raw convention):", None if normal is None else tuple(np.round(normal, 6)))
                print("      contact impulse (raw units):", None if impulse is None else tuple(np.round(impulse, 8)))
                print("      separation (m):", contact.get("separation"))
            if not cube_contacts:
                print("    No Cube contact records returned for this finger.")
        except Exception as exc:
            v8_contacts_by_finger[joint_name] = []
            print("    [ERROR] Contact geometry read failed: %s: %s" % (type(exc).__name__, str(exc)))

    _v8_report_contact_offsets_from_cube_faces(v8_contacts_by_finger)

    print("\n[GRIPPER JOINT STATE]")
    for item in _finger_joint_state():
        print("  %s position=%.6f m velocity=%.6f m/s" % (
            item["name"], item["position"], item["velocity"]))
    print("=" * 78 + "\n")
    _run_v8_finger_collision_geometry_readout()

def _finger_joint_state():
    """Read both gripper DOF positions and velocities in articulation order."""
    positions = np.asarray(state["robot"].get_joint_positions(), dtype=float)
    velocities = np.asarray(state["robot"].get_joint_velocities(), dtype=float)
    indices = state.get("gripper_joint_indices")
    if indices is None:
        return []
    names = state.get("dof_names", [])
    values = []
    for index in indices:
        values.append({
            "name": names[int(index)] if int(index) < len(names) else "dof_%d" % int(index),
            "position": float(positions[int(index)]),
            "velocity": float(velocities[int(index)]),
        })
    return values


def _physx_cube_state():
    """Return the cube pose and linear velocity from PhysX Dynamic Control."""
    dc = state.get("dynamic_control")
    handle = state.get("dynamic_cube_handle")
    if dc is None:
        raise RuntimeError("Dynamic Control interface is unavailable during lift diagnostics.")
    if handle is None:
        handle = dc.get_rigid_body(CUBE_PATH)
        if not handle:
            raise RuntimeError("Dynamic Control cannot resolve cube rigid body: " + CUBE_PATH)
        state["dynamic_cube_handle"] = handle
    pose = dc.get_rigid_body_pose(handle)
    velocity = dc.get_rigid_body_linear_velocity(handle)
    xyz = np.array([float(pose.p.x), float(pose.p.y), float(pose.p.z)], dtype=float)
    linear = np.array([float(velocity.x), float(velocity.y), float(velocity.z)], dtype=float)
    return xyz, linear


def _set_cartesian_phase(name, position, rotation):
    measured_position, measured_rotation = _tool_pose()
    state["phase"] = name
    if name == "grasp":
        state["v18_speed_limit_hit_count"] = np.zeros(7, dtype=int)
        state["v18_accel_limit_hit_count"] = np.zeros(7, dtype=int)
        state["v18_last_speed_limit_hit"] = np.zeros(7, dtype=bool)
        state["v18_last_accel_limit_hit"] = np.zeros(7, dtype=bool)
        state["v18_last_requested_velocity"] = np.zeros(7, dtype=float)
        state["v18_last_speed_clipped_velocity"] = np.zeros(7, dtype=float)
        state["v18_last_requested_delta_velocity"] = np.zeros(7, dtype=float)
        state["v18_last_limited_command_velocity"] = np.zeros(7, dtype=float)
        state["v18_grasp_joint_last_log_time"] = 0.0
        state["v18_grasp_joint_sample_count"] = 0
        state["v18_prev_log_actual_velocity"] = None
        state["v18_prev_log_command_velocity"] = None
        state["v18_prev_log_time"] = None
        state["v18_grasp_joint_log_initialized"] = False
    state["phase_target_position"] = np.asarray(position, dtype=float).copy()
    state["phase_target_rotation"] = np.asarray(rotation, dtype=float).copy()
    state["phase_start_position"] = measured_position.copy()
    state["phase_start_rotation"] = measured_rotation.copy()
    distance = float(np.linalg.norm(state["phase_target_position"] - measured_position))
    state["cartesian_segment_duration"] = max(
        CARTESIAN_MIN_SEGMENT_SECONDS,
        distance / CARTESIAN_REFERENCE_SPEED_M_S,
    )
    state["phase_time"] = 0.0
    state["stable_frames"] = 0
    state["last_joint_report_time"] = 0.0
    state["last_report_time"] = 0.0
    _sync_joint_trajectory_to_measurement()
    if name in {"place_approach", "place", "retreat", "return_pregrasp"}:
        # Keep the tool near its measured grasp orientation while carrying
        # the cube, avoiding the large wrist rotation seen with a soft weight.
        state["orientation_weight"] = 0.12
        state["orientation_tolerance"] = 0.15
        state["waypoint_timeout"] = PLACE_WAYPOINT_TIMEOUT_SECONDS
        # The carried cube and wrist geometry make the far table waypoints
        # converge to about 1 cm in this scene. Accept that residual rather
        # than timing out while holding the cube over the table.
        state["position_tolerance"] = 0.015
    elif name == "release_clearance":
        state["orientation_weight"] = ROTATION_WEIGHT_M_PER_RAD
        state["orientation_tolerance"] = ORIENTATION_TOLERANCE_RAD
        # This short vertical motion only needs enough clearance to free the
        # gripper; tolerate the observed 9 mm residual instead of timing out.
        state["position_tolerance"] = 0.012
        state["waypoint_timeout"] = MAX_WAYPOINT_SECONDS
    elif name == "lift":
        # The payload and wrist configuration leave a small Cartesian residual
        # in this pose. The later cube-lift check independently verifies grasp.
        state["orientation_weight"] = ROTATION_WEIGHT_M_PER_RAD
        state["orientation_tolerance"] = 0.20
        state["position_tolerance"] = 0.020
        state["waypoint_timeout"] = MAX_WAYPOINT_SECONDS
    else:
        state["orientation_weight"] = ROTATION_WEIGHT_M_PER_RAD
        state["orientation_tolerance"] = ORIENTATION_TOLERANCE_RAD
        state["position_tolerance"] = POSITION_TOLERANCE_M
        state["waypoint_timeout"] = MAX_WAYPOINT_SECONDS
    print("Phase %s Cartesian target (m): %s" % (name, tuple(np.round(position, 4))))


def _stop(message):
    # On abort, replace stale drive targets with the measured pose so an old
    # command cannot keep moving the arm after this controller unsubscribes.
    if state["robot"] is not None and state["drives"] is not None:
        try:
            current = np.asarray(
                state["robot"].get_joint_positions(state["joint_indices"]), dtype=float
            )
            for value, drive in zip(np.degrees(current), state["drives"]):
                drive.GetTargetPositionAttr().Set(float(value))
        except Exception:
            pass
    print(message)
    _v9_print_audit_table()
    subscription = state["subscription"]
    if subscription is not None:
        subscription.unsubscribe()
        state["subscription"] = None
    if getattr(builtins, "_openarm_cartesian_pick_place_subscription", None) is subscription:
        builtins._openarm_cartesian_pick_place_subscription = None
    dynamic_subscription = state.get("dynamic_physics_subscription")
    if dynamic_subscription is not None:
        try:
            dynamic_subscription.unsubscribe()
        except Exception:
            pass
        state["dynamic_physics_subscription"] = None
    if state.get("dynamic_cube_handle") and state.get("dynamic_control") is not None:
        try:
            state["dynamic_control"].set_rigid_body_linear_velocity(
                state["dynamic_cube_handle"], carb.Float3(0.0, 0.0, 0.0)
            )
        except Exception:
            pass
    state["finished"] = True
    state["phase"] = "finished"



def _bind_dynamic_target_material(stage):
    """Bind low friction to Table and GraspCube; prepare high friction for grasp."""
    table = stage.GetPrimAtPath(TABLE_PATH)
    cube = stage.GetPrimAtPath(CUBE_PATH)
    if not table.IsValid() or not cube.IsValid():
        raise RuntimeError("Table or GraspCube is missing for dynamic-target setup.")
    if not table.HasAPI(UsdPhysics.CollisionAPI) or not cube.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Table and GraspCube must both have collision APIs.")
    if not cube.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError("GraspCube must remain a dynamic rigid body.")

    # Low-friction material is active on both objects during target motion.
    low_material = UsdShade.Material.Define(stage, DYNAMIC_MATERIAL_PATH)
    low_physics = UsdPhysics.MaterialAPI.Apply(low_material.GetPrim())
    low_physics.CreateStaticFrictionAttr().Set(DYNAMIC_FRICTION)
    low_physics.CreateDynamicFrictionAttr().Set(DYNAMIC_FRICTION)
    low_physics.CreateRestitutionAttr().Set(DYNAMIC_RESTITUTION)

    # Prepare the grasp material now, but do not bind it until the cube is stable.
    grasp_material = UsdShade.Material.Define(stage, GRASP_MATERIAL_PATH)
    grasp_physics = UsdPhysics.MaterialAPI.Apply(grasp_material.GetPrim())
    grasp_physics.CreateStaticFrictionAttr().Set(GRASP_FRICTION)
    grasp_physics.CreateDynamicFrictionAttr().Set(GRASP_FRICTION)
    grasp_physics.CreateRestitutionAttr().Set(GRASP_RESTITUTION)

    UsdShade.MaterialBindingAPI.Apply(table).Bind(low_material)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(low_material)
    print("Dynamic-target material bound:", TABLE_PATH, "->", DYNAMIC_MATERIAL_PATH)
    print("Dynamic-target material bound:", CUBE_PATH, "->", DYNAMIC_MATERIAL_PATH)
    print("Motion friction: static={:.3f} dynamic={:.3f} restitution={:.3f}".format(
        DYNAMIC_FRICTION, DYNAMIC_FRICTION, DYNAMIC_RESTITUTION))
    print("Prepared grasp friction (not yet bound): static={:.3f} dynamic={:.3f} restitution={:.3f}".format(
        GRASP_FRICTION, GRASP_FRICTION, GRASP_RESTITUTION))
    print("Cube mass, rigid-body type, collision geometry, and articulation settings are unchanged.")


def _switch_cube_to_grasp_material():
    """Switch only GraspCube to high friction after the target has settled."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is available during grasp-friction switching.")

    table = stage.GetPrimAtPath(TABLE_PATH)
    cube = stage.GetPrimAtPath(CUBE_PATH)
    grasp_material_prim = stage.GetPrimAtPath(GRASP_MATERIAL_PATH)
    if not table.IsValid() or not cube.IsValid() or not grasp_material_prim.IsValid():
        raise RuntimeError("Table, GraspCube, or prepared grasp material is missing.")

    # Confirm Table still uses the original low-friction material.
    table_binding = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial()
    table_material = table_binding[0] if table_binding else None
    if table_material is None or str(table_material.GetPath()) != DYNAMIC_MATERIAL_PATH:
        raise RuntimeError("Table is not bound to the expected low-friction material.")

    # Change only the cube's material binding. Table remains untouched.
    grasp_material = UsdShade.Material(grasp_material_prim)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(grasp_material)

    cube_binding = UsdShade.MaterialBindingAPI(cube).ComputeBoundMaterial()
    cube_material = cube_binding[0] if cube_binding else None
    if cube_material is None or str(cube_material.GetPath()) != GRASP_MATERIAL_PATH:
        raise RuntimeError("GraspCube high-friction material binding verification failed.")

    print("POST-MOTION FRICTION SWITCH COMPLETE")
    print("  Table material: {} (static/dynamic friction = {:.3f})".format(
        DYNAMIC_MATERIAL_PATH, DYNAMIC_FRICTION))
    print("  GraspCube material: {} (static/dynamic friction = {:.3f})".format(
        GRASP_MATERIAL_PATH, GRASP_FRICTION))
    print("  GraspCube material binding verification: PASS")


def _read_drive_attr(drive, getter_name):
    """Read one USD drive attribute without authoring or changing it."""
    try:
        attr = getattr(drive, getter_name)()
        if attr and attr.IsValid():
            value = attr.Get()
            return float(value) if value is not None else None
    except Exception:
        pass
    return None


def _read_gripper_drive_snapshot():
    """Read both linear finger drive targets and gains; never writes attributes."""
    stage = omni.usd.get_context().get_stage()
    records = []
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        path = ARM_ROOT + "/joints/" + joint_name
        prim = stage.GetPrimAtPath(path)
        drive = UsdPhysics.DriveAPI.Get(prim, "linear") if prim.IsValid() else None
        if not drive:
            records.append({"joint": joint_name, "path": path, "drive_found": False})
            continue
        records.append({
            "joint": joint_name,
            "path": path,
            "drive_found": True,
            "target": _read_drive_attr(drive, "GetTargetPositionAttr"),
            "stiffness": _read_drive_attr(drive, "GetStiffnessAttr"),
            "damping": _read_drive_attr(drive, "GetDampingAttr"),
            "max_force": _read_drive_attr(drive, "GetMaxForceAttr"),
        })
    return records


def _v11_read_finger_drive_targets():
    """Read both finger DriveAPI targets and authored property sources; never writes."""
    stage = omni.usd.get_context().get_stage()
    records = []
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        path = ARM_ROOT + "/joints/" + joint_name
        prim = stage.GetPrimAtPath(path)
        drive = UsdPhysics.DriveAPI.Get(prim, "linear") if prim and prim.IsValid() else None
        if not drive:
            records.append({"joint": joint_name, "path": path, "target": None,
                            "attr_path": None, "sources": "DRIVE_NOT_FOUND"})
            continue
        attr = drive.GetTargetPositionAttr()
        target = None
        attr_path = None
        sources = []
        try:
            if attr and attr.IsValid():
                attr_path = str(attr.GetPath())
                value = attr.Get()
                target = float(value) if value is not None else None
                for spec in attr.GetPropertyStack(Usd.TimeCode.Default()):
                    layer_id = getattr(spec.layer, "identifier", "<unknown-layer>")
                    spec_path = str(getattr(spec, "path", "<unknown-property>"))
                    authored = getattr(spec, "default", None)
                    sources.append("%s :: %s = %s" % (layer_id, spec_path, authored))
        except Exception as exc:
            sources.append("SOURCE_READ_ERROR:%s" % exc)
        records.append({"joint": joint_name, "path": path, "target": target,
                        "attr_path": attr_path, "sources": " ; ".join(sources) if sources else "NO_AUTHORED_SPEC"})
    return records


def _v11_log_close_drive_targets(frame_label):
    """Log target provenance, target rewrites, measured finger state and mimic agreement."""
    records = _v11_read_finger_drive_targets()
    by_name = {item["joint"]: item for item in records}
    f1 = by_name.get("openarm_finger_joint1", {})
    f2 = by_name.get("openarm_finger_joint2", {})
    t1, t2 = f1.get("target"), f2.get("target")
    previous = state.get("v11_last_drive_targets")
    expected = state.get("gripper_target_position")
    tol = 1.0e-6
    changed = []
    if previous is not None:
        for name, current in (("F1", t1), ("F2", t2)):
            old = previous.get(name)
            if current is not None and old is not None and abs(current - old) > tol:
                changed.append("%s %.6f->%.6f" % (name, old, current))
    fstate = _v9_gripper_snapshot()
    rewrite_text = ",".join(changed) if changed else "none"
    expected_match = (abs(t1 - expected) <= tol) if t1 is not None and expected is not None else False
    f2_drive_status = "PRESENT" if f2.get("drive_found") else "NO_INDEPENDENT_DRIVE_EXPECTED_FOR_MIMIC"
    print("[V11 DRIVE %s] target F1=%s F2=%s | F2_drive=%s | controller_expected=%s active_matches=%s | changed_since_prev=%s" % (
        frame_label,
        "NA" if t1 is None else "%.6f" % t1,
        "NA" if t2 is None else "%.6f" % t2,
        f2_drive_status,
        "NA" if expected is None else "%.6f" % expected,
        expected_match, rewrite_text))
    print("[V11 JOINT %s] F1 pos=%.6f vel=%.6f | F2 pos=%.6f vel=%.6f" % (
        frame_label,
        fstate["finger1"]["position"], fstate["finger1"]["velocity"],
        fstate["finger2"]["position"], fstate["finger2"]["velocity"]))
    if frame_label in ("BEFORE_CLOSE_WRITE", "AFTER_CLOSE_WRITE"):
        for item in records:
            print("[V11 SOURCE %s] %s attr=%s | %s" % (
                frame_label, item["joint"], item.get("attr_path"), item.get("sources")))
    state["v11_last_drive_targets"] = {"F1": t1, "F2": t2}
    return records


def _read_cube_angular_velocity():
    """Best-effort read of PhysX angular velocity; returns None if unavailable."""
    try:
        dc = state.get("dynamic_control")
        handle = state.get("dynamic_cube_handle")
        if dc is None or handle is None:
            return None
        value = dc.get_rigid_body_angular_velocity(handle)
        return np.array([float(value.x), float(value.y), float(value.z)], dtype=float)
    except Exception:
        return None


def _v8_contact_angular_impulse(finger_contact_details, cube_com):
    """Aggregate raw contact impulses and moments; report both sign conventions."""
    per_finger = {}
    total_raw = np.zeros(3, dtype=float)
    total_tau_if_impulse_on_body0 = np.zeros(3, dtype=float)
    total_tau_opposite = np.zeros(3, dtype=float)
    valid_count = 0
    nonzero_count = 0
    for joint_name, details in finger_contact_details.items():
        sum_j = np.zeros(3, dtype=float)
        sum_tau_body0 = np.zeros(3, dtype=float)
        sum_tau_opposite = np.zeros(3, dtype=float)
        usable = 0
        nonzero = 0
        for item in details.get("cube", []):
            point = item.get("point")
            impulse = item.get("impulse")
            if point is None or impulse is None:
                continue
            j = np.asarray(impulse, dtype=float)
            r = np.asarray(point, dtype=float) - np.asarray(cube_com, dtype=float)
            if not np.all(np.isfinite(j)) or not np.all(np.isfinite(r)):
                continue
            # Candidate A: PhysX raw impulse is applied to body0.
            cube_is_body0 = item.get("body0") == CUBE_PATH or str(item.get("body0", "")).startswith(CUBE_PATH + "/")
            j_cube_a = j if cube_is_body0 else -j
            # Candidate B is the opposite sign; retained until runtime convention is verified.
            j_cube_b = -j_cube_a
            tau_a = np.cross(r, j_cube_a)
            tau_b = np.cross(r, j_cube_b)
            sum_j += j_cube_a
            sum_tau_body0 += tau_a
            sum_tau_opposite += tau_b
            usable += 1
            if float(np.linalg.norm(j)) > V8_ZERO_IMPULSE_EPS:
                nonzero += 1
        per_finger[joint_name] = {
            "sum_impulse_candidate_a": sum_j,
            "angular_impulse_candidate_a": sum_tau_body0,
            "angular_impulse_candidate_b": sum_tau_opposite,
            "usable": usable, "nonzero": nonzero,
        }
        total_raw += sum_j
        total_tau_if_impulse_on_body0 += sum_tau_body0
        total_tau_opposite += sum_tau_opposite
        valid_count += usable
        nonzero_count += nonzero
    return {"per_finger": per_finger, "sum_impulse_candidate_a": total_raw,
            "angular_impulse_candidate_a": total_tau_if_impulse_on_body0,
            "angular_impulse_candidate_b": total_tau_opposite,
            "usable_count": valid_count, "nonzero_count": nonzero_count}


def _v15_world_point_to_local(point_world, prim_path):
    """Transform a world-space point into a prim's local frame (read only)."""
    if point_world is None or not prim_path:
        return None
    try:
        matrix = _world_transform(prim_path)
        local = Gf.Vec3d(
            float(point_world[0]), float(point_world[1]), float(point_world[2])
        ) * matrix.GetInverse()
        result = np.array([float(local[0]), float(local[1]), float(local[2])], dtype=float)
        return result if np.all(np.isfinite(result)) else None
    except Exception:
        return None


def _v15_world_direction_to_local(direction_world, prim_path):
    """Transform a direction without translation by using a point difference."""
    if direction_world is None or not prim_path:
        return None
    try:
        matrix_inverse = _world_transform(prim_path).GetInverse()
        origin_world = Gf.Vec3d(0.0, 0.0, 0.0)
        end_world = Gf.Vec3d(
            float(direction_world[0]), float(direction_world[1]), float(direction_world[2])
        )
        origin_local = origin_world * matrix_inverse
        end_local = end_world * matrix_inverse
        result = np.array([
            float(end_local[0] - origin_local[0]),
            float(end_local[1] - origin_local[1]),
            float(end_local[2] - origin_local[2]),
        ], dtype=float)
        norm = float(np.linalg.norm(result))
        if not np.all(np.isfinite(result)) or norm < V15_VECTOR_EPS:
            return None
        return result / norm
    except Exception:
        return None


def _v15_enrich_contact_records(finger_contact_details, finger_body_paths):
    """Add local contact coordinates and sign-agnostic impulse decomposition."""
    cube_contacts_by_finger = {}
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        finger_path = finger_body_paths.get(joint_name)
        details = finger_contact_details.get(joint_name, {})
        enriched = []
        for record in details.get("cube", []):
            item = dict(record)
            point_world = record.get("point")
            normal_world = record.get("normal")
            impulse_raw = record.get("impulse")

            item["point_cube_local"] = _v15_world_point_to_local(point_world, CUBE_PATH)
            item["point_finger_local"] = _v15_world_point_to_local(point_world, finger_path)
            item["normal_cube_local"] = _v15_world_direction_to_local(normal_world, CUBE_PATH)
            item["normal_finger_local"] = _v15_world_direction_to_local(normal_world, finger_path)

            normal_unit = None
            if normal_world is not None:
                normal_array = np.asarray(normal_world, dtype=float)
                normal_norm = float(np.linalg.norm(normal_array))
                if np.all(np.isfinite(normal_array)) and normal_norm > V15_VECTOR_EPS:
                    normal_unit = normal_array / normal_norm

            if normal_unit is not None:
                nz_abs = float(np.clip(abs(normal_unit[2]), 0.0, 1.0))
                item["normal_angle_from_horizontal_deg"] = float(
                    np.degrees(np.arcsin(nz_abs))
                )
                item["normal_angle_from_vertical_deg"] = float(
                    np.degrees(np.arccos(nz_abs))
                )
            else:
                item["normal_angle_from_horizontal_deg"] = None
                item["normal_angle_from_vertical_deg"] = None

            # Raw impulse sign is deliberately not interpreted as force on a
            # particular body. Candidate B is exactly opposite candidate A.
            if impulse_raw is not None and normal_unit is not None:
                impulse = np.asarray(impulse_raw, dtype=float)
                if np.all(np.isfinite(impulse)):
                    normal_scalar_a = float(np.dot(impulse, normal_unit))
                    normal_vector_a = normal_scalar_a * normal_unit
                    tangent_vector_a = impulse - normal_vector_a
                    item["impulse_normal_scalar_candidate_a"] = normal_scalar_a
                    item["impulse_normal_vector_candidate_a"] = normal_vector_a
                    item["impulse_tangent_vector_candidate_a"] = tangent_vector_a
                    item["impulse_normal_magnitude"] = float(abs(normal_scalar_a))
                    item["impulse_tangent_magnitude"] = float(np.linalg.norm(tangent_vector_a))
                    item["impulse_normal_scalar_candidate_b"] = -normal_scalar_a
                    item["impulse_normal_vector_candidate_b"] = -normal_vector_a
                    item["impulse_tangent_vector_candidate_b"] = -tangent_vector_a
                else:
                    item["impulse_normal_scalar_candidate_a"] = None
                    item["impulse_normal_vector_candidate_a"] = None
                    item["impulse_tangent_vector_candidate_a"] = None
                    item["impulse_normal_magnitude"] = None
                    item["impulse_tangent_magnitude"] = None
                    item["impulse_normal_scalar_candidate_b"] = None
                    item["impulse_normal_vector_candidate_b"] = None
                    item["impulse_tangent_vector_candidate_b"] = None
            else:
                item["impulse_normal_scalar_candidate_a"] = None
                item["impulse_normal_vector_candidate_a"] = None
                item["impulse_tangent_vector_candidate_a"] = None
                item["impulse_normal_magnitude"] = None
                item["impulse_tangent_magnitude"] = None
                item["impulse_normal_scalar_candidate_b"] = None
                item["impulse_normal_vector_candidate_b"] = None
                item["impulse_tangent_vector_candidate_b"] = None

            enriched.append(item)
        cube_contacts_by_finger[joint_name] = enriched
    return cube_contacts_by_finger


def _v15_contact_centroid(records, field_name):
    values = [
        np.asarray(item[field_name], dtype=float)
        for item in records
        if item.get(field_name) is not None
    ]
    if not values:
        return None
    return np.mean(np.stack(values, axis=0), axis=0)


def _v8_log_every_step(frame, dt):
    """Read and log all requested rigid-body, TCP, finger, and contact data."""
    dt = float(dt)
    robot = state["robot"]
    positions = np.asarray(robot.get_joint_positions(), dtype=float)
    velocities = np.asarray(robot.get_joint_velocities(), dtype=float)
    dof_names = state.get("dof_names", [])
    finger_indices = state.get("gripper_joint_indices", [])
    finger_dofs = []
    for index in finger_indices:
        i = int(index)
        finger_dofs.append({
            "name": dof_names[i] if i < len(dof_names) else "dof_%d" % i,
            "position": float(positions[i]),
            "velocity": float(velocities[i]),
        })

    drive_records = _read_gripper_drive_snapshot()
    cube_xyz, cube_velocity = _physx_cube_state()
    cube_angular = _read_cube_angular_velocity()
    tcp_xyz, _ = _tool_pose()
    previous_tcp = state.get("v8_previous_tcp_xyz")
    tcp_velocity = ((tcp_xyz - previous_tcp) / dt) if previous_tcp is not None and dt > 0 else None

    previous_v = state.get("v8_previous_cube_velocity")
    previous_omega = state.get("v8_previous_cube_angular_velocity")
    previous_lateral = state.get("v8_previous_lateral_velocity")
    cube_acceleration = ((cube_velocity - previous_v) / dt) if previous_v is not None and dt > 0 else None
    angular_acceleration = ((cube_angular - previous_omega) / dt
                            if cube_angular is not None and previous_omega is not None and dt > 0 else None)
    lateral_velocity = cube_velocity[:2].copy()
    lateral_speed = float(np.linalg.norm(lateral_velocity))
    lateral_acceleration = ((lateral_velocity - previous_lateral) / dt
                            if previous_lateral is not None and dt > 0 else None)
    angular_speed = float(np.linalg.norm(cube_angular)) if cube_angular is not None else None
    previous_angular_speed = (float(np.linalg.norm(previous_omega))
                              if previous_omega is not None else None)
    angular_speed_delta = (angular_speed - previous_angular_speed
                           if angular_speed is not None and previous_angular_speed is not None else None)
    previous_lateral_speed = (float(np.linalg.norm(previous_lateral))
                              if previous_lateral is not None else None)
    lateral_speed_delta = (lateral_speed - previous_lateral_speed
                           if previous_lateral_speed is not None else None)

    state["v8_previous_tcp_xyz"] = tcp_xyz.copy()
    state["v8_previous_cube_velocity"] = cube_velocity.copy()
    state["v8_previous_cube_angular_velocity"] = cube_angular.copy() if cube_angular is not None else None
    state["v8_previous_lateral_velocity"] = lateral_velocity.copy()

    # Read both finger joint contact reports on every captured physics frame.
    finger_contact_details = {}
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        finger_contact_details[joint_name] = _finger_contact_diagnostics(joint_name, dt)
    moment_report = _v8_contact_angular_impulse(finger_contact_details, cube_xyz)

    # V15: local contact geometry, normal orientation, and impulse decomposition.
    finger_body_paths = {
        name: state.get("gripper_contact_sensors", {}).get(name, {}).get("body_path")
        for name in ("openarm_finger_joint1", "openarm_finger_joint2")
    }
    v15_cube_contacts = _v15_enrich_contact_records(
        finger_contact_details, finger_body_paths
    )
    state["v15_contact_geometry_frame_count"] = (
        int(state.get("v15_contact_geometry_frame_count", 0)) + 1
    )

    # V14: explicit per-PhysX-frame world positions, relative cube/TCP motion,
    # contact counts, and per-finger raw impulse deltas. All operations are reads.
    finger_body_xyz = {}
    v14_contact_summary = {}
    previous_impulses = state.setdefault("v14_previous_contact_impulses", {})
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        sensor_entry = state.get("gripper_contact_sensors", {}).get(joint_name, {})
        body_path = sensor_entry.get("body_path")
        try:
            finger_body_xyz[joint_name] = _world_position(body_path) if body_path else None
        except Exception:
            finger_body_xyz[joint_name] = None
        details = finger_contact_details.get(joint_name, {})
        target_summary = {}
        for target_name in ("cube", "table"):
            records = details.get(target_name, [])
            impulse_sum = np.zeros(3, dtype=float)
            impulse_count = 0
            for record in records:
                impulse = record.get("impulse")
                if impulse is not None:
                    impulse_sum += np.asarray(impulse, dtype=float)
                    impulse_count += 1
            previous_key = joint_name + ":" + target_name
            previous_value = previous_impulses.get(previous_key)
            impulse_delta = (impulse_sum - np.asarray(previous_value, dtype=float)
                             if previous_value is not None else None)
            previous_impulses[previous_key] = impulse_sum.copy()
            target_summary[target_name] = {
                "count": len(records),
                "impulse_count": impulse_count,
                "impulse_sum": impulse_sum.copy(),
                "impulse_delta": impulse_delta.copy() if impulse_delta is not None else None,
            }
        v14_contact_summary[joint_name] = target_summary

    cube_tcp_offset = cube_xyz - tcp_xyz
    lift_start_offset = state.get("v14_lift_start_cube_tcp_offset")
    if lift_start_offset is None:
        lift_start_offset = cube_tcp_offset.copy()
        state["v14_lift_start_cube_tcp_offset"] = lift_start_offset.copy()
    cube_tcp_offset_delta = cube_tcp_offset - np.asarray(lift_start_offset, dtype=float)
    relative_offset_change = float(np.linalg.norm(cube_tcp_offset_delta))
    relative_offset_step = None
    previous_relative_offset = state.get("v14_previous_cube_tcp_offset")
    if previous_relative_offset is not None:
        relative_offset_step = cube_tcp_offset - np.asarray(previous_relative_offset, dtype=float)
    state["v14_previous_cube_tcp_offset"] = cube_tcp_offset.copy()

    missing_cube_contacts = [
        name for name in ("openarm_finger_joint1", "openarm_finger_joint2")
        if v14_contact_summary[name]["cube"]["count"] == 0
    ]
    if missing_cube_contacts and state.get("v14_first_contact_loss_frame") is None:
        state["v14_first_contact_loss_frame"] = int(frame)
        state["v14_first_contact_loss_fingers"] = list(missing_cube_contacts)
    if (relative_offset_change >= V14_RELATIVE_SLIP_MARKER_M
            and state.get("v14_first_relative_motion_frame") is None):
        state["v14_first_relative_motion_frame"] = int(frame)

    v15_centroids = {}
    v15_migration = {}
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        records = v15_cube_contacts.get(joint_name, [])
        centroid_cube = _v15_contact_centroid(records, "point_cube_local")
        centroid_finger = _v15_contact_centroid(records, "point_finger_local")
        v15_centroids[joint_name] = {
            "cube_local": centroid_cube.copy() if centroid_cube is not None else None,
            "finger_local": centroid_finger.copy() if centroid_finger is not None else None,
        }
        baseline = state.setdefault("v15_initial_contact_centroids", {}).get(joint_name)
        if baseline is None and centroid_cube is not None:
            state["v15_initial_contact_centroids"][joint_name] = centroid_cube.copy()
            baseline = centroid_cube
        v15_migration[joint_name] = (
            centroid_cube - np.asarray(baseline, dtype=float)
            if centroid_cube is not None and baseline is not None else None
        )
        state.setdefault("v15_last_contact_centroids", {})[joint_name] = (
            centroid_cube.copy() if centroid_cube is not None else None
        )

    sample = {
        "frame": int(frame), "dt": dt,
        "cube_xyz": cube_xyz.copy(), "cube_velocity": cube_velocity.copy(),
        "cube_angular_velocity": cube_angular.copy() if cube_angular is not None else None,
        "cube_acceleration": cube_acceleration.copy() if cube_acceleration is not None else None,
        "angular_acceleration": angular_acceleration.copy() if angular_acceleration is not None else None,
        "angular_speed": angular_speed, "angular_speed_delta": angular_speed_delta,
        "lateral_velocity": lateral_velocity.copy(), "lateral_speed": lateral_speed,
        "lateral_speed_delta": lateral_speed_delta,
        "lateral_acceleration": lateral_acceleration.copy() if lateral_acceleration is not None else None,
        "tcp_xyz": tcp_xyz.copy(), "tcp_velocity": tcp_velocity.copy() if tcp_velocity is not None else None,
        "cube_tcp_offset_xyz": cube_tcp_offset.copy(),
        "cube_tcp_offset_delta_from_lift_start_xyz": cube_tcp_offset_delta.copy(),
        "cube_tcp_offset_step_xyz": relative_offset_step.copy() if relative_offset_step is not None else None,
        "cube_tcp_offset_change_from_lift_start_m": relative_offset_change,
        "finger_body_xyz": {k: (v.copy() if v is not None else None) for k, v in finger_body_xyz.items()},
        "v14_contact_summary": v14_contact_summary,
        "v15_cube_contacts": v15_cube_contacts,
        "v15_contact_centroids": v15_centroids,
        "v15_contact_migration_from_first_valid_frame": {
            k: (v.copy() if v is not None else None) for k, v in v15_migration.items()
        },
        "finger_dofs": finger_dofs,
        "contact_angular_impulse_candidate_a": moment_report["angular_impulse_candidate_a"].copy(),
        "contact_angular_impulse_candidate_b": moment_report["angular_impulse_candidate_b"].copy(),
        "contact_impulse_nonzero_count": moment_report["nonzero_count"],
    }
    state["lift_samples"].append(sample)
    state["lift_sample_count"] += 1

    baseline = state.get("lift_start_physx_xyz")
    if baseline is not None:
        if state.get("cube_max_lift_z") is None or cube_xyz[2] > state["cube_max_lift_z"]:
            state["cube_max_lift_z"] = float(cube_xyz[2])
            state["v8_max_lift_frame"] = int(frame)

    focus = LIFT_V8_FOCUS_START_FRAME <= int(frame) <= LIFT_V8_FOCUS_END_FRAME
    print("\nV8 LIFT PHYSICS FRAME=%d dt=%.7f phase=%s focus_window=%s" % (
        frame, dt, state["phase"], focus))
    print("  CUBE xyz=%s v=%s |v|=%.6f m/s a=%s" % (
        tuple(np.round(cube_xyz, 6)), tuple(np.round(cube_velocity, 6)),
        float(np.linalg.norm(cube_velocity)),
        tuple(np.round(cube_acceleration, 5)) if cube_acceleration is not None else None))
    print("  CUBE angular_v=%s |omega|=%s rad/s delta_|omega|=%s rad/s angular_a=%s rad/s^2" % (
        tuple(np.round(cube_angular, 6)) if cube_angular is not None else None,
        "%.6f" % angular_speed if angular_speed is not None else None,
        "%.6f" % angular_speed_delta if angular_speed_delta is not None else None,
        tuple(np.round(angular_acceleration, 5)) if angular_acceleration is not None else None))
    print("  CUBE lateral_v_xy=%s lateral_speed=%.6f m/s delta_lateral_speed=%s m/s lateral_a_xy=%s" % (
        tuple(np.round(lateral_velocity, 6)), lateral_speed,
        "%.6f" % lateral_speed_delta if lateral_speed_delta is not None else None,
        tuple(np.round(lateral_acceleration, 5)) if lateral_acceleration is not None else None))
    print("  TCP xyz=%s finite_difference_v=%s speed=%s m/s" % (
        tuple(np.round(tcp_xyz, 6)),
        tuple(np.round(tcp_velocity, 6)) if tcp_velocity is not None else None,
        "%.6f" % float(np.linalg.norm(tcp_velocity)) if tcp_velocity is not None else None))
    print("  [V14 RELATIVE] cube_minus_tcp_xyz=%s delta_from_lift_start=%s |delta|=%.6f mm step=%s" % (
        tuple(np.round(cube_tcp_offset, 6)),
        tuple(np.round(cube_tcp_offset_delta, 6)),
        1000.0 * relative_offset_change,
        tuple(np.round(relative_offset_step, 6)) if relative_offset_step is not None else None))
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        finger_xyz = finger_body_xyz.get(joint_name)
        cube_data = v14_contact_summary[joint_name]["cube"]
        table_data = v14_contact_summary[joint_name]["table"]
        print("  [V14 FINGER] %s body_xyz=%s cube_contacts=%d table_contacts=%d" % (
            joint_name, tuple(np.round(finger_xyz, 6)) if finger_xyz is not None else None,
            cube_data["count"], table_data["count"]))
        for target_name, target_data in (("CUBE", cube_data), ("TABLE", table_data)):
            print("    [V14 IMPULSE] %s %s records=%d impulse_records=%d sum_raw=%s delta_raw=%s" % (
                joint_name, target_name, target_data["count"], target_data["impulse_count"],
                tuple(np.round(target_data["impulse_sum"], 8)),
                tuple(np.round(target_data["impulse_delta"], 8))
                if target_data["impulse_delta"] is not None else None))
    print("  [V15 CONTACT GEOMETRY] world normal angles are unsigned; local frames are prim-local.")
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        records = v15_cube_contacts.get(joint_name, [])
        print("    %s Cube-contact geometry records=%d" % (joint_name, len(records)))
        for contact_index, item in enumerate(records):
            def _v15_fmt_vec(value, digits=6):
                return tuple(np.round(value, digits)) if value is not None else None
            print("      C%02d rec=%s p_world=%s p_cube_local=%s p_finger_local=%s" % (
                contact_index, item.get("record_index"),
                _v15_fmt_vec(item.get("point")),
                _v15_fmt_vec(item.get("point_cube_local")),
                _v15_fmt_vec(item.get("point_finger_local"))))
            print("         n_world=%s n_cube_local=%s n_finger_local=%s angle_from_horizontal=%s deg angle_from_vertical=%s deg" % (
                _v15_fmt_vec(item.get("normal")),
                _v15_fmt_vec(item.get("normal_cube_local")),
                _v15_fmt_vec(item.get("normal_finger_local")),
                ("%.2f" % item["normal_angle_from_horizontal_deg"])
                if item.get("normal_angle_from_horizontal_deg") is not None else None,
                ("%.2f" % item["normal_angle_from_vertical_deg"])
                if item.get("normal_angle_from_vertical_deg") is not None else None))
            print("         J_raw=%s Jn_A_scalar=%s Jn_A_vec=%s Jt_A_vec=%s |Jn|=%s |Jt|=%s Jn_B_scalar=%s" % (
                _v15_fmt_vec(item.get("impulse"), 8),
                ("%.8g" % item["impulse_normal_scalar_candidate_a"])
                if item.get("impulse_normal_scalar_candidate_a") is not None else None,
                _v15_fmt_vec(item.get("impulse_normal_vector_candidate_a"), 8),
                _v15_fmt_vec(item.get("impulse_tangent_vector_candidate_a"), 8),
                ("%.8g" % item["impulse_normal_magnitude"])
                if item.get("impulse_normal_magnitude") is not None else None,
                ("%.8g" % item["impulse_tangent_magnitude"])
                if item.get("impulse_tangent_magnitude") is not None else None,
                ("%.8g" % item["impulse_normal_scalar_candidate_b"])
                if item.get("impulse_normal_scalar_candidate_b") is not None else None))
    c1 = v15_centroids.get("openarm_finger_joint1", {})
    c2 = v15_centroids.get("openarm_finger_joint2", {})
    p1 = c1.get("cube_local")
    p2 = c2.get("cube_local")
    symmetry_distance = (
        float(np.linalg.norm(p1 - p2)) if p1 is not None and p2 is not None else None
    )
    print("  [V15 BILATERAL] F1 mean_cube_local=%s migration_from_first=%s | F2 mean_cube_local=%s migration_from_first=%s | centroid_separation=%s m" % (
        tuple(np.round(p1, 6)) if p1 is not None else None,
        tuple(np.round(v15_migration["openarm_finger_joint1"], 6))
        if v15_migration.get("openarm_finger_joint1") is not None else None,
        tuple(np.round(p2, 6)) if p2 is not None else None,
        tuple(np.round(v15_migration["openarm_finger_joint2"], 6))
        if v15_migration.get("openarm_finger_joint2") is not None else None,
        "%.6f" % symmetry_distance if symmetry_distance is not None else None))
    if int(frame) in V15_FOCUS_FRAMES:
        print("  [V15 FOCUS] frame=%d selected for direct contact-geometry comparison." % int(frame))
    print("  [V15 SIGN NOTE] Candidate A treats raw impulse as on body0; candidate B is the exact opposite. No sign is assumed.")

    print("  [V14 SLIP MARKERS] first_cube_contact_loss_frame=%s fingers=%s | first_relative_offset_change_frame=%s threshold=%.3f mm" % (
        state.get("v14_first_contact_loss_frame"),
        state.get("v14_first_contact_loss_fingers"),
        state.get("v14_first_relative_motion_frame"),
        1000.0 * V14_RELATIVE_SLIP_MARKER_M))
    print("  GRIPPER controller_target=%s drive_target_attr=%s" % (
        state.get("gripper_target_position"),
        state["gripper_attr"].Get() if state.get("gripper_attr") else None))
    for item in finger_dofs:
        print("  FINGER DOF %s actual_position=%.8f m actual_velocity=%.8f m/s" % (
            item["name"], item["position"], item["velocity"]))
    for item in drive_records:
        print("  READ-ONLY DRIVE %s found=%s target=%s stiffness=%s damping=%s max_force=%s" % (
            item["joint"], item.get("drive_found"), item.get("target"),
            item.get("stiffness"), item.get("damping"), item.get("max_force")))

    for joint_name, details in finger_contact_details.items():
        body_path = state["gripper_contact_sensors"].get(joint_name, {}).get("body_path", "UNKNOWN")
        body_xyz = _world_position(body_path) if body_path != "UNKNOWN" else None
        print("  CONTACT %s body=%s body_xyz=%s raw_fields=%s raw_data_unavailable=%s decode_errors=%s" % (
            joint_name, body_path,
            tuple(np.round(body_xyz, 6)) if body_xyz is not None else None,
            details.get("field_names", []), details.get("raw_data_unavailable", False),
            details.get("decode_errors", [])))
        for target in ("cube", "table"):
            contacts = details.get(target, [])
            print("    %s contacts=%d" % (target.upper(), len(contacts)))
            for item in contacts:
                print("      record=%s other=%s point=%s normal=%s impulse=%s force_est_N=%s separation=%s decoded=(%s,%s,%s) raw_types=(%s,%s,%s)" % (
                    item.get("record_index"), item.get("other_body"),
                    tuple(np.round(item["point"], 6)) if item.get("point") is not None else None,
                    tuple(np.round(item["normal"], 6)) if item.get("normal") is not None else None,
                    tuple(np.round(item["impulse"], 8)) if item.get("impulse") is not None else None,
                    "%.5f" % item["force"] if item.get("force") is not None else None,
                    item.get("separation"), item.get("point_decoded"),
                    item.get("normal_decoded"), item.get("impulse_decoded"),
                    item.get("raw_point_type"), item.get("raw_normal_type"),
                    item.get("raw_impulse_type")))

    print("  V8 CONTACT ANGULAR-IMPULSE SUMMARY (raw PhysX impulse sign not assumed):")
    print("    usable contact records=%d nonzero impulse records=%d" % (
        moment_report["usable_count"], moment_report["nonzero_count"]))
    for joint_name, item in moment_report["per_finger"].items():
        print("    %s usable=%d nonzero=%d sum_J_cube_candidate_A=%s tau_impulse_candidate_A=%s tau_impulse_candidate_B=%s N*m*s" % (
            joint_name, item["usable"], item["nonzero"],
            tuple(np.round(item["sum_impulse_candidate_a"], 8)),
            tuple(np.round(item["angular_impulse_candidate_a"], 10)),
            tuple(np.round(item["angular_impulse_candidate_b"], 10))))
    print("    TOTAL tau_impulse_A=%s tau_impulse_B=%s N*m*s" % (
        tuple(np.round(moment_report["angular_impulse_candidate_a"], 10)),
        tuple(np.round(moment_report["angular_impulse_candidate_b"], 10))))
    print("    NOTE: A assumes raw impulse acts on body0; B is the exact opposite. Validate sign against measured angular response.")

    if focus:
        print("  *** FOCUS FRAME %d: lateral_speed=%.6f m/s angular_speed=%s rad/s ***" % (
            frame, lateral_speed, "%.6f" % angular_speed if angular_speed is not None else None))

    state["lift_last_report"] = {
        "frame": int(frame), "cube_xyz": cube_xyz.copy(),
        "cube_velocity": cube_velocity.copy(),
        "cube_angular_velocity": cube_angular.copy() if cube_angular is not None else None,
        "tcp_xyz": tcp_xyz.copy(), "tcp_velocity": tcp_velocity.copy() if tcp_velocity is not None else None,
    }


def _run_v8_finger_collision_geometry_readout():
    """One-time read-only comparison of visible finger meshes and PhysX colliders."""
    stage = omni.usd.get_context().get_stage()
    print("\nV8 FINGER JOINT-TO-BODY MAP (from physics:body1)")
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        joint_path = ARM_ROOT + "/joints/" + joint_name
        joint_prim = stage.GetPrimAtPath(joint_path)
        rel = joint_prim.GetRelationship("physics:body1") if joint_prim.IsValid() else None
        targets = rel.GetTargets() if rel else []
        if not targets:
            print("  %s -> [NO BODY TARGET]" % joint_name)
            continue
        body_path = str(targets[0])
        print("  %s -> %s" % (joint_name, body_path))
        collision, _ = _collision_geometry_world_bounds(body_path, joint_name)
        visual = _visual_geometry_world_bounds(body_path, joint_name)
        print("  [%s] VISIBLE-vs-COLLISION COMPARISON" % joint_name)
        if collision is None or visual is None:
            print("    [INCOMPLETE] Cannot compare: collision=%s visible=%s" % (
                collision is not None, visual is not None))
            continue
        print("    Collision AABB min=%s max=%s center=%s extent=%s" % (
            tuple(np.round(collision["min"], 6)), tuple(np.round(collision["max"], 6)),
            tuple(np.round(collision["center"], 6)), tuple(np.round(collision["extent"], 6))))
        print("    Visible   AABB min=%s max=%s center=%s extent=%s" % (
            tuple(np.round(visual["min"], 6)), tuple(np.round(visual["max"], 6)),
            tuple(np.round(visual["center"], 6)), tuple(np.round(visual["extent"], 6))))
        print("    Center delta (visual-collision, mm)={}".format(tuple(np.round(
            1000.0 * (visual["center"] - collision["center"]), 3))))
        print("    Extent delta (visual-collision, mm)={}".format(tuple(np.round(
            1000.0 * (visual["extent"] - collision["extent"]), 3))))
        print("    AABB min delta (visual-collision, mm)={}".format(tuple(np.round(
            1000.0 * (visual["min"] - collision["min"]), 3))))
        print("    AABB max delta (visual-collision, mm)={}".format(tuple(np.round(
            1000.0 * (visual["max"] - collision["max"]), 3))))


def _dynamic_target_physics_step(dt):
    """Run cube stability and read-only gripper audit on each PhysX step."""
    try:
        step_dt = float(dt)
        if np.isfinite(step_dt) and step_dt > 0.0:
            state["v16_physx_frame"] = int(state.get("v16_physx_frame", 0)) + 1
            state["v16_sim_time_s"] = float(state.get("v16_sim_time_s", 0.0)) + step_dt
    except Exception:
        pass
    if state["finished"]:
        return
    phase = state["phase"]
    if phase in {"close_gripper", "verify_grasp_contact"}:
        try:
            state["v9_physx_tick"] = int(state.get("v9_physx_tick", 0)) + 1
            snap = _v9_gripper_snapshot()
            f1, f2 = snap["finger1"], snap["finger2"]
            if phase == "close_gripper":
                state["v11_drive_frame"] = int(state.get("v11_drive_frame", 0)) + 1
                _v11_log_close_drive_targets("PHYSX_%05d" % state["v11_drive_frame"])
                state["v12_contact_frame"] = int(state.get("v12_contact_frame", 0)) + 1
                gate = _v13_update_close_contact_gate(f1, f2)
                if state["v12_contact_frame"] % CLOSE_CONTACT_LOG_INTERVAL_FRAMES == 0:
                    _v12_log_close_contact_snapshot(state["v12_contact_frame"], f1, f2)
                    print("[V13 CLOSE GATE PHYSX %05d] F1_cube=%s(%d) F2_cube=%s(%d) | F1_slow=%s F2_slow=%s | stable=%d/%d | data_error=%s" % (
                        state["v12_contact_frame"],
                        gate["finger1_cube_contact"], gate["finger1_contact_count"],
                        gate["finger2_cube_contact"], gate["finger2_contact_count"],
                        gate["finger1_slow"], gate["finger2_slow"],
                        state["v13_close_contact_stable_frames"],
                        CLOSE_CONTACT_STABLE_FRAMES_REQUIRED, gate["error"]))
            else:
                left_contact, _ = _finger_contacts_cube("openarm_finger_joint1")
                right_contact, _ = _finger_contacts_cube("openarm_finger_joint2")
                print("[V9 PHYSX %05d CONTACT] F1contact=%s F2contact=%s | F1=%.6f/%.6f | F2=%.6f/%.6f | contact_stable=%d/%d" % (
                    state["v9_physx_tick"], left_contact, right_contact,
                    f1["position"], f1["velocity"], f2["position"], f2["velocity"],
                    state["contact_stable_frames"], CONTACT_STABLE_FRAMES_REQUIRED))
        except Exception as exc:
            if phase == "close_gripper":
                state["v13_close_contact_stable_frames"] = 0
                state["v13_close_gate_state"] = {
                    "finger1_cube_contact": False, "finger2_cube_contact": False,
                    "finger1_slow": False, "finger2_slow": False,
                    "finger1_contact_count": 0, "finger2_contact_count": 0,
                    "finger1_available": False, "finger2_available": False,
                    "error": "%s: %s" % (type(exc).__name__, exc),
                }
            print("[V9 PHYSX GRIPPER AUDIT ERROR] %s: %s" % (type(exc).__name__, exc))
    if phase in {"lift", "verify_lift"}:
        capture = io.StringIO()
        try:
            state["lift_physics_frame"] += 1
            current_frame = state["lift_physics_frame"]
            # Capture the complete existing V14/V15 per-frame diagnostic block,
            # then persist it immediately. This avoids dependence on the Kit
            # Script Editor console's finite scrollback buffer.
            with contextlib.redirect_stdout(capture):
                _v8_log_every_step(current_frame, dt)
            _v16_capture_lift_frame(current_frame, dt)
            frame_text = capture.getvalue()
            written = _v15_append_lift_log(frame_text)
            print("[V15.1 FRAME CAPTURE] frame=%d chars=%d persistent_write=%s" % (
                current_frame, len(frame_text), written))
        except Exception as exc:
            partial_text = capture.getvalue()
            if partial_text:
                _v15_append_lift_log(partial_text)
            error_text = "V15.1 LIFT PER-FRAME READ ERROR frame=%s: %s: %s\n" % (
                state.get("lift_physics_frame"), type(exc).__name__, exc)
            _v15_append_lift_log(error_text)
            print(error_text.rstrip())
        return

    if phase not in {"target_wait_stable", "target_motion", "target_stop_settle"}:
        return

    try:
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            return
        dc = state["dynamic_control"]
        if dc is None:
            raise RuntimeError("Dynamic Control interface is unavailable.")
        if state["dynamic_cube_handle"] is None:
            handle = dc.get_rigid_body(CUBE_PATH)
            if not handle:
                raise RuntimeError("Dynamic Control could not resolve rigid body: " + CUBE_PATH)
            state["dynamic_cube_handle"] = handle
            print("Dynamic Control rigid-body handle READY:", CUBE_PATH)

        handle = state["dynamic_cube_handle"]
        pose = dc.get_rigid_body_pose(handle)
        position = np.array([float(pose.p.x), float(pose.p.y), float(pose.p.z)], dtype=float)
        velocity_value = dc.get_rigid_body_linear_velocity(handle)
        velocity = np.array([
            float(velocity_value.x), float(velocity_value.y), float(velocity_value.z)
        ], dtype=float)
        speed = float(np.linalg.norm(velocity))
        expected_center_z = float(state["table_max"][2] + CUBE_SIZE_M * 0.5)

        if phase == "target_wait_stable":
            state["dynamic_total_elapsed"] += dt
            stable = (
                speed <= DYNAMIC_VELOCITY_TOLERANCE_M_S
                and abs(float(position[2]) - expected_center_z) <= DYNAMIC_TABLE_HEIGHT_TOLERANCE_M
            )
            state["dynamic_stable_frames"] = state["dynamic_stable_frames"] + 1 if stable else 0
            if (state["dynamic_total_elapsed"] >= DYNAMIC_START_TIMEOUT_S
                    and state["dynamic_stable_frames"] < DYNAMIC_START_STABLE_FRAMES):
                raise RuntimeError(
                    "Cube did not settle on the table before motion. position=%s velocity=%s expected_center_z=%.5f"
                    % (tuple(np.round(position, 6)), tuple(np.round(velocity, 6)), expected_center_z)
                )
            if state["dynamic_stable_frames"] >= DYNAMIC_START_STABLE_FRAMES:
                end_x = float(position[0]) + DYNAMIC_TARGET_EXPECTED_DX_M
                if end_x + CUBE_SIZE_M * 0.5 > float(state["table_max"][0]) - 0.002:
                    raise RuntimeError(
                        "Planned +X motion would move the cube beyond the table edge: end_x=%.5f table_max_x=%.5f"
                        % (end_x, float(state["table_max"][0]))
                    )
                state["dynamic_start_position"] = position.copy()
                state["dynamic_elapsed"] = 0.0
                state["dynamic_total_elapsed"] = 0.0
                state["dynamic_stable_frames"] = 0
                state["dynamic_log_elapsed"] = 0.0
                state["phase"] = "target_motion"
                print("Cube stable on table before motion:", tuple(np.round(position, 6)))
                print("Starting +X motion: %.3f m/s for %.2f s; expected dx=%.5f m" % (
                    DYNAMIC_TARGET_SPEED_M_S, DYNAMIC_TARGET_DURATION_S, DYNAMIC_TARGET_EXPECTED_DX_M))
            return

        if phase == "target_motion":
            dc.set_rigid_body_linear_velocity(
                handle, carb.Float3(DYNAMIC_TARGET_SPEED_M_S, 0.0, 0.0)
            )
            state["dynamic_elapsed"] += dt
            state["dynamic_log_elapsed"] += dt
            if state["dynamic_log_elapsed"] >= 0.50 or state["dynamic_elapsed"] >= DYNAMIC_TARGET_DURATION_S:
                state["dynamic_log_elapsed"] = 0.0
                print("Dynamic target sample: t=%.3f s position=%s velocity=%s" % (
                    min(state["dynamic_elapsed"], DYNAMIC_TARGET_DURATION_S),
                    tuple(np.round(position, 6)), tuple(np.round(velocity, 6))))
            if state["dynamic_elapsed"] >= DYNAMIC_TARGET_DURATION_S:
                dc.set_rigid_body_linear_velocity(handle, carb.Float3(0.0, 0.0, 0.0))
                state["dynamic_stop_position"] = position.copy()
                state["dynamic_elapsed"] = 0.0
                state["dynamic_stable_frames"] = 0
                state["phase"] = "target_stop_settle"
                print("Cube motion command stopped. Position at stop:", tuple(np.round(position, 6)))
            return

        if phase == "target_stop_settle":
            state["dynamic_elapsed"] += dt
            stable = (
                speed <= DYNAMIC_VELOCITY_TOLERANCE_M_S
                and abs(float(position[2]) - expected_center_z) <= DYNAMIC_TABLE_HEIGHT_TOLERANCE_M
            )
            state["dynamic_stable_frames"] = state["dynamic_stable_frames"] + 1 if stable else 0
            if (state["dynamic_elapsed"] > DYNAMIC_STOP_TIMEOUT_S
                    and state["dynamic_stable_frames"] < DYNAMIC_STOP_STABLE_FRAMES):
                raise RuntimeError(
                    "Cube failed post-motion settle. position=%s velocity=%s"
                    % (tuple(np.round(position, 6)), tuple(np.round(velocity, 6)))
                )
            if state["dynamic_stable_frames"] >= DYNAMIC_STOP_STABLE_FRAMES:
                start = state["dynamic_start_position"]
                displacement = position - start
                dx = float(displacement[0])
                ratio = dx / DYNAMIC_TARGET_EXPECTED_DX_M
                if not (DYNAMIC_DISPLACEMENT_MIN_RATIO <= ratio <= DYNAMIC_DISPLACEMENT_MAX_RATIO):
                    raise RuntimeError("Dynamic target X displacement out of tolerance: %.5f m (ratio %.1f%%)." % (
                        dx, 100.0 * ratio))
                if abs(float(displacement[1])) > DYNAMIC_MAX_Y_DRIFT_M:
                    raise RuntimeError("Dynamic target lateral drift exceeded tolerance: %.5f m." % displacement[1])
                if abs(float(position[2]) - expected_center_z) > DYNAMIC_TABLE_HEIGHT_TOLERANCE_M:
                    raise RuntimeError("Dynamic target is not at the expected table-supported height.")
                state["dynamic_final_position"] = position.copy()
                state["phase"] = "target_stable"
                print("Dynamic target MOVE-THEN-STOP PASS")
                print("  Start position (m):", tuple(np.round(start, 6)))
                print("  Final position (m):", tuple(np.round(position, 6)))
                print("  Measured displacement (m):", tuple(np.round(displacement, 6)))
                print("  Expected +X displacement (m): %.5f" % DYNAMIC_TARGET_EXPECTED_DX_M)
                print("  Displacement ratio: %.1f%%" % (100.0 * ratio))
                print("  Final velocity (m/s):", tuple(np.round(velocity, 6)))
                print("Target stable. Proceeding to fresh wrist-camera RGB-D localization.")

    except Exception as exc:
        state["dynamic_error"] = "%s: %s" % (type(exc).__name__, exc)
        state["phase"] = "target_motion_error"
        
import numpy as np

def diagnostic_gripper_tcp_mismatch(
    link7_body_handle,
    target_tcp_world: np.ndarray,
    tool_offset_local: np.ndarray,
    f1_center_world: np.ndarray,
    f2_center_world: np.ndarray,
    cube_center_world: np.ndarray
):
    """
    Read-only comparison of commanded TCP, link7 TCP, finger AABB midpoint, and cube center.
    link7_body_handle: dynamic_control rigid-body handle for link7.
    target_tcp_world: IK target TCP in world coordinates (x, y, z).
    tool_offset_local: configured TOOL_OFFSET_IN_LINK7_M in link7-local coordinates.
    f1_center_world: finger 1 collision-bounds center in world coordinates.
    f2_center_world: finger 2 collision-bounds center in world coordinates.
    cube_center_world: cube rigid-body center in world coordinates.
    """
    from omni.isaac.dynamic_control import _dynamic_control
    dc = _dynamic_control.acquire_dynamic_control_interface()

    # Read the link7 world pose.
    link7_pose = dc.get_rigid_body_pose(link7_body_handle)
    l7_pos = np.array([link7_pose.p.x, link7_pose.p.y, link7_pose.p.z])
    l7_rot_gf = np.array([link7_pose.r.w, link7_pose.r.x, link7_pose.r.y, link7_pose.r.z]) # w x y z

    # Rotate the configured link7-local TCP offset into world coordinates.
    def q_rotate_vec(q_wxyz, v):
        qw,qx,qy,qz = q_wxyz
        vx,vy,vz = v
        # q*v*q.conj
        t0 = -qx*vx - qy*vy - qz*vz
        t1 = qw*vx + qy*vz - qz*vy
        t2 = qw*vy + qz*vx - qx*vz
        t3 = qw*vz + qx*vy - qy*vx
        res_x = -t0*qx + t1*qw - t2*qz + t3*qy
        res_y = -t0*qy + t1*qz + t2*qw - t3*qx
        res_z = -t0*qz - t1*qy + t2*qx + t3*qw
        return np.array([res_x, res_y, res_z])

    offset_world = q_rotate_vec(l7_rot_gf, tool_offset_local)
    actual_tcp_world = l7_pos + offset_world

    # Approximate midpoint of the two whole-finger collision bounds.
    finger_mid_world = (np.array(f1_center_world) + np.array(f2_center_world)) / 2.0

    # Compute offsets in meters and millimeters.
    err_target_vs_actual_tcp = actual_tcp_world - target_tcp_world
    err_tcp_vs_fingermid = finger_mid_world - actual_tcp_world
    err_fingermid_vs_cube = finger_mid_world - cube_center_world

    print("\n" + "="*75)
    print("【Legacy whole-finger AABB-center diagnostic; NOT the inward support-surface centroid】")
    print(f"IK target TCP                 : X={target_tcp_world[0]:.4f} Y={target_tcp_world[1]:.4f} Z={target_tcp_world[2]:.4f}")
    print(f"link7 plus configured TCP     : X={actual_tcp_world[0]:.4f} Y={actual_tcp_world[1]:.4f} Z={actual_tcp_world[2]:.4f}")
    print(f"Whole-finger AABB midpoint (approx.) : X={finger_mid_world[0]:.4f} Y={finger_mid_world[1]:.4f} Z={finger_mid_world[2]:.4f}")
    print(f"Cube rigid-body center        : X={cube_center_world[0]:.4f} Y={cube_center_world[1]:.4f} Z={cube_center_world[2]:.4f}")
    print("-"*75)
    print(f"Target-to-actual TCP offset (mm): dx={err_target_vs_actual_tcp[0]*1000:.1f} dy={err_target_vs_actual_tcp[1]*1000:.1f} dz={err_target_vs_actual_tcp[2]*1000:.1f}")
    print(f"TCP-to-whole-finger AABB midpoint (mm): dx={err_tcp_vs_fingermid[0]*1000:.1f} dy={err_tcp_vs_fingermid[1]*1000:.1f} dz={err_tcp_vs_fingermid[2]*1000:.1f}")
    print(f"AABB midpoint-to-cube offset (mm): dx={err_fingermid_vs_cube[0]*1000:.1f} dy={err_fingermid_vs_cube[1]*1000:.1f} dz={err_fingermid_vs_cube[2]*1000:.1f}")
    print("="*75 + "\n")

    # This legacy AABB comparison is not a TCP calibration verdict.
    thresh_mm = 5.0
    delta_norm_mm = np.linalg.norm(err_tcp_vs_fingermid)*1000
    if delta_norm_mm > thresh_mm:
        print(f"NOTE: whole-finger AABB midpoint differs from configured TCP by {delta_norm_mm:.1f} mm (> {thresh_mm} mm). This is not the V18 inward support-surface centroid.")
        print("Do not infer a root cause or modify TOOL_OFFSET_IN_LINK7_M from this legacy AABB measurement.")
    else:
        print("NOTE: whole-finger AABB midpoint only; this does not certify the V18 support-surface/TCP alignment.")

def _initialize():
    from isaacsim.core.prims import SingleArticulation

    stage = omni.usd.get_context().get_stage()
    if stage is None or not stage.GetPrimAtPath(ARM_ROOT).IsValid():
        raise RuntimeError("OpenArm articulation not found at " + ARM_ROOT)

    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_cartesian_pick_place")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles are not initialized.")
    dof_names = list(robot.dof_names)
    missing = [name for name in JOINT_NAMES + [GRIPPER_NAME] if name not in dof_names]
    if missing:
        raise RuntimeError("Missing articulation DOFs: " + ", ".join(missing))

    joint_prims = []
    drives = []
    for path in JOINT_PATHS:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Missing arm joint: " + path)
        drive = UsdPhysics.DriveAPI.Get(prim, "angular")
        if not drive or not drive.GetTargetPositionAttr().IsValid():
            raise RuntimeError("Missing angular drive: " + path)
        joint_prims.append(prim)
        drives.append(drive)

    gripper_prim = stage.GetPrimAtPath(GRIPPER_PATH)
    if not gripper_prim.IsValid():
        raise RuntimeError("Missing gripper joint: " + GRIPPER_PATH)
    gripper_drive = UsdPhysics.DriveAPI.Get(gripper_prim, "linear")
    if not gripper_drive or not gripper_drive.GetTargetPositionAttr().IsValid():
        raise RuntimeError("Missing linear gripper drive: " + GRIPPER_PATH)

    table_prim = stage.GetPrimAtPath(TABLE_PATH)
    cube_prim = stage.GetPrimAtPath(CUBE_PATH)
    if not table_prim.IsValid() or not cube_prim.IsValid():
        raise RuntimeError("Demo table/cube missing; run test/10_GRASP_DEMO_SCENE_CREATED.py first.")
    if not cube_prim.HasAPI(UsdPhysics.RigidBodyAPI) or not cube_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Demo cube must have rigid-body and collision APIs.")

    state["dynamic_control"] = _dynamic_control.acquire_dynamic_control_interface()
    if state["dynamic_control"] is None:
        raise RuntimeError("Could not acquire Isaac Sim Dynamic Control interface.")
    state["dynamic_physics_subscription"] = omni.physx.get_physx_interface().subscribe_physics_step_events(
        _dynamic_target_physics_step
    )
    if state["dynamic_physics_subscription"] is None:
        raise RuntimeError("Could not subscribe to PhysX physics-step events for dynamic target control.")
    print("Dynamic target physics-step callback READY.")

    if not state["gripper_contact_sensors"]:
        _configure_gripper_contact_sensors(stage)
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    table_range = bbox.ComputeWorldBound(table_prim).ComputeAlignedRange()
    table_min, table_max = table_range.GetMin(), table_range.GetMax()

    child_rel = joint_prims[-1].GetRelationship("physics:body1")
    child_bodies = child_rel.GetTargets() if child_rel else []
    if not child_bodies:
        raise RuntimeError("Joint 7 has no child link (physics:body1).")

    state["robot"] = robot
    state["dof_names"] = list(dof_names)
    state["joint_indices"] = np.array([dof_names.index(name) for name in JOINT_NAMES], dtype=int)
    state["gripper_index"] = dof_names.index(GRIPPER_NAME)
    state["gripper_joint_indices"] = np.array([
        dof_names.index("openarm_finger_joint1"),
        dof_names.index("openarm_finger_joint2"),
    ], dtype=int)
    state["drives"] = drives
    state["gripper_attr"] = gripper_drive.GetTargetPositionAttr()
    state["joint_prims"] = joint_prims
    state["tool_body_path"] = str(child_bodies[0])
    state["table_min"] = _vec3(table_min)
    state["table_max"] = _vec3(table_max)
    state["cube_initial_position"] = None
    state["cube_start_z"] = None
    _v16_reset_log()

    # V18 reports the inward-facing collision-surface area-centroid midpoint without
    # changing the configured TCP offset or any motion/physics parameter.
    try:
        _v18_calibrate_gripper_center(stage)
    except Exception as exc:
        print("V18 geometric gripping-center calibration unavailable:", repr(exc))
    print(f"Configured TCP offset in link7 (m): {TOOL_OFFSET_IN_LINK7_M}")

    actual_deg = np.degrees(np.asarray(robot.get_joint_positions(state["joint_indices"]), dtype=float))
    _sync_joint_trajectory_to_measurement()
    print("Measured arm pose at PhysX initialization (deg):", tuple(np.round(actual_deg, 2)))
    state["align_start_deg"] = actual_deg.copy()
    state["align_target_deg"] = PREGRASP_DEG.copy()
    # First settle at the saved scene pose, then move to PREGRASP_DEG.
    # Vision capture must not start until this wrist-camera observation pose.
    state["phase"] = "startup_settle"
    state["phase_time"] = 0.0
    state["vision_wait_elapsed"] = 0.0
    state["stable_frames"] = 0
    state["last_joint_report_time"] = 0.0
    gripper_position = np.asarray(robot.get_joint_positions(), dtype=float)[state["gripper_index"]]
    state["gripper_target_position"] = float(gripper_position)
    state["gripper_attr"].Set(float(gripper_position))
    print("Measured gripper position at PhysX initialization (m): %.4f" % gripper_position)
    # Overwrite any stale target left by a prior run before beginning motion.
    for value, drive in zip(actual_deg, drives):
        drive.GetTargetPositionAttr().Set(float(value))
    print("Preflight: articulation, 7 arm drives, gripper, 2 finger contact reports, table, and dynamic cube READY")
    print("V11-V17 diagnostics enabled; V18 adds area-centroid gripping geometry and read-only per-joint GRASP tracking/limiter logs.")
    print("Joint command limits: max speed=%.2f rad/s max acceleration=%.2f rad/s^2" % (
        MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_ACCELERATION_RAD_S2))
    print("DOF order:", dof_names)
    print("Tool frame:", state["tool_body_path"], "local TCP offset:", tuple(np.round(TOOL_OFFSET_IN_LINK7_M, 4)))
    print("Table bounds (m):", tuple(np.round(state["table_min"], 4)), "to", tuple(np.round(state["table_max"], 4)))
    print("Dynamic V1 sequence: PREGRASP -> wait cube stable -> +X move 0.015 m/s for 2.50 s -> stop/settle -> fresh RGB-D localization -> grasp/place/HOME")
    print("V15.1 READ-ONLY LIFT TRACE: every PhysX frame is captured from Frame 1 and flushed to a persistent full log; includes contact geometry, local contact positions, normal/tangent impulse decomposition, contact migration, finger/Cube/Table contacts, and cube-TCP motion; no targets/settings are authored.")
    _initialize_vision_camera()
    print("Vision camera initialized. Arm will move to PREGRASP before image capture.")


def _prepare_cartesian_waypoints():
    measured_pregrasp_position, pregrasp_rotation = _tool_pose()
    cube = state["cube_initial_position"]
    pregrasp_position = cube + np.array([0.0, 0.0, PREGRASP_HEIGHT_M])
    state["start_position"] = pregrasp_position.copy()
    state["start_rotation"] = pregrasp_rotation.copy()
    grasp_position = cube.copy()
    grasp_position[2] += GRASP_TCP_ABOVE_CUBE_CENTER_M
    lift_position = pregrasp_position.copy()
    place_position = np.array(
        [
            PLACE_XY_M[0],
            PLACE_XY_M[1],
            state["table_max"][2] + CUBE_SIZE_M * 0.5 + GRASP_TCP_ABOVE_CUBE_CENTER_M,
        ],
        dtype=float,
    )
    place_approach = place_position + np.array([0.0, 0.0, PLACE_APPROACH_HEIGHT_M])
    state["waypoints"] = {
        "pregrasp": pregrasp_position.copy(),
        "grasp": grasp_position,
        "lift": lift_position,
        "place_approach": place_approach,
        "place": place_position,
        "retreat": place_approach.copy(),
    }
    print("Measured PREGRASP seed (m):", tuple(np.round(measured_pregrasp_position, 4)))
    print("Cartesian pregrasp target (m):", tuple(np.round(pregrasp_position, 4)))
    print("Seed-to-target offset (m):", tuple(np.round(measured_pregrasp_position - pregrasp_position, 4)))
    print("TCP grasp height above cube center (m): %.3f" % GRASP_TCP_ABOVE_CUBE_CENTER_M)
    print("Captured PREGRASP orientation; correcting TCP over cube before descent.")
    _set_cartesian_phase("pregrasp", pregrasp_position, pregrasp_rotation)


def _begin_return_home():
    state["phase"] = "return_home"
    state["phase_time"] = 0.0
    state["stable_frames"] = 0
    state["last_joint_report_time"] = 0.0
    actual = np.asarray(state["robot"].get_joint_positions(state["joint_indices"]), dtype=float)
    _sync_joint_trajectory_to_measurement()
    state["align_start_deg"] = np.degrees(actual)
    state["align_target_deg"] = HOME_DEG.copy()
    print("Retreat complete; returning smoothly to HOME with joint feedback.")


def _update_joint_transition():
    actual_rad = np.asarray(state["robot"].get_joint_positions(state["joint_indices"]), dtype=float)
    actual = np.degrees(actual_rad)
    velocity = np.degrees(np.asarray(state["robot"].get_joint_velocities(state["joint_indices"]), dtype=float))
    duration = ALIGN_PREGRASP_SECONDS
    progress = min(state["phase_time"] / duration, 1.0)
    eased = progress * progress * (3.0 - 2.0 * progress)
    target = state["align_start_deg"] + eased * (state["align_target_deg"] - state["align_start_deg"])
    if progress >= 1.0:
        target = state["align_target_deg"]
    dt = max(float(state["control_dt"]), 1.0e-4)
    commanded_q = _advance_joint_command(np.radians(target), dt)
    for value, drive in zip(np.degrees(commanded_q), state["drives"]):
        drive.GetTargetPositionAttr().Set(float(value))

    error = float(np.max(np.abs(state["align_target_deg"] - actual)))
    speed = float(np.max(np.abs(velocity)))
    settled = progress >= 1.0 and error <= JOINT_POSITION_TOLERANCE_DEG and speed <= JOINT_VELOCITY_TOLERANCE_DEG_S
    state["stable_frames"] = state["stable_frames"] + 1 if settled else 0
    if state["phase_time"] >= duration and state["phase_time"] - state["last_joint_report_time"] >= 1.0:
        print("%s feedback: max error=%.3f deg speed=%.3f deg/s stable=%d/%d" % (
            state["phase"], error, speed, state["stable_frames"], STABLE_FRAMES_REQUIRED))
        state["last_joint_report_time"] = state["phase_time"]

    if state["stable_frames"] >= STABLE_FRAMES_REQUIRED:
        if state["phase"] == "align_pregrasp":
            print("PREGRASP joint pose reached and settled; waiting for cube to settle before dynamic motion.")
            state["phase"] = "target_wait_stable"
            state["phase_time"] = 0.0
            state["dynamic_total_elapsed"] = 0.0
            state["dynamic_stable_frames"] = 0
            state["dynamic_elapsed"] = 0.0
        else:
            _set_gripper_target(OPEN_POSITION_M)
            _stop("===== CARTESIAN PICK/PLACE COMPLETE: cube placed and arm returned HOME =====")
    elif state["phase_time"] > duration + JOINT_TRANSITION_EXTRA_TIMEOUT_SECONDS:
        _stop("JOINT TRANSITION TIMEOUT after %.1f s at %s; next task phase was not started." % (
            duration + JOINT_TRANSITION_EXTRA_TIMEOUT_SECONDS, state["phase"]))


def _v9_gripper_snapshot():
    """Read both finger DOFs without changing controller or physics state."""
    items = _finger_joint_state()
    by_name = {item["name"]: item for item in items}
    return {
        "finger1": by_name.get("openarm_finger_joint1", {"position": float("nan"), "velocity": float("nan")}),
        "finger2": by_name.get("openarm_finger_joint2", {"position": float("nan"), "velocity": float("nan")}),
    }


def _v9_audit_enter(phase, reason):
    now = time.perf_counter()
    snap = _v9_gripper_snapshot()
    if state.get("v9_audit_start") is None:
        state["v9_audit_start"] = now
    state["v9_phase_audit"].append({
        "phase": phase, "enter": now, "exit": None,
        "exit_reason": None, "exit_snapshot": None,
    })
    print("[V9 STATE ENTER] %s | t=%.3fs | reason=%s | F1=%.6f/%.6f F2=%.6f/%.6f" % (
        phase, now - state["v9_audit_start"], reason,
        snap["finger1"]["position"], snap["finger1"]["velocity"],
        snap["finger2"]["position"], snap["finger2"]["velocity"]))


def _v9_audit_exit(phase, reason):
    now = time.perf_counter()
    snap = _v9_gripper_snapshot()
    records = state.get("v9_phase_audit", [])
    record = next((item for item in reversed(records)
                   if item["phase"] == phase and item["exit"] is None), None)
    if record is not None:
        record["exit"] = now
        record["exit_reason"] = reason
        record["exit_snapshot"] = snap
    origin = state.get("v9_audit_start") or now
    print("[V9 STATE EXIT ] %s | t=%.3fs | reason=%s | F1=%.6f/%.6f F2=%.6f/%.6f" % (
        phase, now - origin, reason,
        snap["finger1"]["position"], snap["finger1"]["velocity"],
        snap["finger2"]["position"], snap["finger2"]["velocity"]))


def _v9_print_audit_table():
    records = state.get("v9_phase_audit", [])
    if not records:
        return
    origin = state.get("v9_audit_start") or records[0]["enter"]
    print("\n[V9 STATE TRANSITION AUDIT]")
    print("phase | enter(s) | exit(s) | duration(s) | exit F1 pos/vel | exit F2 pos/vel | reason")
    for item in records:
        end = item["exit"]
        snap = item["exit_snapshot"] or _v9_gripper_snapshot()
        f1, f2 = snap["finger1"], snap["finger2"]
        duration = (end - item["enter"]) if end is not None else float("nan")
        print("%s | %.3f | %s | %.3f | %.6f/%.6f | %.6f/%.6f | %s" % (
            item["phase"], item["enter"] - origin,
            "OPEN" if end is None else "%.3f" % (end - origin), duration,
            f1["position"], f1["velocity"], f2["position"], f2["velocity"],
            item["exit_reason"] or "still active"))


def _begin_close():
    before = _v9_gripper_snapshot()
    print("[V9 CLOSE START] before command | F1 pos=%.6f vel=%.6f | F2 pos=%.6f vel=%.6f" % (
        before["finger1"]["position"], before["finger1"]["velocity"],
        before["finger2"]["position"], before["finger2"]["velocity"]))
    state["phase"] = "close_gripper"
    state["phase_time"] = 0.0
    state["gripper_stable_frames"] = 0
    state["v11_last_drive_targets"] = None
    state["v11_drive_frame"] = 0
    state["v12_contact_frame"] = 0
    state["v13_close_contact_stable_frames"] = 0
    state["v13_close_gate_last_report_time"] = 0.0
    state["v13_close_gate_state"] = {
        "finger1_cube_contact": False, "finger2_cube_contact": False,
        "finger1_slow": False, "finger2_slow": False,
        "finger1_contact_count": 0, "finger2_contact_count": 0,
        "finger1_available": False, "finger2_available": False,
        "error": None,
    }
    _v12_log_mimic_metadata(omni.usd.get_context().get_stage())
    _v11_log_close_drive_targets("BEFORE_CLOSE_WRITE")
    _set_gripper_target(CLOSE_POSITION_M)
    _v11_log_close_drive_targets("AFTER_CLOSE_WRITE")
    state["v9_close_target_write_time"] = time.perf_counter()
    print("[V9 CLOSE TARGET] t=%.6f | target=%.6f m | drive_attr=%.6f m" % (
        state["v9_close_target_write_time"], CLOSE_POSITION_M,
        float(state["gripper_attr"].Get())))
    _v9_audit_enter("close_gripper", "GRASP waypoint reached; close target written")
    print("At grasp Cartesian pose; closing gripper.")


def _begin_grasp_contact_check():
    _v9_audit_exit("close_gripper", "V13: bilateral GraspCube contact and both finger speeds remained within tolerance for the required consecutive PhysX frames; phase_time>=1.2 s")
    # Capture the read-only geometry/contact snapshot after the bilateral-contact close gate.
    _run_grasp_geometry_diagnostics()
    state["phase"] = "verify_grasp_contact"
    state["phase_time"] = 0.0
    state["contact_stable_frames"] = 0
    state["last_contact_report_time"] = 0.0
    _v9_audit_enter("verify_grasp_contact", "close_gripper condition passed; begin bilateral contact check")
    print("[V9] Entered contact verification; this message does not assert positional closure.")


def _begin_open():
    state["phase"] = "open_gripper"
    state["phase_time"] = 0.0
    state["gripper_stable_frames"] = 0
    _set_gripper_target(OPEN_POSITION_M)
    print("At place Cartesian pose; opening gripper.")


def _on_waypoint_reached():
    phase = state["phase"]
    rotation = state["start_rotation"]
    points = state["waypoints"]
    if phase == "pregrasp":
        _v16_capture_pregrasp_geometry()
        _set_cartesian_phase("grasp", points["grasp"], rotation)
    elif phase == "grasp":
        tcp_position, _ = _tool_pose()
        cube_position = _world_position(CUBE_PATH)
        print("TCP at grasp (m):", tuple(np.round(tcp_position, 4)))
        print("Cube center at grasp (m):", tuple(np.round(cube_position, 4)))
        print("TCP-to-cube center offset (m):", tuple(np.round(tcp_position - cube_position, 4)))
        try:
            from omni.isaac.dynamic_control import _dynamic_control
            dc = _dynamic_control.acquire_dynamic_control_interface()
            link7_handle = dc.get_rigid_body(state["tool_body_path"])

            # IK target TCP for the grasp waypoint.
            target_grasp_tcp = points["grasp"]

            # Read the existing whole-finger collision AABB centers (legacy diagnostic only).
            stage = omni.usd.get_context().get_stage()
            finger_specs = [
                ("openarm_finger_joint1", "openarm_finger_joint1"),
                ("openarm_finger_joint2", "openarm_finger_joint2"),
            ]
            bounds_dict = {}
            for label, joint_name in finger_specs:
                joint_path = ARM_ROOT + "/joints/" + joint_name
                joint_prim = stage.GetPrimAtPath(joint_path)
                rel = joint_prim.GetRelationship("physics:body1")
                body_targets = rel.GetTargets()
                body_path = str(body_targets[0])
                bds, _ = _collision_geometry_world_bounds(body_path, "DIAG_TCP")
                bounds_dict[joint_name] = bds

            f1_center = bounds_dict["openarm_finger_joint1"]["center"]
            f2_center = bounds_dict["openarm_finger_joint2"]["center"]
            cube_physx_pos, _ = _physx_cube_state()

            # Print the legacy AABB diagnostic.
            diagnostic_gripper_tcp_mismatch(
                link7_body_handle=link7_handle,
                target_tcp_world=target_grasp_tcp,
                tool_offset_local=TOOL_OFFSET_IN_LINK7_M,
                f1_center_world=f1_center,
                f2_center_world=f2_center,
                cube_center_world=cube_physx_pos
            )
        except Exception as diag_err:
            print("[DIAGNOSTIC WARNING] Legacy AABB diagnostic failed; the main sequence is unaffected:", str(diag_err))
        _begin_close()
    elif phase == "lift":
        state["phase"] = "verify_lift"
        state["phase_time"] = 0.0
        state["cube_max_lift_z"] = state["cube_start_z"]
        print("Lift waypoint reached; verifying cube motion.")
    elif phase == "place_approach":
        _set_cartesian_phase("place", points["place"], rotation)
    elif phase == "place":
        state["phase"] = "place_settle"
        state["phase_time"] = 0.0
        print("Place waypoint reached; settling before release.")
    elif phase == "release_clearance":
        print("Release clearance reached; confirming gripper opening again.")
        _begin_open()
    elif phase == "retreat":
        _set_cartesian_phase("return_pregrasp", points["pregrasp"], rotation)
    elif phase == "return_pregrasp":
        _begin_return_home()



def _v18_log_grasp_joint_diagnostics(now):
    """Persist per-joint GRASP tracking and limiter evidence without changing control."""
    if state.get("phase") != "grasp":
        return
    should_print = (
        now - float(state.get("v18_grasp_joint_last_log_time", 0.0))
        >= V18_GRASP_JOINT_LOG_INTERVAL_S
    )
    if should_print:
        state["v18_grasp_joint_last_log_time"] = float(now)

    try:
        robot = state["robot"]
        indices = state["joint_indices"]
        actual_q = np.asarray(robot.get_joint_positions(indices), dtype=float)
        all_velocity = np.asarray(robot.get_joint_velocities(), dtype=float)
        actual_velocity = all_velocity[indices]
        command_q = np.asarray(state["joint_command_position"], dtype=float)
        command_velocity = np.asarray(state["joint_command_velocity"], dtype=float)
        tracking_error = actual_q - command_q
        drive_targets_deg = np.asarray([
            float(drive.GetTargetPositionAttr().Get())
            if drive and drive.GetTargetPositionAttr().IsValid() else float("nan")
            for drive in state["drives"]
        ], dtype=float)
        drive_targets_rad = np.radians(drive_targets_deg)

        previous_time = state.get("v18_prev_log_time")
        previous_actual_velocity = state.get("v18_prev_log_actual_velocity")
        previous_command_velocity = state.get("v18_prev_log_command_velocity")
        sample_dt = (float(now) - float(previous_time)) if previous_time is not None else None
        if sample_dt is not None and sample_dt > 1.0e-6:
            actual_acceleration = (actual_velocity - previous_actual_velocity) / sample_dt
            command_acceleration = (command_velocity - previous_command_velocity) / sample_dt
        else:
            actual_acceleration = np.full(7, np.nan)
            command_acceleration = np.full(7, np.nan)

        speed_hit = np.asarray(state.get("v18_last_speed_limit_hit", np.zeros(7, dtype=bool)), dtype=bool)
        accel_hit = np.asarray(state.get("v18_last_accel_limit_hit", np.zeros(7, dtype=bool)), dtype=bool)
        speed_counts = np.asarray(state.get("v18_speed_limit_hit_count", np.zeros(7, dtype=int)), dtype=int)
        accel_counts = np.asarray(state.get("v18_accel_limit_hit_count", np.zeros(7, dtype=int)), dtype=int)
        sample = {
            "type": "V18_GRASP_JOINT_SAMPLE",
            "sample": int(state.get("v18_grasp_joint_sample_count", 0)) + 1,
            "elapsed_s": float(state.get("phase_time", 0.0)),
            "sample_dt_s": sample_dt,
            "joint_names": list(JOINT_NAMES),
            "actual_position_rad": actual_q.tolist(),
            "command_position_rad": command_q.tolist(),
            "tracking_error_actual_minus_command_rad": tracking_error.tolist(),
            "actual_velocity_rad_s": actual_velocity.tolist(),
            "command_velocity_rad_s": command_velocity.tolist(),
            "actual_acceleration_estimate_rad_s2": [float(x) if np.isfinite(x) else None for x in actual_acceleration],
            "command_acceleration_estimate_rad_s2": [float(x) if np.isfinite(x) else None for x in command_acceleration],
            "requested_velocity_before_speed_limit_rad_s": np.asarray(state.get("v18_last_requested_velocity", np.zeros(7))).tolist(),
            "velocity_after_speed_limit_rad_s": np.asarray(state.get("v18_last_speed_clipped_velocity", np.zeros(7))).tolist(),
            "requested_velocity_delta_before_acceleration_limit_rad_s": np.asarray(state.get("v18_last_requested_delta_velocity", np.zeros(7))).tolist(),
            "limited_command_velocity_rad_s": np.asarray(state.get("v18_last_limited_command_velocity", command_velocity)).tolist(),
            "drive_target_position_rad": drive_targets_rad.tolist(),
            "drive_target_minus_command_position_rad": (drive_targets_rad - command_q).tolist(),
            "drive_target_position_deg": drive_targets_deg.tolist(),
            "speed_limit_hit_this_control_tick": speed_hit.tolist(),
            "acceleration_limit_hit_this_control_tick": accel_hit.tolist(),
            "command_speed_at_limit_this_sample": (np.abs(command_velocity) >= MAX_JOINT_VELOCITY_RAD_S - V18_LIMIT_EPS_RAD).tolist(),
            "command_acceleration_at_limit_this_sample": (np.abs(command_acceleration) >= MAX_JOINT_ACCELERATION_RAD_S2 - V18_LIMIT_EPS_RAD).tolist(),
            "speed_limit_hit_count_cumulative": speed_counts.tolist(),
            "acceleration_limit_hit_count_cumulative": accel_counts.tolist(),
            "actual_speed_near_command_speed_cap": (np.abs(actual_velocity) >= 0.98 * MAX_JOINT_VELOCITY_RAD_S).tolist(),
            "actual_acceleration_near_configured_command_acceleration_cap": (
                np.abs(actual_acceleration) >= 0.98 * MAX_JOINT_ACCELERATION_RAD_S2
            ).tolist(),
            "configured_command_speed_limit_rad_s": float(MAX_JOINT_VELOCITY_RAD_S),
            "configured_command_acceleration_limit_rad_s2": float(MAX_JOINT_ACCELERATION_RAD_S2),
        }
        state["v18_grasp_joint_sample_count"] = sample["sample"]

        if not state.get("v18_grasp_joint_log_initialized", False):
            path = os.path.expanduser("~/openarm_v18_grasp_joint_diagnostics.jsonl")
            state["v18_grasp_joint_log_path"] = path
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "type": "V18_GRASP_JOINT_LOG_HEADER",
                    "description": "Read-only per-joint measurements during Cartesian GRASP; command/drive/physics settings are not modified by this logger.",
                    "joint_names": list(JOINT_NAMES),
                    "speed_limit_rad_s": float(MAX_JOINT_VELOCITY_RAD_S),
                    "acceleration_limit_rad_s2": float(MAX_JOINT_ACCELERATION_RAD_S2),
                    "units": "positions rad, velocities rad/s, accelerations rad/s^2, drive targets also provided in degrees",
                }, ensure_ascii=False) + "\n")
            state["v18_grasp_joint_log_initialized"] = True
            print("[V18 JOINT LOG] Persistent per-joint GRASP log:", path)

        with open(state["v18_grasp_joint_log_path"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()

        if should_print:
            print("[V18 GRASP JOINTS] t=%.2fs sample=%d (per-control-tick data is in JSONL)" % (sample["elapsed_s"], sample["sample"]))
            for i, name in enumerate(JOINT_NAMES):
                print(
                    "  %s actual=%.6f cmd=%.6f err=%+.6f vel=%+.6f cmd_vel=%+.6f "
                    "drive_target=%.6f rad (%+.3f deg) actual_accel=%+.4f cmd_accel=%+.4f "
                    "speed_hit=%s accel_hit=%s hit_counts=%d/%d" % (
                        name, actual_q[i], command_q[i], tracking_error[i], actual_velocity[i],
                        command_velocity[i], drive_targets_rad[i], drive_targets_deg[i],
                        actual_acceleration[i], command_acceleration[i],
                        bool(speed_hit[i]), bool(accel_hit[i]), int(speed_counts[i]), int(accel_counts[i])
                    )
                )
            print("  tracking_error_norm=%.6f rad | command_limit_hits(speed/accel)=%d/%d" % (
                float(np.linalg.norm(tracking_error)), int(np.sum(speed_counts)), int(np.sum(accel_counts))))

        state["v18_prev_log_actual_velocity"] = actual_velocity.copy()
        state["v18_prev_log_command_velocity"] = command_velocity.copy()
        state["v18_prev_log_time"] = float(now)
    except Exception as exc:
        print("[V18 JOINT LOG] Diagnostic sample unavailable:", repr(exc))

def _control_cartesian_waypoint(dt, now):
    position, rotation = _tool_pose()
    progress = min(state["phase_time"] / state["cartesian_segment_duration"], 1.0)
    eased = progress * progress * (3.0 - 2.0 * progress)
    target_position = state["phase_start_position"] + eased * (
        state["phase_target_position"] - state["phase_start_position"]
    )
    target_rotation = _interpolate_rotation(
        state["phase_start_rotation"], state["phase_target_rotation"], eased
    )
    position_error = target_position - position
    orientation_error = _rotation_error(target_rotation, rotation)
    position_norm = float(np.linalg.norm(position_error))
    orientation_norm = float(np.linalg.norm(orientation_error))

    jacobian = _build_jacobian(position)
    weighted_jacobian = jacobian.copy()
    rotation_weight = state["orientation_weight"]
    weighted_jacobian[3:, :] *= rotation_weight
    weighted_error = np.concatenate((position_error, rotation_weight * orientation_error))
    normal = weighted_jacobian @ weighted_jacobian.T + (DAMPING ** 2) * np.eye(6)
    delta_q = weighted_jacobian.T @ np.linalg.solve(normal, weighted_error)
    _v17_log_ik_diagnostics(
        jacobian, weighted_jacobian, position_error, orientation_error, delta_q, now
    )
    largest = float(np.max(np.abs(delta_q)))
    if largest > MAX_JOINT_STEP_RAD:
        delta_q *= MAX_JOINT_STEP_RAD / largest

    actual_q = np.asarray(state["robot"].get_joint_positions(state["joint_indices"]), dtype=float)
    safe_dt = max(float(dt), 1.0e-4)
    command_q = state["joint_command_position"]
    tracking_error = actual_q - command_q
    # IK returns an incremental correction from the measured pose. Integrate
    # that correction into the persistent command pose, then gently pull the
    # command toward the measured pose. Re-anchoring at actual_q every frame
    # makes the limiter reverse its target whenever PhysX lags the command.
    desired_q = command_q + delta_q + JOINT_COMMAND_TRACKING_GAIN * tracking_error
    commanded_q = _advance_joint_command(desired_q, safe_dt)
    for index, drive in enumerate(state["drives"]):
        drive.GetTargetPositionAttr().Set(float(np.degrees(commanded_q[index])))

    _v18_log_grasp_joint_diagnostics(now)

    converged = (
        progress >= 1.0
        and
        position_norm <= state["position_tolerance"]
        and orientation_norm <= state["orientation_tolerance"]
    )
    state["stable_frames"] = state["stable_frames"] + 1 if converged else 0
    if now - state["last_report_time"] >= 1.0:
        print("%s feedback: path=%d%% position error=%.4f m (tol %.3f) orientation error=%.4f rad (tol %.3f) stable=%d/%d" % (
            state["phase"], int(progress * 100.0), position_norm, state["position_tolerance"],
            orientation_norm, state["orientation_tolerance"],
            state["stable_frames"], STABLE_FRAMES_REQUIRED))
        state["last_report_time"] = now

    if state["stable_frames"] >= STABLE_FRAMES_REQUIRED:
        print("Cartesian waypoint %s reached and settled." % state["phase"])
        _on_waypoint_reached()
    elif state["phase_time"] > state["waypoint_timeout"]:
        _stop("CARTESIAN WAYPOINT TIMEOUT at %s after %.1f s; aborting sequence before next phase." % (
            state["phase"], state["waypoint_timeout"]))


def _update(_event):
    if state["finished"]:
        return
    if not omni.timeline.get_timeline_interface().is_playing():
        state["last_time"] = time.perf_counter()
        return

    now = time.perf_counter()
    previous = state["last_time"]
    state["last_time"] = now
    dt = min(max(now - previous, 0.0), 0.05) if previous is not None else 0.0
    state["control_dt"] = dt

    try:
        if state["phase"] == "wait_for_play":
            _initialize()
            return

        state["phase_time"] += dt
        phase = state["phase"]
        state["v9_control_tick"] = int(state.get("v9_control_tick", 0)) + 1

        if phase == "vision_wait":
            # _capture_fresh_vision_frames() advances Kit asynchronously and
            # changes the phase once two distinct rendered frames are received.
            return

        if phase == "target_wait_stable":
            return

        if phase == "target_motion":
            return

        if phase == "target_stop_settle":
            return

        if phase == "target_motion_error":
            _stop("DYNAMIC TARGET STAGE FAILED: " + str(state["dynamic_error"]))
            return

        if phase == "target_stable":
            # Target motion and the post-motion stability check are complete.
            # Raise friction on GraspCube only; Table remains at 0.001.
            _switch_cube_to_grasp_material()

            state["phase"] = "vision_wait"
            state["phase_time"] = 0.0
            state["vision_last_frame_id"] = None
            state["vision_fresh_frame_count"] = 0
            print("Capturing fresh RGB-D and instance segmentation after target motion and settle.")
            state["vision_task"] = asyncio.ensure_future(_capture_fresh_vision_frames())
            return

        if phase == "startup_settle":
            for value, drive in zip(state["align_start_deg"], state["drives"]):
                drive.GetTargetPositionAttr().Set(float(value))
            actual = np.asarray(
                state["robot"].get_joint_positions(state["joint_indices"]), dtype=float
            )
            velocity = np.asarray(
                state["robot"].get_joint_velocities(), dtype=float
            )[state["joint_indices"]]
            position_error_deg = np.max(np.abs(np.degrees(actual) - state["align_start_deg"]))
            speed_deg_s = np.max(np.abs(np.degrees(velocity)))
            settled = (
                state["phase_time"] >= STARTUP_HOLD_SECONDS
                and position_error_deg <= STARTUP_POSITION_TOLERANCE_DEG
                and speed_deg_s <= STARTUP_VELOCITY_TOLERANCE_DEG_S
            )
            state["startup_stable_frames"] = state["startup_stable_frames"] + 1 if settled else 0
            if state["phase_time"] - state["startup_last_report_time"] >= 0.5:
                print("Startup settle feedback: max error=%.3f deg speed=%.3f deg/s stable=%d/%d" % (
                    position_error_deg, speed_deg_s, state["startup_stable_frames"],
                    STARTUP_STABLE_FRAMES_REQUIRED))
                state["startup_last_report_time"] = state["phase_time"]
            if (
                state["startup_stable_frames"] >= STARTUP_STABLE_FRAMES_REQUIRED
                or state["phase_time"] >= STARTUP_SETTLE_TIMEOUT_SECONDS
            ):
                state["align_start_deg"] = np.degrees(actual)
                _sync_joint_trajectory_to_measurement()
                state["phase"] = "align_pregrasp"
                state["phase_time"] = 0.0
                state["stable_frames"] = 0
                state["last_joint_report_time"] = 0.0
                if state["startup_stable_frames"] >= STARTUP_STABLE_FRAMES_REQUIRED:
                    print("Startup joints settled; beginning smooth PREGRASP alignment.")
                else:
                    print("Startup settle timed out; beginning alignment from latest measured joint pose.")
            return

        if phase in {"align_pregrasp", "return_home"}:
            _set_gripper_target(OPEN_POSITION_M)
            _update_joint_transition()
            return

        if phase in {"pregrasp", "grasp", "lift", "place_approach", "place", "retreat", "return_pregrasp", "release_clearance"}:
            _set_gripper_target(CLOSE_POSITION_M if phase in {"lift", "place_approach", "place"} else OPEN_POSITION_M)
            _control_cartesian_waypoint(dt, now)

        elif phase == "close_gripper":
            _set_gripper_target(CLOSE_POSITION_M)
            snap = _v9_gripper_snapshot()
            f1, f2 = snap["finger1"], snap["finger2"]
            gate = state.get("v13_close_gate_state", {})
            stable = int(state.get("v13_close_contact_stable_frames", 0))

            if state["phase_time"] - state.get("v13_close_gate_last_report_time", 0.0) >= 0.25:
                print("[V13 CLOSE GATE] elapsed=%.3fs | F1 pos=%.6f vel=%.6f cube_contact=%s contacts=%d slow=%s | F2 pos=%.6f vel=%.6f cube_contact=%s contacts=%d slow=%s | bilateral_stable=%d/%d | sensor_error=%s" % (
                    state["phase_time"],
                    f1["position"], f1["velocity"], gate.get("finger1_cube_contact", False),
                    gate.get("finger1_contact_count", 0), gate.get("finger1_slow", False),
                    f2["position"], f2["velocity"], gate.get("finger2_cube_contact", False),
                    gate.get("finger2_contact_count", 0), gate.get("finger2_slow", False),
                    stable, CLOSE_CONTACT_STABLE_FRAMES_REQUIRED, gate.get("error")))
                state["v13_close_gate_last_report_time"] = state["phase_time"]

            if (state["phase_time"] >= 1.2
                    and stable >= CLOSE_CONTACT_STABLE_FRAMES_REQUIRED):
                print("[V13 CLOSE TRANSITION] PASS: elapsed=%.3fs | F1 pos=%.6f vel=%.6f | F2 pos=%.6f vel=%.6f | bilateral GraspCube contact and both finger speeds <=%.4f m/s for %d consecutive PhysX frames; close-position target tolerance is not required." % (
                    state["phase_time"], f1["position"], f1["velocity"],
                    f2["position"], f2["velocity"], GRIPPER_VELOCITY_TOL_M_S,
                    CLOSE_CONTACT_STABLE_FRAMES_REQUIRED))
                _begin_grasp_contact_check()
            elif state["phase_time"] > CLOSE_TIMEOUT_SECONDS:
                _v9_audit_exit(
                    "close_gripper",
                    "timeout: bilateral GraspCube contact and low finger velocities were not stable for the required PhysX frames")
                print("[V13 CLOSE TRANSITION] BLOCKED: timeout=%.3fs | F1 pos=%.6f vel=%.6f cube_contact=%s slow=%s | F2 pos=%.6f vel=%.6f cube_contact=%s slow=%s | bilateral_stable=%d/%d | sensor_error=%s" % (
                    state["phase_time"], f1["position"], f1["velocity"],
                    gate.get("finger1_cube_contact", False), gate.get("finger1_slow", False),
                    f2["position"], f2["velocity"],
                    gate.get("finger2_cube_contact", False), gate.get("finger2_slow", False),
                    stable, CLOSE_CONTACT_STABLE_FRAMES_REQUIRED, gate.get("error")))
                _stop("GRIPPER CLOSE TIMEOUT: bilateral GraspCube contact and low finger velocities did not remain stable for the required consecutive PhysX frames; stopping before contact verification and lift.")

        elif phase == "verify_grasp_contact":
            _set_gripper_target(CLOSE_POSITION_M)
            left_contact, left_paths = _finger_contacts_cube("openarm_finger_joint1")
            right_contact, right_paths = _finger_contacts_cube("openarm_finger_joint2")
            snap = _v9_gripper_snapshot()
            f1, f2 = snap["finger1"], snap["finger2"]
            both_contact = left_contact and right_contact
            state["contact_stable_frames"] = state["contact_stable_frames"] + 1 if both_contact else 0

            if now - state["last_contact_report_time"] >= 0.25:
                print("Grasp contact: finger1=%s finger2=%s stable=%d/%d" % (
                    left_contact, right_contact, state["contact_stable_frames"],
                    CONTACT_STABLE_FRAMES_REQUIRED))
                if left_paths or right_paths:
                    print("Cube contact bodies:", left_paths + right_paths)
                state["last_contact_report_time"] = now

            if state["contact_stable_frames"] >= CONTACT_STABLE_FRAMES_REQUIRED:
                # V16 Stage C: capture the verified bilateral contact geometry immediately before LIFT.
                _v16_capture_grasp_contacts()
                # Record both USD and PhysX positions as the true lift baseline.
                usd_start = _world_position(CUBE_PATH)
                physx_start, velocity_start = _physx_cube_state()
                tcp_start, _ = _tool_pose()
                state["cube_start_z"] = float(physx_start[2])
                state["cube_max_lift_z"] = float(physx_start[2])
                state["lift_start_usd_xyz"] = usd_start.copy()
                state["lift_start_physx_xyz"] = physx_start.copy()
                state["lift_start_tcp_xyz"] = tcp_start.copy()
                state["lift_physics_frame"] = 0
                state["lift_sample_count"] = 0
                state["lift_samples"] = []
                state["lift_last_report"] = None
                state["v8_previous_cube_velocity"] = None
                state["v8_previous_cube_angular_velocity"] = None
                state["v8_previous_tcp_xyz"] = None
                state["v8_previous_lateral_velocity"] = None
                state["v8_max_lift_frame"] = 0
                state["lift_contact_loss_first_frame"] = None
                state["lift_lateral_motion_first_frame"] = None
                state["v14_previous_contact_impulses"] = {}
                state["v15_initial_contact_centroids"] = {}
                state["v15_last_contact_centroids"] = {}
                state["v15_contact_geometry_frame_count"] = 0
                state["v14_lift_start_cube_tcp_offset"] = (physx_start - tcp_start).copy()
                state["v14_previous_cube_tcp_offset"] = None
                state["v14_first_contact_loss_frame"] = None
                state["v14_first_contact_loss_fingers"] = None
                state["v14_first_relative_motion_frame"] = None
                state["v15_log_initialized"] = False
                state["v15_log_error"] = None
                _v15_reset_lift_log(usd_start, physx_start, tcp_start, velocity_start)
                print("LIFT V3 CONTACT DIAGNOSTIC BASELINE (bilateral contact confirmed)")
                print("  Cube USD Transform XYZ (m):", tuple(np.round(usd_start, 6)))
                print("  Cube PhysX rigid-body XYZ (m):", tuple(np.round(physx_start, 6)))
                print("  Cube PhysX linear velocity (m/s):", tuple(np.round(velocity_start, 6)))
                print("  TCP XYZ (m):", tuple(np.round(tcp_start, 6)))
                print("  USD-PhysX position difference (m): %.6f" % float(np.linalg.norm(usd_start - physx_start)))
                print("Bilateral finger-to-cube contact confirmed; lifting for secondary grasp check.")
                _v9_audit_exit("verify_grasp_contact", "bilateral contact stable for %d frames" % CONTACT_STABLE_FRAMES_REQUIRED)
                lift_snapshot = _v9_gripper_snapshot()
                print("[V9 LIFT START SNAPSHOT] F1 pos=%.6f vel=%.6f | F2 pos=%.6f vel=%.6f | contact=(%s,%s) | stable_contact=%d/%d" % (
                    lift_snapshot["finger1"]["position"], lift_snapshot["finger1"]["velocity"],
                    lift_snapshot["finger2"]["position"], lift_snapshot["finger2"]["velocity"],
                    left_contact, right_contact, state["contact_stable_frames"], CONTACT_STABLE_FRAMES_REQUIRED))
                _set_cartesian_phase("lift", state["waypoints"]["lift"], state["start_rotation"])
            elif state["phase_time"] > CONTACT_VERIFY_TIMEOUT_SECONDS:
                _v9_audit_exit("verify_grasp_contact", "existing bilateral contact timeout")
                _set_gripper_target(OPEN_POSITION_M)
                _stop("GRASP CONTACT CHECK FAILED: both fingers did not contact the cube; lift aborted.")

        elif phase == "verify_lift":
            _set_gripper_target(CLOSE_POSITION_M)
            usd_xyz = _world_position(CUBE_PATH)
            physx_xyz, physx_velocity = _physx_cube_state()
            tcp_xyz, _ = _tool_pose()
            left_contact, _ = _finger_contacts_cube("openarm_finger_joint1")
            right_contact, _ = _finger_contacts_cube("openarm_finger_joint2")
            self_consistency = float(np.linalg.norm(usd_xyz - physx_xyz))
            if state["phase_time"] >= GRASP_VERIFY_SECONDS:
                start_usd = state["lift_start_usd_xyz"]
                start_physx = state["lift_start_physx_xyz"]
                start_tcp = state["lift_start_tcp_xyz"]
                sampled_z = [float(start_physx[2])] + [float(item["cube_xyz"][2]) for item in state.get("lift_samples", [])]
                max_sample_z = max(sampled_z) if sampled_z else float(start_physx[2])
                max_sample_index = next((i for i, item in enumerate(state.get("lift_samples", []))
                                         if float(item["cube_xyz"][2]) >= max_sample_z - 1.0e-12), None)
                max_sample_frame = (state["lift_samples"][max_sample_index]["frame"]
                                    if max_sample_index is not None else 0)
                lift = float(max_sample_z - start_physx[2])
                held = float(physx_xyz[2] - start_physx[2])
                print("LIFT DIAGNOSTIC SUMMARY")
                print("  Samples captured (every PhysX step): %d" % state["lift_sample_count"])
                print("  Start Cube USD XYZ (m):", tuple(np.round(start_usd, 6)))
                print("  Start Cube PhysX XYZ (m):", tuple(np.round(start_physx, 6)))
                print("  Final Cube USD XYZ (m):", tuple(np.round(usd_xyz, 6)))
                print("  Final Cube PhysX XYZ (m):", tuple(np.round(physx_xyz, 6)))
                print("  Cube PhysX delta XYZ (m):", tuple(np.round(physx_xyz - start_physx, 6)))
                print("  TCP start XYZ (m):", tuple(np.round(start_tcp, 6)))
                print("  TCP final XYZ (m):", tuple(np.round(tcp_xyz, 6)))
                print("  TCP delta XYZ (m):", tuple(np.round(tcp_xyz - start_tcp, 6)))
                print("  Cube maximum PhysX Z (m): %.6f at lift frame %s" % (max_sample_z, max_sample_frame))
                print("  Cube maximum PhysX lift from baseline (m): %.6f" % lift)
                print("  Cube held PhysX lift at verification end (m): %.6f" % held)
                print("  Final Cube linear velocity (m/s):", tuple(np.round(physx_velocity, 6)))
                print("  Final Cube speed (m/s): %.5f" % float(np.linalg.norm(physx_velocity)))
                print("  Final finger contacts: left=%s right=%s" % (left_contact, right_contact))
                nonzero_impulse_frames = sum(1 for item in state.get("lift_samples", [])
                                             if item.get("contact_impulse_nonzero_count", 0) > 0)
                print("  V8 frames with nonzero decoded contact impulses: %d/%d" % (
                    nonzero_impulse_frames, len(state.get("lift_samples", []))))
                print("  Final USD-PhysX position difference (m): %.6f" % self_consistency)
                _v15_finalize_lift_log()
                if lift < MIN_CUBE_LIFT_M or held < MIN_CUBE_LIFT_M * 0.5:
                    _set_gripper_target(OPEN_POSITION_M)
                    _stop("GRASP VERIFICATION FAILED; transfer aborted. See LIFT DIAGNOSTIC SUMMARY and samples.")
                    return
                print("Grasp verified by bilateral contact and cube lift; moving to place approach.")
                _set_cartesian_phase("place_approach", state["waypoints"]["place_approach"], state["start_rotation"])

        elif phase == "place_settle":
            _set_gripper_target(CLOSE_POSITION_M)
            if state["phase_time"] >= PLACE_SETTLE_SECONDS:
                _begin_open()

        elif phase == "open_gripper":
            _set_gripper_target(OPEN_POSITION_M)
            positions = np.asarray(state["robot"].get_joint_positions(), dtype=float)
            velocities = np.asarray(state["robot"].get_joint_velocities(), dtype=float)
            finger_position = float(positions[state["gripper_index"]])
            finger_speed = abs(float(velocities[state["gripper_index"]]))
            opened = abs(finger_position - OPEN_POSITION_M) <= 0.003 and finger_speed <= GRIPPER_VELOCITY_TOL_M_S
            state["gripper_stable_frames"] = state["gripper_stable_frames"] + 1 if opened else 0
            if state["gripper_stable_frames"] >= GRIPPER_STABLE_FRAMES:
                state["phase"] = "verify_release"
                state["phase_time"] = 0.0
                state["release_sample"] = None
                print("Gripper open confirmed; checking cube placement stability.")
            elif state["phase_time"] > OPEN_TIMEOUT_SECONDS:
                print("Gripper open timeout diagnostics: target=%.4f m actual=%.4f m error=%.4f m speed=%.4f m/s stable=%d/%d" % (
                    OPEN_POSITION_M, finger_position, abs(finger_position - OPEN_POSITION_M),
                    finger_speed, state["gripper_stable_frames"], GRIPPER_STABLE_FRAMES))
                print("Cube position at open timeout (m):", tuple(np.round(_world_position(CUBE_PATH), 4)))
                if not state["release_clearance_attempted"]:
                    state["release_clearance_attempted"] = True
                    tcp_position, tcp_rotation = _tool_pose()
                    clearance_target = tcp_position + np.array([0.0, 0.0, RELEASE_CLEARANCE_M])
                    print("Opening appears obstructed; maintaining OPEN command while raising TCP %.3f m." % RELEASE_CLEARANCE_M)
                    _set_cartesian_phase("release_clearance", clearance_target, tcp_rotation)
                else:
                    _stop("GRIPPER OPEN TIMEOUT after release clearance; arm held safely and retreat prevented.")

        elif phase == "verify_release":
            _set_gripper_target(OPEN_POSITION_M)
            cube_position = _world_position(CUBE_PATH)
            if state["phase_time"] >= RELEASE_SETTLE_SECONDS * 0.5 and state["release_sample"] is None:
                state["release_sample"] = cube_position.copy()
            if state["phase_time"] >= RELEASE_SETTLE_SECONDS:
                drift = float(np.linalg.norm(cube_position - state["release_sample"]))
                on_table = _table_contains_cube(cube_position)
                print("Cube after release (m):", tuple(np.round(cube_position, 4)))
                print("Place verification: on_table=%s drift=%.4f m" % (on_table, drift))
                if not on_table or drift > MAX_PLACE_DRIFT_M:
                    _stop("PLACE VERIFICATION FAILED; retreat stopped for inspection.")
                    return
                _set_cartesian_phase("retreat", state["waypoints"]["retreat"], state["start_rotation"])

    except Exception as exc:
        import traceback

        print("\n" + "=" * 70)
        print("CARTESIAN PICK/PLACE FULL TRACEBACK")
        print("=" * 70)
        traceback.print_exc()
        print("Current phase:", state.get("phase"))
        print("Robot object:", repr(state.get("robot")))
        print("Joint indices:", repr(state.get("joint_indices")))
        print("Drives available:", state.get("drives") is not None)
        print("Articulation initialized:", getattr(state.get("robot"), "handles_initialized", None))
        print("=" * 70)

        _stop(
            "CARTESIAN PICK/PLACE ERROR: %s: %s"
            % (type(exc).__name__, exc)
        )


app = omni.kit.app.get_app()
try:
    # Before Play, make drive targets agree with the pose already authored in
    # the USD joint-state attributes. Do not impose HOME: preserve this scene's
    # saved initial pose. If no joint-state position exists, keep the authored
    # drive target as the best available start target and report that fallback.
    _timeline = omni.timeline.get_timeline_interface()
    _stage = omni.usd.get_context().get_stage()
    if _timeline.is_stopped() and _stage is not None:
        _startup_values = []
        _startup_sources = []
        for _path in JOINT_PATHS:
            _joint_prim = _stage.GetPrimAtPath(_path)
            if not _joint_prim.IsValid():
                raise RuntimeError("Missing arm joint during startup preload: " + _path)
            _state_attr = _joint_prim.GetAttribute("state:angular:physics:position")
            _value = _state_attr.Get() if _state_attr and _state_attr.HasAuthoredValueOpinion() else None
            _arm_drive = UsdPhysics.DriveAPI.Get(_joint_prim, "angular")
            if _value is not None:
                _startup_sources.append("saved joint state")
            else:
                # With no authored PhysX joint state, PhysX starts this DOF at
                # zero. Do not copy the drive target here: a stale 90-degree
                # target is exactly what caused joint 4 to swing on Play.
                _value = 0.0
                _startup_sources.append("zero initial joint state")
            _value = float(_value)
            _startup_values.append(_value)

        # Previous revisions accidentally authored HOME_DEG as the PhysX
        # initial state. Recognize that exact stale pose and restore the USD
        # default zero pose so joint 4 does not snap by 90 degrees.
        if np.allclose(np.asarray(_startup_values), HOME_DEG, atol=1.0e-3):
            _startup_values = [0.0] * len(JOINT_PATHS)
            _startup_sources = ["restored zero initial joint state"]
            print("Detected stale HOME startup override from previous script; restoring zero initial joint pose.")

        for _path, _value in zip(JOINT_PATHS, _startup_values):
            _joint_prim = _stage.GetPrimAtPath(_path)
            _joint_state = PhysxSchema.JointStateAPI.Apply(_joint_prim, UsdPhysics.Tokens.angular)
            _joint_state.CreatePositionAttr(float(_value))
            _joint_state.CreateVelocityAttr(0.0)
            _arm_drive = UsdPhysics.DriveAPI.Get(_joint_prim, "angular")
            if _arm_drive and _arm_drive.GetTargetPositionAttr().IsValid():
                _arm_drive.GetTargetPositionAttr().Set(float(_value))

        _gripper_prim = _stage.GetPrimAtPath(GRIPPER_PATH)
        if _gripper_prim.IsValid():
            _gripper_state_attr = _gripper_prim.GetAttribute("state:linear:physics:position")
            _gripper_initial = (
                _gripper_state_attr.Get()
                if _gripper_state_attr and _gripper_state_attr.HasAuthoredValueOpinion()
                else None
            )
            _gripper_drive = UsdPhysics.DriveAPI.Get(_gripper_prim, "linear")
            if _gripper_drive and _gripper_drive.GetTargetPositionAttr().IsValid():
                if _gripper_initial is None:
                    _gripper_initial = _gripper_drive.GetTargetPositionAttr().Get()
                if _gripper_initial is not None:
                    _gripper_drive.GetTargetPositionAttr().Set(float(_gripper_initial))
                    state["gripper_target_position"] = float(_gripper_initial)
        print("Startup arm drive targets synchronized to scene initial pose (deg):", tuple(np.round(_startup_values, 3)))
        print("Startup arm pose source:", ", ".join(sorted(set(_startup_sources))))
        if _gripper_initial is not None:
            print("Startup gripper target synchronized to scene initial state (m): %.4f" % float(_gripper_initial))
except Exception as _gripper_prime_exc:
    print("Startup arm/gripper preload failed:", _gripper_prime_exc)

try:
    # Bind the dynamic-target material while the timeline is stopped.
    if omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("Press Stop before loading Dynamic Target V1.")
    _dynamic_stage = omni.usd.get_context().get_stage()
    if _dynamic_stage is None:
        raise RuntimeError("No USD stage is currently loaded.")
    _bind_dynamic_target_material(_dynamic_stage)
except Exception as _dynamic_material_exc:
    print("Dynamic-target material setup failed:", _dynamic_material_exc)
    raise

try:
    # Apply contact-report APIs before Play so PhysX sees them when simulation starts.
    _sensor_stage = omni.usd.get_context().get_stage()
    if _sensor_stage is not None and _sensor_stage.GetPrimAtPath(ARM_ROOT).IsValid():
        _configure_gripper_contact_sensors(_sensor_stage)
except Exception as _sensor_exc:
    state["contact_sensor_prepare_error"] = str(_sensor_exc)
    print("Contact report setup deferred until Play:", _sensor_exc)

state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Cartesian_Pick_Place"
)
builtins._openarm_cartesian_pick_place_subscription = state["subscription"]
print("Script loaded. GraspCube static/dynamic friction is configured to 100.0 after target motion stops.")
print("Press Play to run Dynamic Target V1 (Move-Then-Stop) with fresh vision and the existing feedback IK grasp/place sequence.")
