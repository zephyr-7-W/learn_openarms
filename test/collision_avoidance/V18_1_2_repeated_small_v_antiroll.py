"""Dynamic Target V1 Move-Then-Stop OpenArm sphere pick/place demo with V13 bilateral-contact close gating.

Run test/10_GRASP_DEMO_SCENE_CREATED.py first, then execute this file in the
Isaac Sim Script Editor with the timeline stopped, then press Play. The target
is settled, moved along +X, stopped and settled again before fresh RGB-D
localization. The arm motion is computed online with
a damped-least-squares Jacobian from the USD revolute-joint frames. The sphere target
is localized from wrist-camera instance-ID segmentation and depth. The tool
orientation is captured at startup and held through the waypoints.

Arm drive targets pass through velocity and acceleration limits before being
sent to PhysX, including Cartesian IK moves and the PREGRASP/HOME joint moves.
V11 audits Drive Targets. V12 adds read-only contact records during close,
cube-between-fingers geometry diagnostics, corrected USD property-stack reads,
and generic F2 mimic metadata inspection. V13 changes only the close-completion criterion: both fingers must report
GraspSphere contact and both finger velocities must remain below the existing
tolerance for a consecutive PhysX-frame window. V14 adds read-only LIFT tracing.
V15 adds read-only contact-normal, local contact-position, normal/tangent impulse,
contact migration, and bilateral symmetry diagnostics. V16.3 uses
/openarm/openarm_ee_tcp as the sole Cartesian TCP reference and removes the
extra V16.2 calibration gate from the active grasp path. V17 makes the 40 mm diameter sphere beside the cube the dynamic grasp target.
The cube remains in the scene as a separate object. The sphere is moved, localized
from wrist-camera segmentation and depth, grasped, lifted, transferred and placed.
The existing robot drive settings and Cartesian pick/place sequence are retained.
V18.0 STEP 1 adds persistent sphere/contact diagnostics. V18.1.1 adds read-only
camera-frustum diagnostics for invalid RGB-D frames. V18.1.2 replaces the original
oversized V rails with five repeated small-V patterns on each inner fingertip face.
The pads are authored before Play with collision disabled, then enabled only
when the gripper reaches the sphere and is about to close. Existing robot drives,
waypoints, speed limits, materials, rigid-body settings, and original colliders
are retained. This script is an educational demo, not a collision-aware planner.
"""

import asyncio
import builtins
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
SPHERE_PATH = "/World/GraspDemo/GraspSphere"
TARGET_PATH = SPHERE_PATH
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

# Grasp friction is applied to GraspSphere only after target motion has stopped.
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
TOOL_OFFSET_IN_LINK7_M = np.array([0.0, 0.0, 0.0], dtype=float)
AUTO_ESTIMATE_TOOL_OFFSET = True

# Cartesian targets in world coordinates. Grasp is aligned to the sphere center;
# place XY follows the already validated destination from the prior demo.
PREGRASP_HEIGHT_M = 0.12
PLACE_XY_M = (0.477, 0.121)
PLACE_APPROACH_HEIGHT_M = 0.12
CUBE_SIZE_M = 0.04
SPHERE_DIAMETER_M = CUBE_SIZE_M
SPHERE_RADIUS_M = SPHERE_DIAMETER_M * 0.5
SPHERE_GAP_M = 0.005
# Existing TCP height is retained for placement. For sphere grasp only, shift
# the TCP target +5 mm along world X and 5 mm downward along world Z.
GRASP_TCP_ABOVE_CUBE_CENTER_M = 0.01
GRASP_TCP_X_OFFSET_M = 0.005
GRASP_TCP_Z_DOWN_OFFSET_M = 0.008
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
CLOSE_TIMEOUT_SECONDS = 4.0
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

# V18.0.3 STEP 1: persistent, read-only sphere/fingertip geometry diagnostics.
V18_DIAGNOSTIC_LOG_PATH = os.path.abspath(os.path.expanduser(
    "~/openarm_v18_sphere_diagnostics.jsonl"
))
V18_GEOMETRY_REPORT_PATH = os.path.abspath(os.path.expanduser(
    "~/openarm_v18_finger_geometry.json"
))

# V18.1.2 anti-roll geometry derived from the measured 61.0 mm fingertip width
# and 40.0 mm sphere diameter. These are added pad dimensions only; existing
# joint drives, motion waypoints, materials, and original colliders are unchanged.
# Five small chevron-shaped V patterns are repeated along the finger height.
# Each V is 21 mm wide and 3.5 mm high; the raised rails are narrow and low-profile.
V18_V_RAIL_HALF_SPAN_M = 0.0105
V18_V_RAIL_RISE_M = 0.0035
V18_V_RAIL_WIDTH_M = 0.0012
V18_V_RAIL_DEPTH_M = 0.0015
V18_V_RAIL_FACE_OVERLAP_M = 0.0001
V18_V_PATTERN_COUNT = 5
V18_V_PATTERN_PITCH_M = 0.010
V18_ANTIROLL_PAD_COLOR = Gf.Vec3f(0.16, 0.17, 0.19)

# V16 read-only calibration. Set CAPTURE_ONLY=True to snapshot the current
# successful legacy LOWER/closed-gripper pose without starting the V15 motion.
# Set it back to False for the normal visual-guided V16 run.
V16_CAPTURE_ONLY = False
V16_CAPTURE_LABEL = "legacy_success"
V16_CAPTURE_WAIT_FOR_LEGACY = True
V16_CALIBRATION_FILE = "/tmp/openarm_v16_tcp_fingertip_calibration.json"
V162_STABLE_FRAMES_REQUIRED = 30
# A sample is accepted only when every arm and gripper DOF is effectively at rest.
# Limits are intentionally tighter than the previous V16.2 draft; no dt-based
# relaxation is applied to the per-frame displacement checks.
V162_ARM_SPEED_LIMIT_DEG_S = 0.10
V162_FINGER_SPEED_LIMIT_M_S = 0.00020
V162_ARM_STEP_LIMIT_DEG = 0.0015
V162_FINGER_STEP_LIMIT_M = 0.000002
V162_INNER_FACE_BAND_M = 0.002
V162_PATCH_MARGIN_M = 0.006
V162_NORMAL_ALIGNMENT_MIN = float(np.cos(np.deg2rad(25.0)))
V16_TIP_EXTREME_FRACTION = 0.05
V16_LEGACY_LOWER_DEG = np.array([-7.477, -9.401, 15.155, 104.664, -6.821, 9.952, -27.933], dtype=float)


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
    "v18_antiroll_pad_paths": [],
    "v18_antiroll_pads_enabled": False,
    "v16_visual_snapshot_done": False,
    "last_contact_report_time": 0.0,
    "joint_prims": None,
    "tool_body_path": None,
    "tcp_prim_path": ARM_ROOT + "/openarm_ee_tcp",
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



def _v18_camera_target_projection_diagnostic():
    """Report whether the sphere is actually inside the wrist-camera frustum."""
    stage = omni.usd.get_context().get_stage()
    camera_prim = stage.GetPrimAtPath(CAMERA_PATH)
    target_prim = stage.GetPrimAtPath(TARGET_PATH)
    if not camera_prim.IsValid() or not target_prim.IsValid():
        print("[V18.1.2.1 CAMERA] Camera or target prim is invalid.")
        return
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    camera_world = cache.GetLocalToWorldTransform(camera_prim)
    target_world = cache.GetLocalToWorldTransform(target_prim)
    target_position = _vec3(target_world.ExtractTranslation())
    camera_position = _vec3(camera_world.ExtractTranslation())
    camera_local = camera_world.GetInverse().Transform(
        Gf.Vec3d(*target_position.tolist())
    )
    cx, cy, cz = float(camera_local[0]), float(camera_local[1]), float(camera_local[2])
    if cz < -1.0e-6:
        forward_depth = -cz
        pixel_u = CAMERA_FX * cx / forward_depth + CAMERA_CX
        pixel_v = CAMERA_CY - CAMERA_FY * cy / forward_depth
        in_image = (0.0 <= pixel_u < CAMERA_WIDTH and 0.0 <= pixel_v < CAMERA_HEIGHT)
    else:
        forward_depth = None
        pixel_u = pixel_v = None
        in_image = False
    clipping = None
    camera_schema = UsdGeom.Camera(camera_prim)
    if camera_schema and camera_schema.GetClippingRangeAttr().IsValid():
        clipping = tuple(float(v) for v in camera_schema.GetClippingRangeAttr().Get())
    print("[V18.1.2.1 CAMERA] Camera world position:", tuple(np.round(camera_position, 6)))
    print("[V18.1.2.1 CAMERA] Sphere world position:", tuple(np.round(target_position, 6)))
    print("[V18.1.2.1 CAMERA] Sphere in camera-local XYZ:", tuple(np.round([cx, cy, cz], 6)))
    print("[V18.1.2.1 CAMERA] Projected pixel (u,v):",
          None if pixel_u is None else tuple(np.round([pixel_u, pixel_v], 2)))
    print("[V18.1.2.1 CAMERA] Sphere in front / inside image:", cz < 0.0, in_image)
    print("[V18.1.2.1 CAMERA] USD camera clipping range:", clipping)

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


def _estimate_sphere_center_from_frame(frame):
    """Estimate the world-space center of the sphere from RGB-D sphere fitting."""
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
        if label == TARGET_PATH
    ]
    if not target_ids:
        raise RuntimeError(
            "Target sphere is absent from instance_id_segmentation idToLabels: "
            + TARGET_PATH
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
            "Too few valid sphere pixels: %d (minimum %d). "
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

    # Algebraically fit a sphere to the segmented 3D surface points.
    # This estimates the sphere center from the visible surface hemisphere.
    design = np.column_stack((2.0 * world_points, np.ones(len(world_points))))
    rhs = np.sum(world_points * world_points, axis=1)
    solution, _, _, _ = np.linalg.lstsq(design, rhs, rcond=None)
    estimated_center = solution[:3]
    fitted_radius_sq = float(np.dot(estimated_center, estimated_center) + solution[3])
    fitted_radius = float(np.sqrt(max(0.0, fitted_radius_sq)))
    if not np.all(np.isfinite(estimated_center)) or abs(fitted_radius - SPHERE_RADIUS_M) > 0.012:
        # Fallback: shift the visible-hemisphere point-cloud center back by one radius.
        cloud_center = np.median(world_points, axis=0)
        view_direction = camera_position - cloud_center
        view_norm = float(np.linalg.norm(view_direction))
        if view_norm < 1.0e-8:
            raise RuntimeError("Camera is coincident with the estimated sphere point cloud.")
        estimated_center = cloud_center - (view_direction / view_norm) * (0.50 * SPHERE_RADIUS_M)

    print("Vision target instance IDs:", target_ids)
    print("Vision valid target pixels:", pixel_count)
    print("Vision sampled 3D points:", len(world_points))
    print("Vision camera world position (m):", tuple(np.round(camera_position, 5)))
    print("Vision sphere-fit radius (m):", round(fitted_radius, 5))
    print("Vision estimated sphere center (m):", tuple(np.round(estimated_center, 5)))
    return estimated_center


def _lock_visual_target_from_frame(frame):
    """Lock the target and transition to startup settling after fresh frames."""
    center = _estimate_sphere_center_from_frame(frame)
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
    print("Visual sphere target locked; center (m):", tuple(np.round(center, 5)))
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
            target_ids = [int(instance_id) for instance_id, label in labels.items() if label == TARGET_PATH]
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
                print("Sphere target IDs:", target_ids)
                _v18_camera_target_projection_diagnostic()
                print("Segmentation dtype:", segmentation_array.dtype)
                print("Depth dtype:", depth_array.dtype)
                print("Depth finite pixels:", int(finite_depth.size))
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
    """Apply per-joint velocity and acceleration limits to a desired velocity."""
    dt = min(max(float(dt), 1.0e-4), 0.05)
    desired_velocity = np.clip(
        np.asarray(desired_velocity, dtype=float),
        -MAX_JOINT_VELOCITY_RAD_S,
        MAX_JOINT_VELOCITY_RAD_S,
    )
    previous = state["joint_command_velocity"]
    max_delta_v = MAX_JOINT_ACCELERATION_RAD_S2 * dt
    limited = previous + np.clip(desired_velocity - previous, -max_delta_v, max_delta_v)
    limited = np.clip(limited, -MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_VELOCITY_RAD_S)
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
    """Return the authoritative OpenArm TCP prim pose (not a finger-derived estimate)."""
    tcp_path = state.get("tcp_prim_path", ARM_ROOT + "/openarm_ee_tcp")
    tcp_prim = omni.usd.get_context().get_stage().GetPrimAtPath(tcp_path)
    if not tcp_prim.IsValid():
        raise RuntimeError("Authoritative TCP prim is missing: " + tcp_path)
    matrix = _world_transform(tcp_path)
    return _vec3(matrix.ExtractTranslation()), _rotation_matrix(matrix)


def _estimate_tool_offset_from_fingers(stage):
    """Estimate the gripper center using the two finger-link world bounds."""
    global TOOL_OFFSET_IN_LINK7_M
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
    TOOL_OFFSET_IN_LINK7_M = _vec3(local_center)
    print("Finger-link center estimate (world m):", tuple(np.round(center_world, 4)))
    print("Estimated TCP offset in link7 (m):", tuple(np.round(TOOL_OFFSET_IN_LINK7_M, 4)))


def _build_jacobian(tool_position):
    jacobian = np.zeros((6, 7), dtype=float)
    for index, joint_prim in enumerate(state["joint_prims"]):
        axis, origin = _joint_world_axis_and_origin(joint_prim)
        jacobian[:3, index] = np.cross(axis, tool_position - origin)
        jacobian[3:, index] = axis
    return jacobian


def _table_contains_sphere(position):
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


def _finger_contacts_sphere(joint_name):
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
        if other_body == TARGET_PATH or str(other_body).startswith(TARGET_PATH + "/"):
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
        if other_body == TARGET_PATH or other_body.startswith(TARGET_PATH + "/"):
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
        is_cube = other_body == TARGET_PATH or other_body.startswith(TARGET_PATH + "/")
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
    """Report whether the sphere center projects between the two finger AABB centers."""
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
    cube_position = _world_position(TARGET_PATH)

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
    cube_prim = stage.GetPrimAtPath(TARGET_PATH)
    if not cube_prim.IsValid():
        print("[FACE ALIGNMENT][ERROR] Cube prim missing:", TARGET_PATH)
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


def _v16_json_vector(value):
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    return [float(x) for x in arr]


def _v16_joint_state_snapshot(stage):
    """Read authored PhysX state attributes and drive targets; never write them."""
    result = {}
    for name in JOINT_NAMES + ["openarm_finger_joint1", "openarm_finger_joint2"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/joints/" + name)
        item = {"state_position": None, "state_velocity": None, "drive_target": None}
        if prim.IsValid():
            kind = "linear" if "finger" in name else "angular"
            for key, attr_name in (("state_position", "state:%s:physics:position" % kind),
                                   ("state_velocity", "state:%s:physics:velocity" % kind)):
                attr = prim.GetAttribute(attr_name)
                if attr and attr.IsValid():
                    value = attr.Get()
                    if value is not None:
                        item[key] = float(value)
            drive = UsdPhysics.DriveAPI.Get(prim, kind)
            if drive and drive.GetTargetPositionAttr().IsValid():
                value = drive.GetTargetPositionAttr().Get()
                if value is not None:
                    item["drive_target"] = float(value)
        result[name] = item
    return result


def _v16_body_collision_points(stage, body_path, xform_cache):
    """Collect collider vertices and triangle topology in world coordinates."""
    body = stage.GetPrimAtPath(body_path)
    if not body.IsValid():
        return None, []
    body_world = xform_cache.GetLocalToWorldTransform(body)
    world_to_body = body_world.GetInverse()
    chunks = []
    point_shape_paths = []
    shape_records = []
    triangle_records = []
    try:
        traversal = Usd.PrimRange(body, Usd.TraverseInstanceProxies())
    except Exception:
        traversal = Usd.PrimRange(body)

    for prim in traversal:
        ancestor = prim
        is_collider = False
        while ancestor and ancestor.IsValid():
            schemas = list(ancestor.GetAppliedSchemas())
            if (ancestor.HasAPI(UsdPhysics.CollisionAPI)
                    or any("CollectionAPI:collisionmeshes" in str(x) for x in schemas)
                    or any((ancestor.GetAttribute(a) and ancestor.GetAttribute(a).IsValid()
                            and ancestor.GetAttribute(a).HasAuthoredValueOpinion())
                           for a in ("physics:approximation", "physxCollision:approximation"))):
                is_collider = True
                break
            if ancestor == body:
                break
            ancestor = ancestor.GetParent()
        if not is_collider:
            continue

        points, source = (None, None)
        mesh_world = None
        if str(prim.GetTypeName()) == "Mesh":
            points, source = _mesh_world_points(prim, xform_cache)
            if points is not None:
                mesh_world = points
                counts_attr = prim.GetAttribute("faceVertexCounts")
                indices_attr = prim.GetAttribute("faceVertexIndices")
                counts = counts_attr.Get() if counts_attr and counts_attr.IsValid() else None
                indices = indices_attr.Get() if indices_attr and indices_attr.IsValid() else None
                if counts is not None and indices is not None:
                    cursor = 0
                    face_index = 0
                    for count_value in counts:
                        count = int(count_value)
                        face_indices = [int(x) for x in indices[cursor:cursor + count]]
                        cursor += count
                        if count < 3 or len(face_indices) != count:
                            face_index += 1
                            continue
                        # Fan triangulation is exact for triangles and valid for
                        # the convex planar collider polygons used by this asset.
                        for tri_index in range(1, count - 1):
                            ids = (face_indices[0], face_indices[tri_index], face_indices[tri_index + 1])
                            if min(ids) < 0 or max(ids) >= len(mesh_world):
                                continue
                            tri = np.asarray(mesh_world[list(ids)], dtype=float)
                            cross = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                            twice_area = float(np.linalg.norm(cross))
                            if twice_area <= 1.0e-12:
                                continue
                            triangle_records.append({
                                "mesh_path": str(prim.GetPath()),
                                "face_index": int(face_index),
                                "triangle_index": int(tri_index - 1),
                                "vertices_world": tri,
                                "centroid_world": np.mean(tri, axis=0),
                                "normal_world_raw": cross / twice_area,
                                "area_m2": 0.5 * twice_area,
                            })
                        face_index += 1
        if points is None:
            points, source = _extent_world_points(prim, xform_cache), "extent_corners"
        if points is None or len(points) == 0:
            continue
        chunks.append(points)
        point_shape_paths.extend([str(prim.GetPath())] * int(len(points)))
        shape_records.append({
            "path": str(prim.GetPath()), "type": str(prim.GetTypeName()),
            "source": source, "point_count": int(len(points)),
            "triangle_count": int(sum(1 for t in triangle_records if t["mesh_path"] == str(prim.GetPath()))),
        })

    if not chunks:
        return None, shape_records
    world_points = np.vstack(chunks)
    local_points = np.asarray([
        [float((world_to_body.Transform(Gf.Vec3d(*p.tolist())))[i]) for i in range(3)]
        for p in world_points
    ], dtype=float)
    return {
        "world": world_points,
        "body_local": local_points,
        "shape_paths_per_point": point_shape_paths,
        "triangles": triangle_records,
    }, shape_records

def _v16_finger_record(stage, joint_name, cube_center, table_top, xform_cache, tcp_matrix):
    """Validate candidate inner faces from collision-mesh triangle normals."""
    joint = stage.GetPrimAtPath(ARM_ROOT + "/joints/" + joint_name)
    relation = joint.GetRelationship("physics:body1") if joint.IsValid() else None
    targets = relation.GetTargets() if relation else []
    if not targets:
        return {"body_path": None, "error": "missing physics:body1"}
    body_path = str(targets[0])
    body = stage.GetPrimAtPath(body_path)
    cloud, shapes = _v16_body_collision_points(stage, body_path, xform_cache)
    if cloud is None:
        return {"body_path": body_path, "error": "no collider mesh points", "shapes": shapes}

    pts = np.asarray(cloud["world"], dtype=float)
    shape_paths = list(cloud.get("shape_paths_per_point", []))
    triangles = list(cloud.get("triangles", []))
    body_center = _vec3(xform_cache.GetLocalToWorldTransform(body).ExtractTranslation())
    inward_xy = np.asarray(cube_center[:2], dtype=float) - np.asarray(body_center[:2], dtype=float)
    norm = float(np.linalg.norm(inward_xy))
    if norm < 1.0e-8:
        return {"body_path": body_path, "error": "cannot determine expected inward direction", "shapes": shapes}
    inward_xy /= norm
    toward_cube = np.array([inward_xy[0], inward_xy[1], 0.0], dtype=float)
    lateral = np.array([-inward_xy[1], inward_xy[0], 0.0], dtype=float)
    half = 0.5 * float(CUBE_SIZE_M) + V162_PATCH_MARGIN_M

    # Keep the existing distal-region/table-clearance diagnostic, but do not
    # use point-cloud support directions as a substitute for surface normals.
    delta = pts - np.asarray(cube_center, dtype=float)
    lateral_coord = np.dot(delta, lateral)
    footprint_mask = ((np.abs(delta[:, 2]) <= half) & (np.abs(lateral_coord) <= half))
    distal = pts[footprint_mask]
    distal_source = "cube_height_and_lateral_footprint"
    if len(distal) == 0:
        distal, distal_source = pts, "whole_collider_fallback"

    candidates = []
    if not triangles:
        for candidate_name, direction in (("toward_cube", toward_cube), ("away_from_cube", -toward_cube)):
            candidates.append({
                "candidate": candidate_name, "valid": False,
                "rejection_reason": "collision mesh topology unavailable; normals were not inferred from point-cloud/body-centroid direction",
                "normal_world": None, "normal_source": "unavailable",
                "vertex_count": 0, "triangle_count": 0, "mesh_region": [],
                "center_world": None, "center_cube_relative": None, "center_tcp_relative": None,
            })
    else:
        tri_centers = np.asarray([t["centroid_world"] for t in triangles], dtype=float)
        tri_normals = np.asarray([t["normal_world_raw"] for t in triangles], dtype=float)
        tri_areas = np.asarray([t["area_m2"] for t in triangles], dtype=float)
        tri_delta = tri_centers - np.asarray(cube_center, dtype=float)
        tri_lateral = np.dot(tri_delta, lateral)
        tri_footprint = ((np.abs(tri_delta[:, 2]) <= half) & (np.abs(tri_lateral) <= half))
        raw_alignment = np.dot(tri_normals, toward_cube)
        for candidate_name, sign in (("toward_cube", 1.0), ("away_from_cube", -1.0)):
            candidate_direction = sign * toward_cube
            oriented_alignment = np.dot(tri_normals, candidate_direction)
            eligible = tri_footprint & (oriented_alignment >= V162_NORMAL_ALIGNMENT_MIN)
            ids = np.flatnonzero(eligible)
            if len(ids) == 0:
                candidates.append({
                    "candidate": candidate_name, "valid": False,
                    "rejection_reason": "no mesh triangles with the required winding-normal direction inside the cube footprint",
                    "normal_world": None, "normal_source": "triangle_winding_cross_product",
                    "normal_alignment_to_expected": None, "vertex_count": 0, "triangle_count": 0,
                    "mesh_region": [], "center_world": None,
                    "center_cube_relative": None, "center_tcp_relative": None,
                })
                continue

            projections = np.dot(tri_centers[ids], candidate_direction)
            support_value = float(np.max(projections))
            selected_ids = ids[projections >= support_value - V162_INNER_FACE_BAND_M]
            selected = [triangles[int(i)] for i in selected_ids]
            weights = np.asarray([t["area_m2"] for t in selected], dtype=float)
            total_area = float(np.sum(weights))
            if total_area <= 1.0e-12:
                candidates.append({
                    "candidate": candidate_name, "valid": False,
                    "rejection_reason": "selected triangle patch has zero area",
                    "normal_world": None, "normal_source": "triangle_winding_cross_product",
                    "vertex_count": 0, "triangle_count": int(len(selected)), "mesh_region": [],
                    "center_world": None, "center_cube_relative": None, "center_tcp_relative": None,
                })
                continue

            centers = np.asarray([t["centroid_world"] for t in selected], dtype=float)
            normals = np.asarray([t["normal_world_raw"] for t in selected], dtype=float)
            center = np.average(centers, axis=0, weights=weights)
            normal_mean = np.average(normals, axis=0, weights=weights)
            normal_norm = float(np.linalg.norm(normal_mean))
            normal_mean = normal_mean / normal_norm if normal_norm > 1.0e-10 else np.zeros(3)
            mean_alignment = float(np.dot(normal_mean, candidate_direction))
            all_vertices = np.vstack([t["vertices_world"] for t in selected])
            unique_vertices = np.unique(np.round(all_vertices, decimals=9), axis=0)

            by_mesh = {}
            for tri in selected:
                rec = by_mesh.setdefault(tri["mesh_path"], {
                    "path": tri["mesh_path"], "triangle_count": 0,
                    "area_m2": 0.0, "face_indices": set(),
                    "vertices": [], "normal_sum": np.zeros(3, dtype=float),
                })
                rec["triangle_count"] += 1
                rec["area_m2"] += float(tri["area_m2"])
                rec["face_indices"].add(int(tri["face_index"]))
                rec["vertices"].extend(tri["vertices_world"])
                rec["normal_sum"] += tri["normal_world_raw"] * float(tri["area_m2"])
            mesh_region = []
            for path, rec in sorted(by_mesh.items()):
                region_vertices = np.unique(np.round(np.asarray(rec["vertices"]), decimals=9), axis=0)
                nmean = rec["normal_sum"]
                nn = float(np.linalg.norm(nmean))
                if nn > 1.0e-10:
                    nmean = nmean / nn
                mesh_region.append({
                    "path": path,
                    "triangle_count": int(rec["triangle_count"]),
                    "source_face_indices": sorted(rec["face_indices"]),
                    "vertex_count": int(len(region_vertices)),
                    "area_m2": float(rec["area_m2"]),
                    "normal_world_area_weighted": _v16_json_vector(nmean),
                    "region_min_world": _v16_json_vector(np.min(region_vertices, axis=0)),
                    "region_max_world": _v16_json_vector(np.max(region_vertices, axis=0)),
                })

            tcp_center = tcp_matrix.GetInverse().Transform(Gf.Vec3d(*center.tolist()))
            pmin, pmax = np.min(unique_vertices, axis=0), np.max(unique_vertices, axis=0)
            candidates.append({
                "candidate": candidate_name,
                "valid": bool(candidate_name == "toward_cube" and mean_alignment >= V162_NORMAL_ALIGNMENT_MIN),
                "rejection_reason": None if (candidate_name == "toward_cube" and mean_alignment >= V162_NORMAL_ALIGNMENT_MIN) else "normal is not a validated inward-facing surface",
                "normal_world": _v16_json_vector(normal_mean),
                "normal_source": "area_weighted_collision_mesh_triangle_cross_products",
                "normal_alignment_to_expected": mean_alignment,
                "normal_alignment_raw_per_triangle_min": float(np.min(oriented_alignment[selected_ids])),
                "normal_alignment_raw_per_triangle_max": float(np.max(oriented_alignment[selected_ids])),
                "support_plane_projection_m": support_value,
                "patch_source": "triangle_normals_filtered_by_cube_height_lateral_footprint_and_support_band",
                "triangle_count": int(len(selected)),
                "vertex_count": int(len(unique_vertices)),
                "patch_area_m2": total_area,
                "mesh_region": mesh_region,
                "center_world": _v16_json_vector(center),
                "center_cube_relative": _v16_json_vector(center - cube_center),
                "center_tcp_relative": _v16_json_vector(tcp_center),
                "patch_min_world": _v16_json_vector(pmin),
                "patch_max_world": _v16_json_vector(pmax),
                "patch_extent_world": _v16_json_vector(pmax - pmin),
                "minimum_table_clearance_m": float(np.min(unique_vertices[:, 2]) - table_top),
            })

    selected = next((c for c in candidates if c.get("valid")), None)
    result = {
        "body_path": body_path, "shapes": shapes,
        "collider_vertex_count": int(len(pts)),
        "collider_triangle_count": int(len(triangles)),
        "candidate_inner_faces": candidates,
        "distal_region_source": distal_source,
        "distal_region_vertex_count": int(len(distal)),
        "distal_region_min_world": _v16_json_vector(np.min(distal, axis=0)),
        "distal_region_min_table_clearance_m": float(np.min(distal[:, 2]) - table_top),
        "whole_collider_min_world": _v16_json_vector(np.min(pts, axis=0)),
        "whole_collider_min_table_clearance_m": float(np.min(pts[:, 2]) - table_top),
        "world_aabb_min": _v16_json_vector(np.min(pts, axis=0)),
        "world_aabb_max": _v16_json_vector(np.max(pts, axis=0)),
        "pca_tip_estimation_used": False,
        "normal_source": "actual_collision_mesh_triangle_topology",
    }
    if selected is None:
        result["error"] = "no validated inward-facing collision-mesh surface candidate"
        return result
    result.update({
        "selected_candidate": selected["candidate"],
        "inward_direction_expected_world": _v16_json_vector(toward_cube),
        "inner_face_patch_source": selected["patch_source"],
        "inner_face_triangle_count": selected["triangle_count"],
        "inner_face_vertex_count": selected["vertex_count"],
        "inner_face_mesh_region": selected["mesh_region"],
        "inner_face_normal_world": selected["normal_world"],
        "inner_face_normal_alignment": selected["normal_alignment_to_expected"],
        "inner_face_center_world": selected["center_world"],
        "inner_face_center_cube_relative": selected["center_cube_relative"],
        "inner_face_center_tcp_relative": selected["center_tcp_relative"],
        "inner_face_patch_min_world": selected["patch_min_world"],
        "inner_face_patch_max_world": selected["patch_max_world"],
        "inner_face_patch_extent_world": selected["patch_extent_world"],
        "inner_face_min_table_clearance_m": selected["minimum_table_clearance_m"],
    })
    return result

def _v16_compare_snapshots(snapshots):
    legacy = snapshots.get("legacy_success")
    visual = snapshots.get("visual_grasp")
    if not legacy or not visual:
        print("[V16 COMPARE] Need both labels: legacy_success and visual_grasp.")
        return
    print("\n[V16 SUCCESS-vs-VISUAL GEOMETRY COMPARISON] (all positions relative to each sphere center)")
    for joint_name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        a = legacy.get("fingers", {}).get(joint_name, {})
        b = visual.get("fingers", {}).get(joint_name, {})
        if a.get("error") or b.get("error"):
            print("  %s comparison unavailable: legacy=%s visual=%s" % (
                joint_name, a.get("error"), b.get("error")))
            continue
        delta_tip = np.asarray(b["tip_candidate_cube_relative"]) - np.asarray(a["tip_candidate_cube_relative"])
        delta_center = np.asarray(b["aabb_center_cube_relative"]) - np.asarray(a["aabb_center_cube_relative"])
        print("  %s:" % joint_name)
        print("    legacy cube-relative tip (m):", tuple(np.round(a["tip_candidate_cube_relative"], 6)))
        print("    visual cube-relative tip (m):", tuple(np.round(b["tip_candidate_cube_relative"], 6)))
        print("    visual-minus-legacy tip delta (mm):", tuple(np.round(1000.0 * delta_tip, 3)))
        print("    visual-minus-legacy AABB-center delta (mm):", tuple(np.round(1000.0 * delta_center, 3)))
        print("    selected PCA end: legacy=%s visual=%s" % (a.get("selected_tip_end"), b.get("selected_tip_end")))
    for label, item in (("legacy", legacy), ("visual", visual)):
        pair = item.get("pair", {})
        print("  %s pair: tip spacing=%.3f mm | tip midpoint-cube offset=%.3f mm | table clearance min=%.3f mm" % (
            label, 1000.0 * pair.get("tip_spacing_m", float("nan")),
            1000.0 * pair.get("tip_midpoint_cube_offset_m", float("nan")),
            1000.0 * pair.get("minimum_finger_collider_clearance_m", float("nan"))))
    lp = legacy.get("pair", {}).get("tip_midpoint_cube_relative")
    vp = visual.get("pair", {}).get("tip_midpoint_cube_relative")
    if lp is not None and vp is not None:
        print("  visual-minus-legacy fingertip midpoint delta (mm):",
              tuple(np.round(1000.0 * (np.asarray(vp) - np.asarray(lp)), 3)))


def _v16_capture_snapshot(label):
    """Write a V16.2 snapshot only after the 30-frame stability gate authorizes it."""
    if not state.get("v162_capture_authorized", False):
        raise RuntimeError("V16.2 snapshot blocked: no 30-consecutive-frame stationary authorization.")
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("V16.2 cannot capture: no USD stage is loaded.")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    cube = stage.GetPrimAtPath(TARGET_PATH)
    table = stage.GetPrimAtPath(TABLE_PATH)
    tcp = stage.GetPrimAtPath(ARM_ROOT + "/openarm_ee_tcp")
    if not cube.IsValid() or not table.IsValid() or not tcp.IsValid():
        raise RuntimeError("V16.3 requires GraspSphere, Table, and /openarm/openarm_ee_tcp.")
    cube_center = _vec3(cache.GetLocalToWorldTransform(cube).ExtractTranslation())
    table_range = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(table).ComputeAlignedRange()
    table_top = float(table_range.GetMax()[2])

    tcp_matrix = cache.GetLocalToWorldTransform(tcp)
    tcp_pos = _vec3(tcp_matrix.ExtractTranslation())
    tcp_x = _vec3(tcp_matrix.TransformDir(Gf.Vec3d(1, 0, 0)))
    tcp_y = _vec3(tcp_matrix.TransformDir(Gf.Vec3d(0, 1, 0)))
    tcp_z = _vec3(tcp_matrix.TransformDir(Gf.Vec3d(0, 0, 1)))
    tcp_rotation = {"x_axis_world": _v16_json_vector(tcp_x),
                    "y_axis_world": _v16_json_vector(tcp_y),
                    "z_axis_world": _v16_json_vector(tcp_z)}

    fingers = {}
    for name in ("openarm_finger_joint1", "openarm_finger_joint2"):
        fingers[name] = _v16_finger_record(stage, name, cube_center, table_top, cache, tcp_matrix)
        if not fingers[name].get("error"):
            fingers[name]["inner_face_center_tcp_relative"] = _v16_json_vector(
                tcp_matrix.GetInverse().Transform(Gf.Vec3d(*fingers[name]["inner_face_center_world"])))

    valid = [fingers[n] for n in fingers if not fingers[n].get("error")]
    pair = {}
    if len(valid) == 2:
        a = np.asarray(fingers["openarm_finger_joint1"]["inner_face_center_world"], dtype=float)
        b = np.asarray(fingers["openarm_finger_joint2"]["inner_face_center_world"], dtype=float)
        midpoint = 0.5 * (a + b)
        na = np.asarray(fingers["openarm_finger_joint1"]["inner_face_normal_world"], dtype=float)
        nb = np.asarray(fingers["openarm_finger_joint2"]["inner_face_normal_world"], dtype=float)
        normal_dot = float(np.dot(na, nb))
        pair = {
            "inner_face_normals_dot": normal_dot,
            "inner_face_normals_opposing": bool(normal_dot <= -0.50),
            "inner_face_center_spacing_m": float(np.linalg.norm(b - a)),
            "inner_face_midpoint_world": _v16_json_vector(midpoint),
            "inner_face_midpoint_cube_relative": _v16_json_vector(midpoint - cube_center),
            "inner_face_midpoint_tcp_relative": _v16_json_vector(
                tcp_matrix.GetInverse().Transform(Gf.Vec3d(*midpoint))),
            "inner_face_midpoint_to_cube_center_m": float(np.linalg.norm(midpoint - cube_center)),
            "minimum_distal_region_table_clearance_m": float(min(
                fingers[n]["distal_region_min_table_clearance_m"] for n in fingers)),
            "minimum_whole_collider_table_clearance_m": float(min(
                fingers[n]["whole_collider_min_table_clearance_m"] for n in fingers)),
        }

    snapshot = {
        "label": str(label), "version": "V16.2", "timestamp_unix": float(time.time()),
        "cube_center_world": _v16_json_vector(cube_center), "table_top_z_m": table_top,
        "tcp_prim_path": str(tcp.GetPath()), "tcp_world_position": _v16_json_vector(tcp_pos),
        "tcp_world_orientation_axes": tcp_rotation,
        "tcp_to_cube_center_world": _v16_json_vector(cube_center - tcp_pos),
        "joint_state_and_drive_targets": _v16_joint_state_snapshot(stage),
        "fingers": fingers, "pair": pair, "read_only": True,
    }
    try:
        with open(V16_CALIBRATION_FILE, "r") as f:
            db = json.load(f)
    except Exception:
        db = {"format": "OpenArm V16/V16.2 read-only geometry calibration", "snapshots": {}}
    db.setdefault("snapshots", {})  # Original V16 data is deliberately untouched.
    db.setdefault("snapshots_v162", {})[str(label)] = snapshot
    temp_path = V16_CALIBRATION_FILE + ".v162.tmp"
    with open(temp_path, "w") as f:
        json.dump(db, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, V16_CALIBRATION_FILE)

    print("\\n" + "=" * 78)
    print("V16.2 READ-ONLY CANDIDATE NORMAL / MESH REGION / ee_tcp CALIBRATION:", label)
    print("ee_tcp world position (m):", tuple(np.round(tcp_pos, 6)))
    print("Cube center world (m):", tuple(np.round(cube_center, 6)))
    print("TCP-to-cube vector (mm):", tuple(np.round(1000.0 * (cube_center - tcp_pos), 3)))
    for name, item in fingers.items():
        print("  %s body=%s vertices=%s" % (name, item.get("body_path"), item.get("collider_vertex_count")))
        for candidate in item.get("candidate_inner_faces", []):
            print("    CANDIDATE candidate=%s valid=%s normal_world=%s normal_source=%s alignment_to_expected=%s triangles=%s vertices=%s source=%s mesh_region=%s rejection=%s" % (
                candidate.get("candidate"), candidate.get("valid"), candidate.get("normal_world"),
                candidate.get("normal_source"), candidate.get("normal_alignment_to_expected"),
                candidate.get("triangle_count"), candidate.get("vertex_count"),
                candidate.get("patch_source"), candidate.get("mesh_region"),
                candidate.get("rejection_reason")))
            if candidate.get("center_tcp_relative") is not None:
                print("      candidate center relative ee_tcp (mm):", tuple(np.round(1000*np.asarray(candidate["center_tcp_relative"]), 3)))
        if item.get("error"):
            print("    [WARN]", item["error"])
            continue
        print("    inner face center world (m):", tuple(np.round(item["inner_face_center_world"], 6)))
        print("    inner face relative Cube (mm):", tuple(np.round(1000*np.asarray(item["inner_face_center_cube_relative"]), 3)))
        print("    inner face relative ee_tcp (mm):", tuple(np.round(1000*np.asarray(item["inner_face_center_tcp_relative"]), 3)))
        print("    selected candidate=%s normal=%s alignment=%.4f" % (
            item.get("selected_candidate"), item.get("inner_face_normal_world"),
            item.get("inner_face_normal_alignment", float("nan"))))
        print("    distal region table clearance (mm): %.3f" % (1000*item["distal_region_min_table_clearance_m"]))
        print("    whole collider table clearance (mm): %.3f" % (1000*item["whole_collider_min_table_clearance_m"]))
    if pair:
        print("  inner-face normals dot=%.4f opposing=%s" % (
            pair.get("inner_face_normals_dot", float("nan")),
            pair.get("inner_face_normals_opposing", False)))
        print("  inner-face spacing (mm): %.3f" % (1000*pair["inner_face_center_spacing_m"]))
        print("  inner-face midpoint offset from Cube center (mm): %.3f" % (1000*pair["inner_face_midpoint_to_cube_center_m"]))
        print("  minimum distal table clearance (mm): %.3f" % (1000*pair["minimum_distal_region_table_clearance_m"]))
    print("Original V16 snapshots preserved at database['snapshots'].")
    print("V16.2 snapshots saved at database['snapshots_v162']:", V16_CALIBRATION_FILE)
    print("=" * 78 + "\\n")
    return snapshot


def _v162_stationarity_sample(robot, state_prefix, require_bilateral):
    """Return a strict one-frame stationarity result for all 7 arm + 2 finger DOFs."""
    count_key = state_prefix + "_stable_frames"
    prev_key = state_prefix + "_previous_joint_positions"
    try:
        if robot is None or not getattr(robot, "handles_initialized", False):
            raise RuntimeError("articulation is unavailable or not initialized")
        names = list(robot.dof_names)
        required = JOINT_NAMES + ["openarm_finger_joint1", "openarm_finger_joint2"]
        missing = [n for n in required if n not in names]
        if missing:
            raise RuntimeError("missing required DOFs: " + ", ".join(missing))
        indices = np.asarray([names.index(n) for n in required], dtype=int)
        positions_all = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)
        velocities_all = np.asarray(robot.get_joint_velocities(), dtype=float).reshape(-1)
        if (len(positions_all) <= int(np.max(indices)) or len(velocities_all) <= int(np.max(indices))):
            raise RuntimeError("articulation returned incomplete joint arrays")
        positions = positions_all[indices]
        velocities = velocities_all[indices]
        if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))):
            raise RuntimeError("non-finite joint position or velocity")

        arm_speed = float(np.max(np.abs(np.degrees(velocities[:7]))))
        finger_speed = float(np.max(np.abs(velocities[7:])))
        previous = state.get(prev_key)
        if previous is None:
            arm_step = float("inf")
            finger_step = float("inf")
        else:
            delta = positions - np.asarray(previous, dtype=float)
            arm_step = float(np.max(np.abs(np.degrees(delta[:7]))))
            finger_step = float(np.max(np.abs(delta[7:])))
        state[prev_key] = positions.copy()
        bilateral_ok = True if not require_bilateral else bool(require_bilateral)
        ok = bool(
            bilateral_ok
            and arm_speed <= V162_ARM_SPEED_LIMIT_DEG_S
            and finger_speed <= V162_FINGER_SPEED_LIMIT_M_S
            and arm_step <= V162_ARM_STEP_LIMIT_DEG
            and finger_step <= V162_FINGER_STEP_LIMIT_M
        )
        count = int(state.get(count_key, 0)) + 1 if ok else 0
        state[count_key] = count
        return {
            "ok": ok, "count": count,
            "arm_speed_deg_s": arm_speed, "finger_speed_m_s": finger_speed,
            "arm_step_deg": arm_step, "finger_step_m": finger_step,
            "reason": None if ok else "one or more measured joint speeds/displacements exceeded strict stationary limits",
        }
    except Exception as exc:
        state[count_key] = 0
        state[prev_key] = None
        return {
            "ok": False, "count": 0,
            "arm_speed_deg_s": float("inf"), "finger_speed_m_s": float("inf"),
            "arm_step_deg": float("inf"), "finger_step_m": float("inf"),
            "reason": "%s: %s" % (type(exc).__name__, str(exc)),
        }


def _v162_try_stable_visual_capture(robot, bilateral_contact):
    """Hard gate: 30 consecutive update samples with bilateral contact and all DOFs at rest."""
    if state.get("v162_visual_capture_done") or state.get("phase") != "verify_grasp_contact":
        return False
    if not bilateral_contact:
        state["v162_stable_frames"] = 0
        state["v162_previous_joint_positions"] = None
        return False
    sample = _v162_stationarity_sample(robot, "v162", True)
    count = int(sample["count"])
    if count == 1 or count % 5 == 0 or count >= V162_STABLE_FRAMES_REQUIRED:
        print("[V16.2 HARD STABILITY GATE] bilateral=%s arm_speed=%.6f deg/s arm_step=%.6f deg finger_speed=%.8f m/s finger_step=%.8f m stable=%d/%d reason=%s" % (
            bool(bilateral_contact), sample["arm_speed_deg_s"], sample["arm_step_deg"],
            sample["finger_speed_m_s"], sample["finger_step_m"],
            count, V162_STABLE_FRAMES_REQUIRED, sample["reason"]))
    if count >= V162_STABLE_FRAMES_REQUIRED:
        state["v162_capture_authorized"] = True
        try:
            _v16_capture_snapshot("visual_grasp")
            state["v162_visual_capture_done"] = True
            print("[V16.2] DATA SAVED: all 7 arm joints and both gripper DOFs passed 30 consecutive stationary samples with bilateral Cube contact.")
            return True
        except Exception as exc:
            print("[V16.2] SNAPSHOT WRITE FAILED; no capture completion: %s: %s" % (type(exc).__name__, str(exc)))
            state["v162_stable_frames"] = 0
            state["v162_previous_joint_positions"] = None
            return False
        finally:
            state["v162_capture_authorized"] = False
    return False

def _v16_start_legacy_pose_watcher():
    """Wait read-only for a closed gripper and 30 consecutive stationary samples."""
    from isaacsim.core.prims import SingleArticulation
    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_v162_readonly_pose_watcher")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("V16.2 read-only watcher could not initialize articulation handles.")
    dof_names = list(robot.dof_names)
    required = JOINT_NAMES + ["openarm_finger_joint1", "openarm_finger_joint2"]
    missing = [name for name in required if name not in dof_names]
    if missing:
        raise RuntimeError("V16.2 watcher missing DOFs: " + ", ".join(missing))
    indices = np.asarray([dof_names.index(name) for name in required], dtype=int)
    monitor = {"frames": 0, "done": False, "subscription": None, "previous": None, "stable": 0}

    def _watch(_event):
        if monitor["done"] or not omni.timeline.get_timeline_interface().is_playing():
            return
        monitor["frames"] += 1
        try:
            q = np.asarray(robot.get_joint_positions(), dtype=float)[indices]
            qd = np.asarray(robot.get_joint_velocities(), dtype=float)[indices]
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd))):
                raise RuntimeError("non-finite joint state")
            arm_speed = float(np.max(np.abs(np.degrees(qd[:7]))))
            finger_speed = float(np.max(np.abs(qd[7:])))
            previous = monitor["previous"]
            if previous is None:
                arm_step, finger_step = float("inf"), float("inf")
            else:
                delta = q - previous
                arm_step = float(np.max(np.abs(np.degrees(delta[:7]))))
                finger_step = float(np.max(np.abs(delta[7:])))
            monitor["previous"] = q.copy()
            arm_error = float(np.max(np.abs(np.degrees(q[:7]) - V16_LEGACY_LOWER_DEG)))
            closed = bool(np.max(q[7:]) <= 0.0030)
            legacy_pose_ok = (not V16_CAPTURE_WAIT_FOR_LEGACY) or (arm_error <= 1.5)
            ok = bool(
                closed and legacy_pose_ok
                and arm_speed <= V162_ARM_SPEED_LIMIT_DEG_S
                and finger_speed <= V162_FINGER_SPEED_LIMIT_M_S
                and arm_step <= V162_ARM_STEP_LIMIT_DEG
                and finger_step <= V162_FINGER_STEP_LIMIT_M
            )
            monitor["stable"] = monitor["stable"] + 1 if ok else 0
            if monitor["frames"] % 30 == 0 or monitor["stable"] == 1:
                print("[V16.2 capture watcher] arm_error=%.4f deg arm_speed=%.6f deg/s arm_step=%.6f deg finger_pos=%s finger_speed=%.8f m/s finger_step=%.8f m stable=%d/%d" % (
                    arm_error, arm_speed, arm_step, tuple(np.round(q[7:], 6)),
                    finger_speed, finger_step, monitor["stable"], V162_STABLE_FRAMES_REQUIRED))
            if monitor["stable"] >= V162_STABLE_FRAMES_REQUIRED:
                state["v162_capture_authorized"] = True
                try:
                    _v16_capture_snapshot(V16_CAPTURE_LABEL)
                    monitor["done"] = True
                    print("[V16.2] DATA SAVED after 30 consecutive stationary samples.")
                finally:
                    state["v162_capture_authorized"] = False
                if monitor["subscription"] is not None:
                    monitor["subscription"].unsubscribe()
                    monitor["subscription"] = None
                builtins._openarm_v16_legacy_watcher = None
        except Exception as exc:
            monitor["stable"] = 0
            monitor["previous"] = None
            print("[V16.2 capture watcher] read failed; counter reset: %s: %s" % (type(exc).__name__, str(exc)))

    monitor["subscription"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _watch, name="OpenArm_V162_ReadOnly_Stationary_Capture_Watcher")
    builtins._openarm_v16_legacy_watcher = monitor["subscription"]
    print("V16.2 read-only watcher armed: waiting for 30 consecutive stationary samples.")
    print("Hard limits: arm <= %.3f deg/s and %.4f deg/frame; fingers <= %.6f m/s and %.6f m/frame; both fingers closed." % (
        V162_ARM_SPEED_LIMIT_DEG_S, V162_ARM_STEP_LIMIT_DEG,
        V162_FINGER_SPEED_LIMIT_M_S, V162_FINGER_STEP_LIMIT_M))

def _run_grasp_geometry_diagnostics():
    """Read-only snapshot immediately after the gripper has closed and settled."""
    if state.get("grasp_geometry_diagnostic_done"):
        return
    state["grasp_geometry_diagnostic_done"] = True

    print("\n" + "=" * 78)
    print("V18 SPHERE GRASP GEOMETRY DIAGNOSTIC — READ ONLY")
    print("Capture point: GRASP reached, gripper closed and velocity settled")
    print("No joint targets, materials, collision settings, or rigid-body states are changed.")
    print("=" * 78)

    # PhysX Dynamic Control pose is the measurement reference for the cube.
    cube_physx, cube_velocity = _physx_sphere_state()
    cube_usd = _world_position(TARGET_PATH)
    print("[SPHERE] PhysX rigid-body center (m):", tuple(np.round(cube_physx, 6)))
    print("[SPHERE] PhysX linear velocity (m/s):  ", tuple(np.round(cube_velocity, 6)))
    print("[SPHERE] USD transform position (m):   ", tuple(np.round(cube_usd, 6)))
    print("[SPHERE] USD-PhysX difference (m): %.6f" % float(np.linalg.norm(cube_usd - cube_physx)))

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
        print("  Midpoint minus PhysX sphere center (m):", tuple(np.round(midpoint_error, 6)))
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
    if not state.get("v16_visual_snapshot_done"):
        state["v16_visual_snapshot_done"] = True
        print("[V16.2] Early geometry diagnostics completed; snapshot deferred until the 30-frame hard stationary gate passes.")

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


def _physx_sphere_state():
    """Return the cube pose and linear velocity from PhysX Dynamic Control."""
    dc = state.get("dynamic_control")
    handle = state.get("dynamic_cube_handle")
    if dc is None:
        raise RuntimeError("Dynamic Control interface is unavailable during lift diagnostics.")
    if handle is None:
        handle = dc.get_rigid_body(TARGET_PATH)
        if not handle:
            raise RuntimeError("Dynamic Control cannot resolve cube rigid body: " + TARGET_PATH)
        state["dynamic_cube_handle"] = handle
    pose = dc.get_rigid_body_pose(handle)
    velocity = dc.get_rigid_body_linear_velocity(handle)
    xyz = np.array([float(pose.p.x), float(pose.p.y), float(pose.p.z)], dtype=float)
    linear = np.array([float(velocity.x), float(velocity.y), float(velocity.z)], dtype=float)
    return xyz, linear


def _set_cartesian_phase(name, position, rotation):
    measured_position, measured_rotation = _tool_pose()
    state["phase"] = name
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




def _v18_normalize(vector, label):
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm < 1.0e-9:
        raise RuntimeError("V18.1.2 cannot normalize " + label)
    return value / norm


def _v18_create_prism_mesh(stage, body_path, prim_name, start_local, end_local,
                           inward_local, width_m, depth_m):
    """Create one rectangular V-rail as a convex collision mesh under a finger body."""
    axis = _v18_normalize(end_local - start_local, "rail axis")
    inward = _v18_normalize(inward_local, "finger inward axis")
    width_axis = _v18_normalize(np.cross(axis, inward), "rail width axis")
    half_width = 0.5 * float(width_m)
    half_depth = 0.5 * float(depth_m)

    vertices = []
    for endpoint in (start_local, end_local):
        for width_sign in (-1.0, 1.0):
            for depth_sign in (-1.0, 1.0):
                point = (endpoint
                         + width_sign * half_width * width_axis
                         + depth_sign * half_depth * inward)
                vertices.append(Gf.Vec3f(float(point[0]), float(point[1]), float(point[2])))

    # Vertex order: start(-w,-n), start(-w,+n), start(+w,-n), start(+w,+n),
    # then the same four vertices at the rail end.
    face_indices = [
        0, 2, 3, 1,   # start cap
        4, 5, 7, 6,   # end cap
        0, 1, 5, 4,   # -width side
        2, 6, 7, 3,   # +width side
        0, 4, 6, 2,   # -inward side
        1, 3, 7, 5,   # +inward side
    ]
    mesh_path = body_path + "/" + prim_name
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr(face_indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr().Set([V18_ANTIROLL_PAD_COLOR])

    mesh_prim = mesh.GetPrim()
    collision_api = UsdPhysics.CollisionAPI.Apply(mesh_prim)
    collision_api.CreateCollisionEnabledAttr().Set(False)
    mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
    mesh_collision_api.CreateApproximationAttr().Set("convexHull")
    return mesh_path


def _create_v18_antiroll_pads(stage):
    """Create five small, repeated V-chevron patterns on each inner finger face."""
    if stage is None:
        raise RuntimeError("V18.1.2 cannot create anti-roll pads without a USD stage.")
    tcp_prim = stage.GetPrimAtPath(ARM_ROOT + "/openarm_ee_tcp")
    if not tcp_prim.IsValid():
        raise RuntimeError("V18.1.2 authoritative TCP prim is missing.")

    # Remove only pads authored by this script in a previous run, including old V18.1.2 rails.
    for body_path in ("/openarm/openarm_right_finger", "/openarm/openarm_left_finger"):
        body_prim = stage.GetPrimAtPath(body_path)
        if body_prim.IsValid():
            for child in list(body_prim.GetChildren()):
                if child.GetName().startswith("V18_AntiRollPad_"):
                    stage.RemovePrim(child.GetPath())

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    tcp_world = xform_cache.GetLocalToWorldTransform(tcp_prim)
    tcp_position = _vec3(tcp_world.ExtractTranslation())
    sphere_center_world = tcp_position + np.array([
        -GRASP_TCP_X_OFFSET_M,
        0.0,
        -(GRASP_TCP_ABOVE_CUBE_CENTER_M - GRASP_TCP_Z_DOWN_OFFSET_M),
    ], dtype=float)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    tcp_x_world = _v18_normalize(
        _vec3(tcp_world.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))), "TCP X axis"
    )

    finger_specs = (
        ("openarm_finger_joint1", "right"),
        ("openarm_finger_joint2", "left"),
    )
    created = []

    for joint_name, label in finger_specs:
        joint = stage.GetPrimAtPath(ARM_ROOT + "/joints/" + joint_name)
        if not joint.IsValid():
            raise RuntimeError("V18.1.2 missing finger joint: " + joint_name)
        relation = joint.GetRelationship("physics:body1")
        targets = relation.GetTargets() if relation else []
        if not targets:
            raise RuntimeError("V18.1.2 missing physics:body1 on " + joint_name)
        body_path = str(targets[0])
        body = stage.GetPrimAtPath(body_path)
        if not body.IsValid():
            raise RuntimeError("V18.1.2 finger body is invalid: " + body_path)

        body_world = xform_cache.GetLocalToWorldTransform(body)
        world_to_body = body_world.GetInverse()
        body_origin_world = _vec3(body_world.Transform(Gf.Vec3d(0.0, 0.0, 0.0)))

        inward_world = tcp_position - body_origin_world
        inward_world = inward_world - float(np.dot(inward_world, world_up)) * world_up
        inward_world = _v18_normalize(inward_world, label + " inward world axis")

        lateral_world = tcp_x_world
        lateral_world = lateral_world - float(np.dot(lateral_world, inward_world)) * inward_world
        lateral_world = lateral_world - float(np.dot(lateral_world, world_up)) * world_up
        if float(np.linalg.norm(lateral_world)) < 1.0e-8:
            lateral_world = np.cross(world_up, inward_world)
        lateral_world = _v18_normalize(lateral_world, label + " lateral world axis")

        inward_local = _v18_normalize(
            _vec3(world_to_body.TransformDir(Gf.Vec3d(*inward_world.tolist()))),
            label + " inward local axis"
        )
        lateral_local = _v18_normalize(
            _vec3(world_to_body.TransformDir(Gf.Vec3d(*lateral_world.tolist()))),
            label + " lateral local axis"
        )
        up_local = _v18_normalize(
            _vec3(world_to_body.TransformDir(Gf.Vec3d(*world_up.tolist()))),
            label + " up local axis"
        )
        sphere_center_local = _vec3(
            world_to_body.Transform(Gf.Vec3d(*sphere_center_world.tolist()))
        )

        collision_cloud, shape_records = _v16_body_collision_points(
            stage, body_path, xform_cache
        )
        if collision_cloud is None or len(collision_cloud.get("body_local", [])) == 0:
            raise RuntimeError("V18.1.2 could not read collision vertices for " + body_path)
        local_points = np.asarray(collision_cloud["body_local"], dtype=float)
        local_min = np.min(local_points, axis=0)
        local_max = np.max(local_points, axis=0)
        local_extent = local_max - local_min
        measured_width = float(np.ptp(local_points @ lateral_local))
        required_width = 2.0 * V18_V_RAIL_HALF_SPAN_M + V18_V_RAIL_WIDTH_M
        if required_width > measured_width - 0.0002:
            raise RuntimeError(
                "V18.1.2 small-V width %.2f mm exceeds measured %s finger width %.2f mm."
                % (1000.0 * required_width, label, 1000.0 * measured_width)
            )

        inner_face_projection = float(np.max(local_points @ inward_local))
        sphere_projection = float(np.dot(sphere_center_local, inward_local))
        rail_plane_projection = (
            inner_face_projection + 0.5 * V18_V_RAIL_DEPTH_M
            - V18_V_RAIL_FACE_OVERLAP_M
        )
        plane_offset = rail_plane_projection - sphere_projection
        base_center = sphere_center_local + inward_local * plane_offset

        for row in range(V18_V_PATTERN_COUNT):
            row_offset = (row - 0.5 * (V18_V_PATTERN_COUNT - 1)) * V18_V_PATTERN_PITCH_M
            row_center = base_center + up_local * row_offset
            # Each small V is a pair of narrow raised rails meeting at a shallow apex.
            apex = row_center + up_local * (0.5 * V18_V_RAIL_RISE_M)
            endpoint_a = row_center - up_local * (0.5 * V18_V_RAIL_RISE_M) - lateral_local * V18_V_RAIL_HALF_SPAN_M
            endpoint_b = row_center - up_local * (0.5 * V18_V_RAIL_RISE_M) + lateral_local * V18_V_RAIL_HALF_SPAN_M
            suffix = "Row%02d" % row
            path_a = _v18_create_prism_mesh(
                stage, body_path, "V18_AntiRollPad_%s_A" % suffix,
                apex, endpoint_a, inward_local, V18_V_RAIL_WIDTH_M, V18_V_RAIL_DEPTH_M
            )
            path_b = _v18_create_prism_mesh(
                stage, body_path, "V18_AntiRollPad_%s_B" % suffix,
                apex, endpoint_b, inward_local, V18_V_RAIL_WIDTH_M, V18_V_RAIL_DEPTH_M
            )
            created.extend([path_a, path_b])

        print("[V18.1.2 ANTI-ROLL PAD] %s finger: %s" % (label, body_path))
        print("  Measured collision local extent (mm):", tuple(np.round(1000.0 * local_extent, 3)))
        print("  Repeated small V patterns: %d; pitch: %.2f mm" % (
            V18_V_PATTERN_COUNT, 1000.0 * V18_V_PATTERN_PITCH_M))
        print("  Each V width/height (mm): %.2f / %.2f" % (
            1000.0 * (2.0 * V18_V_RAIL_HALF_SPAN_M), 1000.0 * V18_V_RAIL_RISE_M))
        print("  Rail width/depth (mm): %.2f / %.2f" % (
            1000.0 * V18_V_RAIL_WIDTH_M, 1000.0 * V18_V_RAIL_DEPTH_M))
        print("  Collision initially disabled; activation is deferred until GRASP close.")

    state["v18_antiroll_pad_paths"] = created
    state["v18_antiroll_pads_enabled"] = False
    print("[V18.1.2] Created %d small V-patterns (%d rails total) across both inner finger faces." % (
        2 * V18_V_PATTERN_COUNT, len(created)))
    print("[V18.1.2] Pad collision will be enabled at GRASP immediately before finger closing.")


def _set_v18_antiroll_pads_enabled(enabled):
    """Enable/disable only the repeated V18.1.2 pad colliders."""
    stage = omni.usd.get_context().get_stage()
    paths = list(state.get("v18_antiroll_pad_paths", []))
    if len(paths) != 2 * 2 * V18_V_PATTERN_COUNT:
        raise RuntimeError(
            "V18.1.2 expected %d anti-roll rail colliders; found %d."
            % (4 * V18_V_PATTERN_COUNT, len(paths))
        )
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("V18.1.2 anti-roll pad prim is missing: " + path)
        api = UsdPhysics.CollisionAPI.Apply(prim)
        api.CreateCollisionEnabledAttr().Set(bool(enabled))
    state["v18_antiroll_pads_enabled"] = bool(enabled)
    print("[V18.1.2] Anti-roll pad collision %s (%d rails)." % (
        "ENABLED" if enabled else "DISABLED", len(paths)))


def _create_adjacent_static_sphere(stage, low_material):
    """Create the dynamic 40 mm sphere beside the stationary cube."""
    table = stage.GetPrimAtPath(TABLE_PATH)
    cube = stage.GetPrimAtPath(CUBE_PATH)
    if not table.IsValid() or not cube.IsValid():
        raise RuntimeError("Cannot create target sphere: Table or GraspCube is missing.")

    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    table_range = bbox.ComputeWorldBound(table).ComputeAlignedRange()
    cube_range = bbox.ComputeWorldBound(cube).ComputeAlignedRange()
    table_max = np.asarray(table_range.GetMax(), dtype=float)
    cube_min = np.asarray(cube_range.GetMin(), dtype=float)
    cube_max = np.asarray(cube_range.GetMax(), dtype=float)
    cube_center = 0.5 * (cube_min + cube_max)

    # Place the sphere 5 mm beyond the cube's +X face, on the same tabletop.
    sphere_center = np.array([
        cube_center[0] + CUBE_SIZE_M * 0.5 + SPHERE_RADIUS_M + SPHERE_GAP_M,
        cube_center[1],
        table_max[2] + SPHERE_RADIUS_M,
    ], dtype=float)

    sphere = UsdGeom.Sphere.Define(stage, SPHERE_PATH)
    sphere.CreateRadiusAttr(SPHERE_RADIUS_M)
    sphere_prim = sphere.GetPrim()
    xformable = UsdGeom.Xformable(sphere_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(float(sphere_center[0]), float(sphere_center[1]), float(sphere_center[2]))
    )

    UsdPhysics.CollisionAPI.Apply(sphere_prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.RigidBodyAPI.Apply(sphere_prim).CreateRigidBodyEnabledAttr(True)
    mass_api = UsdPhysics.MassAPI.Apply(sphere_prim)
    mass_api.CreateMassAttr(0.05)
    sphere.CreateDisplayColorAttr().Set([Gf.Vec3f(0.15, 0.35, 0.9)])
    UsdShade.MaterialBindingAPI.Apply(sphere_prim).Bind(low_material)

    print("Dynamic grasp sphere created:", SPHERE_PATH)
    print("  Diameter (m): %.4f" % SPHERE_DIAMETER_M)
    print("  Initial center (m):" , tuple(np.round(sphere_center, 5)))
    print("  Cube-to-sphere surface gap (m): %.4f" % SPHERE_GAP_M)
    print("  Rigid body: dynamic; mass: 0.050 kg; collision: enabled")


def _bind_dynamic_target_material(stage):
    """Bind low friction to Table, cube and sphere; prepare sphere grasp friction."""
    table = stage.GetPrimAtPath(TABLE_PATH)
    cube = stage.GetPrimAtPath(CUBE_PATH)
    if not table.IsValid() or not cube.IsValid():
        raise RuntimeError("Table or GraspSphere is missing for scene setup.")
    if not table.HasAPI(UsdPhysics.CollisionAPI) or not cube.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("Table and GraspCube must both have collision APIs.")

    low_material = UsdShade.Material.Define(stage, DYNAMIC_MATERIAL_PATH)
    low_physics = UsdPhysics.MaterialAPI.Apply(low_material.GetPrim())
    low_physics.CreateStaticFrictionAttr().Set(DYNAMIC_FRICTION)
    low_physics.CreateDynamicFrictionAttr().Set(DYNAMIC_FRICTION)
    low_physics.CreateRestitutionAttr().Set(DYNAMIC_RESTITUTION)

    grasp_material = UsdShade.Material.Define(stage, GRASP_MATERIAL_PATH)
    grasp_physics = UsdPhysics.MaterialAPI.Apply(grasp_material.GetPrim())
    grasp_physics.CreateStaticFrictionAttr().Set(GRASP_FRICTION)
    grasp_physics.CreateDynamicFrictionAttr().Set(GRASP_FRICTION)
    grasp_physics.CreateRestitutionAttr().Set(GRASP_RESTITUTION)

    UsdShade.MaterialBindingAPI.Apply(table).Bind(low_material)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(low_material)
    _create_adjacent_static_sphere(stage, low_material)
    print("Low-friction material bound to Table and GraspCube:", DYNAMIC_MATERIAL_PATH)
    print("Dynamic target material bound to GraspSphere:", DYNAMIC_MATERIAL_PATH)
    print("Prepared high-friction material for GraspSphere:", GRASP_MATERIAL_PATH)


def _switch_sphere_to_grasp_material():
    """Switch only GraspSphere to high friction after the target has settled."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is available during grasp-friction switching.")

    table = stage.GetPrimAtPath(TABLE_PATH)
    cube = stage.GetPrimAtPath(TARGET_PATH)
    grasp_material_prim = stage.GetPrimAtPath(GRASP_MATERIAL_PATH)
    if not table.IsValid() or not cube.IsValid() or not grasp_material_prim.IsValid():
        raise RuntimeError("Table, GraspSphere, or prepared grasp material is missing.")

    # Confirm Table still uses the original low-friction material.
    table_binding = UsdShade.MaterialBindingAPI(table).ComputeBoundMaterial()
    table_material = table_binding[0] if table_binding else None
    if table_material is None or str(table_material.GetPath()) != DYNAMIC_MATERIAL_PATH:
        raise RuntimeError("Table is not bound to the expected low-friction material.")

    # Change only the sphere target material binding. Table remains untouched.
    grasp_material = UsdShade.Material(grasp_material_prim)
    UsdShade.MaterialBindingAPI.Apply(cube).Bind(grasp_material)

    cube_binding = UsdShade.MaterialBindingAPI(cube).ComputeBoundMaterial()
    cube_material = cube_binding[0] if cube_binding else None
    if cube_material is None or str(cube_material.GetPath()) != GRASP_MATERIAL_PATH:
        raise RuntimeError("GraspSphere high-friction material binding verification failed.")

    print("POST-MOTION FRICTION SWITCH COMPLETE")
    print("  Table material: {} (static/dynamic friction = {:.3f})".format(
        DYNAMIC_MATERIAL_PATH, DYNAMIC_FRICTION))
    print("  GraspSphere material: {} (static/dynamic friction = {:.3f})".format(
        GRASP_MATERIAL_PATH, GRASP_FRICTION))
    print("  GraspSphere material binding verification: PASS")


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
            cube_is_body0 = item.get("body0") == TARGET_PATH or str(item.get("body0", "")).startswith(TARGET_PATH + "/")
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


def _v18_json_safe(value):
    """Convert NumPy-rich diagnostic records into JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _v18_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_v18_json_safe(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _v18_reset_diagnostic_log(sphere_xyz, tcp_xyz):
    """Start a new persistent log at the verified bilateral-contact lift baseline."""
    try:
        folder = os.path.dirname(V18_DIAGNOSTIC_LOG_PATH)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        with open(V18_DIAGNOSTIC_LOG_PATH, "w", encoding="utf-8") as handle:
            header = {
                "type": "header",
                "version": "V18.0_STEP1_READ_ONLY",
                "target_path": TARGET_PATH,
                "sphere_radius_m": SPHERE_RADIUS_M if "SPHERE_RADIUS_M" in globals() else None,
                "sphere_baseline_xyz_m": _v18_json_safe(sphere_xyz),
                "tcp_baseline_xyz_m": _v18_json_safe(tcp_xyz),
                "finger_collision_geometry": _v18_json_safe(state.get("v18_finger_geometry", {})),
                "capture_policy": "Every PhysX frame during lift/verification; includes sphere pose/velocities, TCP, finger contacts, world/local contact points and normals, impulses, and contact migration.",
                "mutation_policy": "No joint targets, drives, trajectories, materials, collision geometry, rigid-body properties, or physics settings are changed by V18 diagnostics."
            }
            handle.write(json.dumps(header, ensure_ascii=False) + "\n")
        print("[V18 LOG] Persistent read-only sphere diagnostic log:", V18_DIAGNOSTIC_LOG_PATH)
    except Exception as exc:
        print("[V18 LOG ERROR] Could not initialize diagnostic log: %s: %s" % (type(exc).__name__, exc))


def _v18_append_lift_sample(sample):
    """Persist one complete PhysX-frame diagnostic record without affecting simulation."""
    try:
        record = {"type": "lift_frame", **_v18_json_safe(sample)}
        with open(V18_DIAGNOSTIC_LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except Exception as exc:
        if not state.get("v18_log_error_reported"):
            state["v18_log_error_reported"] = True
            print("[V18 LOG ERROR] Per-frame write failed: %s: %s" % (type(exc).__name__, exc))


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

            item["point_cube_local"] = _v15_world_point_to_local(point_world, TARGET_PATH)
            item["point_finger_local"] = _v15_world_point_to_local(point_world, finger_path)
            item["normal_cube_local"] = _v15_world_direction_to_local(normal_world, TARGET_PATH)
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
    cube_xyz, cube_velocity = _physx_sphere_state()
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
    _v18_append_lift_sample(sample)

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
        state.setdefault("v18_finger_geometry", {})[joint_name] = {
            "body_path": body_path,
            "collision_world_aabb": collision,
            "visual_world_aabb": visual,
        }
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

    # Persist the geometry readout independently of the long Script Editor console.
    # Use both the user's home directory and /tmp so the report is easy to locate
    # even when Isaac Sim is launched with a different working directory.
    report = {
        "type": "V18.0.2_FINGER_GEOMETRY_READ_ONLY",
        "target_path": TARGET_PATH,
        "finger_geometry": _v18_json_safe(state.get("v18_finger_geometry", {})),
        "capture_note": "World-space collision and visible AABBs; no scene or physics settings changed.",
        "export_paths": [],
        "geometry_entry_count": len(state.get("v18_finger_geometry", {})),
    }
    export_candidates = [
        os.path.abspath(os.path.expanduser("~/openarm_v18_finger_geometry.json")),
        "/tmp/openarm_v18_finger_geometry.json",
    ]
    try:
        cwd_candidate = os.path.abspath(os.path.join(os.getcwd(), "openarm_v18_finger_geometry.json"))
        if cwd_candidate not in export_candidates:
            export_candidates.append(cwd_candidate)
    except Exception:
        pass

    export_successes = []
    export_errors = []
    for export_path in export_candidates:
        try:
            folder = os.path.dirname(export_path)
            if folder and not os.path.isdir(folder):
                os.makedirs(folder)
            with open(export_path, "w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            export_successes.append(export_path)
        except Exception as exc:
            export_errors.append({
                "path": export_path,
                "error": "%s: %s" % (type(exc).__name__, str(exc)),
            })

    report["export_paths"] = export_successes
    report["export_errors"] = export_errors
    # Rewrite successful copies with the final export status embedded in each file.
    for export_path in export_successes:
        try:
            with open(export_path, "w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            print("[V18.0.2] Finger geometry report saved:", export_path)
        except Exception as exc:
            print("[V18.0.2] Final report update failed for %s: %s: %s" % (
                export_path, type(exc).__name__, str(exc)))
    if not export_successes:
        print("[V18.0.2] ERROR: Could not write geometry report to any candidate path.")
    print("[V18.0.2] Geometry entries captured:", report["geometry_entry_count"])
    print("[V18.0.2] Export errors:", export_errors)


def _dynamic_target_physics_step(dt):
    """Run cube stability and read-only gripper audit on each PhysX step."""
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
                left_contact, _ = _finger_contacts_sphere("openarm_finger_joint1")
                right_contact, _ = _finger_contacts_sphere("openarm_finger_joint2")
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
        try:
            state["lift_physics_frame"] += 1
            current_frame = state["lift_physics_frame"]
            _v8_log_every_step(current_frame, dt)
        except Exception as exc:
            print("V8 LIFT PER-FRAME READ ERROR frame=%s: %s: %s" % (
                state.get("lift_physics_frame"), type(exc).__name__, exc))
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
            handle = dc.get_rigid_body(TARGET_PATH)
            if not handle:
                raise RuntimeError("Dynamic Control could not resolve rigid body: " + TARGET_PATH)
            state["dynamic_cube_handle"] = handle
            print("Dynamic Control rigid-body handle READY:", TARGET_PATH)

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
                    "Sphere did not settle on the table before motion. position=%s velocity=%s expected_center_z=%.5f"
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
    target_prim = stage.GetPrimAtPath(TARGET_PATH)
    if not table_prim.IsValid() or not target_prim.IsValid():
        raise RuntimeError("Demo table or GraspSphere missing; run test/10_GRASP_DEMO_SCENE_CREATED.py first.")
    if not target_prim.HasAPI(UsdPhysics.RigidBodyAPI) or not target_prim.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError("GraspSphere must have dynamic rigid-body and collision APIs.")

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
    state["tcp_prim_path"] = ARM_ROOT + "/openarm_ee_tcp"
    tcp_prim = stage.GetPrimAtPath(state["tcp_prim_path"])
    if not tcp_prim.IsValid():
        raise RuntimeError("Authoritative TCP prim is missing: " + state["tcp_prim_path"])
    state["table_min"] = _vec3(table_min)
    state["table_max"] = _vec3(table_max)
    state["cube_initial_position"] = None
    state["cube_start_z"] = None

    # The TCP is read directly from /openarm/openarm_ee_tcp; no finger-bound estimate is used.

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
    print("V11-V15 diagnostics retained; V16.3 uses the authoritative ee_tcp prim for Cartesian control.")
    print("Joint command limits: max speed=%.2f rad/s max acceleration=%.2f rad/s^2" % (
        MAX_JOINT_VELOCITY_RAD_S, MAX_JOINT_ACCELERATION_RAD_S2))
    print("DOF order:", dof_names)
    print("IK joint-chain body:", state["tool_body_path"], "| authoritative TCP prim:", state["tcp_prim_path"])
    print("Table bounds (m):", tuple(np.round(state["table_min"], 4)), "to", tuple(np.round(state["table_max"], 4)))
    print("Dynamic V1 sequence: PREGRASP -> wait cube stable -> +X move 0.015 m/s for 2.50 s -> stop/settle -> fresh RGB-D localization -> grasp/place/HOME")
    print("V16.3 GRASP ALIGNMENT: Cartesian IK uses /openarm/openarm_ee_tcp directly; V16.2 calibration capture gate is disabled. V14/V15 READ-ONLY LIFT TRACE: every PhysX frame logs contact geometry, local contact positions, normal/tangent impulse decomposition, contact migration, finger/Cube/Table contacts, and cube-TCP motion; no targets/settings are authored.")
    _initialize_vision_camera()
    print("Vision camera initialized. Arm will move to PREGRASP before image capture.")


def _prepare_cartesian_waypoints():
    measured_pregrasp_position, pregrasp_rotation = _tool_pose()
    cube = state["cube_initial_position"]
    # Keep the pregrasp point vertically above the shifted sphere grasp point.
    pregrasp_position = cube + np.array([
        GRASP_TCP_X_OFFSET_M, 0.0, PREGRASP_HEIGHT_M
    ])
    state["start_position"] = pregrasp_position.copy()
    state["start_rotation"] = pregrasp_rotation.copy()
    grasp_position = cube + np.array([
        GRASP_TCP_X_OFFSET_M,
        0.0,
        GRASP_TCP_ABOVE_CUBE_CENTER_M - GRASP_TCP_Z_DOWN_OFFSET_M,
    ])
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
    print("Sphere grasp TCP offset from center (m): X=+%.3f, Y=0.000, Z=%.3f" % (
        GRASP_TCP_X_OFFSET_M,
        GRASP_TCP_ABOVE_CUBE_CENTER_M - GRASP_TCP_Z_DOWN_OFFSET_M,
    ))
    print("Grasp adjustment from previous V17 target (m): X=+%.3f, Z=-%.3f" % (
        GRASP_TCP_X_OFFSET_M, GRASP_TCP_Z_DOWN_OFFSET_M
    ))
    print("Captured PREGRASP orientation; descending vertically onto the shifted sphere grasp point.")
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
    if not state.get("v18_antiroll_pads_enabled", False):
        _set_v18_antiroll_pads_enabled(True)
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
    _v9_audit_exit("close_gripper", "V13: bilateral GraspSphere contact and both finger speeds remained within tolerance for the required consecutive PhysX frames; phase_time>=1.2 s")
    # Proceed with the existing bilateral-contact gate; no additional geometry sampling.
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
        _set_cartesian_phase("grasp", points["grasp"], rotation)
    elif phase == "grasp":
        tcp_position, _ = _tool_pose()
        cube_position = _world_position(TARGET_PATH)
        print("TCP at grasp (m):", tuple(np.round(tcp_position, 4)))
        print("Sphere center at grasp (m):", tuple(np.round(cube_position, 4)))
        print("TCP-to-sphere center offset (m):", tuple(np.round(tcp_position - cube_position, 4)))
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
            # Raise friction on GraspSphere only; Table remains at 0.001.
            _switch_sphere_to_grasp_material()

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
                print("[V13 CLOSE TRANSITION] PASS: elapsed=%.3fs | F1 pos=%.6f vel=%.6f | F2 pos=%.6f vel=%.6f | bilateral GraspSphere contact and both finger speeds <=%.4f m/s for %d consecutive PhysX frames; close-position target tolerance is not required." % (
                    state["phase_time"], f1["position"], f1["velocity"],
                    f2["position"], f2["velocity"], GRIPPER_VELOCITY_TOL_M_S,
                    CLOSE_CONTACT_STABLE_FRAMES_REQUIRED))
                _begin_grasp_contact_check()
            elif state["phase_time"] > CLOSE_TIMEOUT_SECONDS:
                _v9_audit_exit(
                    "close_gripper",
                    "timeout: bilateral GraspSphere contact and low finger velocities were not stable for the required PhysX frames")
                print("[V13 CLOSE TRANSITION] BLOCKED: timeout=%.3fs | F1 pos=%.6f vel=%.6f cube_contact=%s slow=%s | F2 pos=%.6f vel=%.6f cube_contact=%s slow=%s | bilateral_stable=%d/%d | sensor_error=%s" % (
                    state["phase_time"], f1["position"], f1["velocity"],
                    gate.get("finger1_cube_contact", False), gate.get("finger1_slow", False),
                    f2["position"], f2["velocity"],
                    gate.get("finger2_cube_contact", False), gate.get("finger2_slow", False),
                    stable, CLOSE_CONTACT_STABLE_FRAMES_REQUIRED, gate.get("error")))
                _stop("GRIPPER CLOSE TIMEOUT: bilateral GraspSphere contact and low finger velocities did not remain stable for the required consecutive PhysX frames; stopping before contact verification and lift.")

        elif phase == "verify_grasp_contact":
            _set_gripper_target(CLOSE_POSITION_M)
            left_contact, left_paths = _finger_contacts_sphere("openarm_finger_joint1")
            right_contact, right_paths = _finger_contacts_sphere("openarm_finger_joint2")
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
                # Record both USD and PhysX positions as the true lift baseline.
                usd_start = _world_position(TARGET_PATH)
                physx_start, velocity_start = _physx_sphere_state()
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
                _v18_reset_diagnostic_log(physx_start, tcp_start)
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
                _v9_audit_exit("verify_grasp_contact", "bilateral contact timeout")
                _set_gripper_target(OPEN_POSITION_M)
                _stop("GRASP CONTACT TIMEOUT: bilateral finger-to-cube contact was not maintained for the required consecutive frames; lift aborted.")

        elif phase == "verify_lift":
            _set_gripper_target(CLOSE_POSITION_M)
            usd_xyz = _world_position(TARGET_PATH)
            physx_xyz, physx_velocity = _physx_sphere_state()
            tcp_xyz, _ = _tool_pose()
            left_contact, _ = _finger_contacts_sphere("openarm_finger_joint1")
            right_contact, _ = _finger_contacts_sphere("openarm_finger_joint2")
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
                print("Sphere position at open timeout (m):", tuple(np.round(_world_position(TARGET_PATH), 4)))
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
            cube_position = _world_position(TARGET_PATH)
            if state["phase_time"] >= RELEASE_SETTLE_SECONDS * 0.5 and state["release_sample"] is None:
                state["release_sample"] = cube_position.copy()
            if state["phase_time"] >= RELEASE_SETTLE_SECONDS:
                drift = float(np.linalg.norm(cube_position - state["release_sample"]))
                on_table = _table_contains_sphere(cube_position)
                print("Sphere after release (m):", tuple(np.round(cube_position, 4)))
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



# V18.0.3: capture finger geometry immediately when the script is loaded, while
# the timeline is stopped. This is read-only and does not require a grasp run.
try:
    print("\n[V18.0.3] Capturing fingertip collision/visual geometry before Play.")
    _run_v8_finger_collision_geometry_readout()
except Exception as _v1803_geometry_exc:
    print("[V18.0.3] Early geometry capture failed: %s: %s" % (
        type(_v1803_geometry_exc).__name__, str(_v1803_geometry_exc)))

if V16_CAPTURE_ONLY:
    _v16_start_legacy_pose_watcher()
    print("V16.2 capture-only watcher started. It will save only after 30 consecutive stationary samples; it does not command or pause the robot.")
else:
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
        _create_v18_antiroll_pads(_dynamic_stage)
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
    print("Script loaded. V18.1.2 adds five repeated small-V anti-roll patterns per finger for the 40 mm sphere.")
    print("Original drives, trajectory, materials, and finger colliders are retained; pad collision activates at GRASP close.")
    print("Press Play to run the sphere-target RGB-D grasp, lift, transfer and place sequence.")
