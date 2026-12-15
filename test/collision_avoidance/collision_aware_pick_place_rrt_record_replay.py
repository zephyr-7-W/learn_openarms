"""Convex-mesh collision pick/place planner for the OpenArm Isaac Sim scene.

New, separate progression script. It fits convex hulls to the loaded USD
collision meshes, replans each validated joint-space task segment, checks live
scene obstacle bounds before and during execution, and carries out a complete
pick/place/return sequence. The hull representation is conservative for
concave meshes; this remains a simulation learning example, not a safety PLC.
"""

from pathlib import Path
import builtins
import csv
import datetime
import math
import os
import random
import threading
import xml.etree.ElementTree as ET

import numpy as np
import omni
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom


ARM_ROOT = "/openarm"
TABLE_PATH = "/World/GraspDemo/Table"
CUBE_PATH = "/World/GraspDemo/GraspCube"
URDF_PATH = Path(os.environ.get(
    "OPENARM_URDF_PATH",
    "/home/zephyr/projects/Isaac_Sim/openarms/test/collision_avoidance/openarm.urdf",
)).expanduser()
ARM_JOINT_NAMES = ["openarm_joint%d" % i for i in range(1, 8)]
PREGRASP_DEG = np.array([-0.030, 0.062, 0.051, 67.715, 0.035, 0.265, -62.001])

# Planner settings (radians/meters).
RRT_MAX_ITERATIONS = 18000
RRT_GOAL_BIAS = 0.18
RRT_CORRIDOR_BIAS = 0.68
RRT_CORRIDOR_NOISE_RAD = (0.38, 0.85)
RRT_EXTEND_STEP_RAD = 0.22
# Sample densely enough that a small static obstacle cannot sit between two
# collision checks along a joint-space edge (the previous 0.035 rad step could
# move the tool several centimeters between samples).
EDGE_SAMPLE_STEP_RAD = 0.010
SHORTCUT_ATTEMPTS = 100
OBSTACLE_MARGIN_M = 0.025
START_OVERLAP_TOLERANCE_M = 0.002
SELF_COLLISION_EXCLUSION_HOPS = 2
MAX_SAT_FACE_AXES = 128
MAX_SAT_EDGE_AXES = 128
GRIPPER_PATH = ARM_ROOT + "/joints/openarm_finger_joint1"
OPEN_POSITION_M = 0.043
CLOSE_POSITION_M = 0.001
LOWER_DEG = np.array([-7.477, -9.401, 15.155, 104.664, -6.821, 9.952, -27.933])
PLACE_DEG = np.array([-46.7237, 47.1844, 34.4639, 51.3376, 37.2112, 3.7879, -45.4395])
# Keep joint3 slightly inside the URDF lower bound (-89.99999 deg), avoiding
# a floating-point limit rejection at the nominal -90 deg home pose.
HOME_DEG = np.array([90.0, 0.0, -89.9, 90.0, 0.0, 0.0, 0.0])
EXTRA_DYNAMIC_OBSTACLE_PATHS = list(getattr(
    builtins, "_openarm_extra_dynamic_obstacle_paths", []))
OBSTACLE_REPLAN_THRESHOLD_M = 0.015
GRIPPER_OPEN_RATE_M_S = 0.012
GRIPPER_CLOSE_RATE_M_S = 0.040
GRIPPER_SETTLE_SECONDS = 1.2
GRIPPER_PHASE_TIMEOUT_SECONDS = 8.0
PLACE_SETTLE_SECONDS = 1.0
MIN_CUBE_LIFT_M = 0.025
MAX_PLACE_DRIFT_M = 0.02

# Execution limits.
MAX_JOINT_SPEED_RAD_S = 0.45
MAX_JOINT_ACCEL_RAD_S2 = 0.9
FINAL_ERROR_RAD = math.radians(1.2)
# PhysX can report a small residual joint speed under contact/load even when
# the arm is within the sub-degree endpoint tolerance. Keep a stable-frame
# gate, but do not wait forever on the former 2 deg/s cutoff.
FINAL_SPEED_RAD_S = math.radians(3.2)
FINAL_STABLE_FRAMES = 12
MAX_EXECUTION_SECONDS = 180.0
# Stop a segment if the commanded endpoint is reached but the physical
# articulation cannot follow it. This catches contacts missed by proxy hulls.
TRACKING_ERROR_LIMIT_RAD = math.radians(3.0)
TRACKING_ERROR_HOLD_SECONDS = 2.0

# Execution diagnostics. CSV captures one row per simulation update; the replay
# draws planned/actual TCP curves and animates a marker along the measured path.
TCP_OFFSET_LINK7_M = np.array([0.0, 0.0, 0.1531], dtype=float)
EXECUTION_CSV_PATH = Path(os.environ.get(
    "OPENARM_EXECUTION_CSV", "/tmp/openarm_collision_execution_%s.csv" %
    datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))).expanduser()
REPLAY_MARKER_PATH = "/World/OpenArmPathDiagnostics/ActualTCPPlayback"
REPLAY_SPEED = 1.0


old = getattr(builtins, "_openarm_convex_pick_place_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_convex_pick_place_subscription = None
old_code_rrt = getattr(builtins, "_openarm_code_rrt_subscription", None)
if old_code_rrt is not None:
    old_code_rrt.unsubscribe()
    builtins._openarm_code_rrt_subscription = None

convex_pick_place_state = {
    "phase": "wait_for_play",
    "subscription": None,
    "finished": False,
    "robot": None,
    "joint_indices": None,
    "gripper_index": None,
    "plan_thread": None,
    "plan_result": None,
    "plan_error": None,
    "path": None,
    "path_index": 0,
    "command_q": None,
    "command_velocity": None,
    "elapsed": 0.0,
    "progress_log_elapsed": 0.0,
    "stable_frames": 0,
    "holding_cube": False,
    "gripper_command": None,
    "phase_time": 0.0,
    "obstacle_snapshot": None,
    "plan_generation": 0,
    "urdf_model": None,
    "pending_goal": None,
    "segment_name": None,
    "cube_start_position": None,
    "cube_z_before_lift": None,
    "stable_gripper_frames": 0,
    "gripper_log_elapsed": 0.0,
    "obstacle_check_elapsed": 0.0,
            "tracking_error_elapsed": 0.0,
    "place_cube_reference": None,
    "diagnostic_rows": [],
    "diagnostic_elapsed": 0.0,
    "diagnostic_flush_rows": 0,
    "planned_tcp_paths": [],
    "actual_tcp_paths": {},
    "actual_tcp_sequence": [],
    "replay_points": [],
    "replay_index": 0,
    "replay_elapsed": 0.0,
    "replay_marker": None,
    "min_clearance_by_obstacle": {},
    "minimum_clearance": float("inf"),
    "minimum_clearance_pair": None,
}
builtins._openarm_convex_pick_place_state = convex_pick_place_state


def _rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return rz @ ry @ rx


def _origin_transform(origin):
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ", dtype=float)
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ", dtype=float)
    t = np.eye(4)
    t[:3, :3] = _rpy_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def _axis_motion(joint_type, axis, q):
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1.0e-10:
        axis = np.array([1.0, 0.0, 0.0])
    else:
        axis /= norm
    t = np.eye(4)
    if joint_type in ("revolute", "continuous"):
        x, y, z = axis
        c, s, one_c = math.cos(q), math.sin(q), 1.0 - math.cos(q)
        t[:3, :3] = np.array([
            [c + x*x*one_c, x*y*one_c - z*s, x*z*one_c + y*s],
            [y*x*one_c + z*s, c + y*y*one_c, y*z*one_c - x*s],
            [z*x*one_c - y*s, z*y*one_c + x*s, c + z*z*one_c],
        ])
    elif joint_type == "prismatic":
        t[:3, 3] = axis * q
    return t


def _load_urdf_model(path):
    if not path.is_file():
        raise RuntimeError("URDF not found: %s" % path)
    root = ET.parse(str(path)).getroot()
    joints = []
    child_parent = {}
    limits = {}
    for element in root.findall("joint"):
        name = element.get("name")
        kind = element.get("type", "fixed")
        parent = element.find("parent").get("link")
        child = element.find("child").get("link")
        axis_element = element.find("axis")
        axis = np.fromstring(axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0", sep=" ")
        spec = {
            "name": name,
            "type": kind,
            "parent": parent,
            "child": child,
            "origin": _origin_transform(element.find("origin") if element.find("origin") is not None else ET.Element("origin")),
            "axis": axis,
        }
        joints.append(spec)
        child_parent[child] = parent
        limit = element.find("limit")
        if name in ARM_JOINT_NAMES:
            if limit is None:
                raise RuntimeError("URDF joint has no limits: " + name)
            limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
    if set(limits) != set(ARM_JOINT_NAMES):
        raise RuntimeError("URDF must define limits for all seven arm joints.")
    parent_map = {child: parent for child, parent in child_parent.items()}
    return {
        "joints": joints,
        "links": [item.get("name") for item in root.findall("link")],
        "parent_map": parent_map,
        "limits": np.array([limits[name] for name in ARM_JOINT_NAMES], dtype=float),
        "base_link": "openarm",
        "finger_names": ("openarm_left_finger", "openarm_right_finger"),
    }


def _gf_matrix_to_numpy(matrix):
    origin = matrix.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
    x_axis = matrix.Transform(Gf.Vec3d(1.0, 0.0, 0.0)) - origin
    y_axis = matrix.Transform(Gf.Vec3d(0.0, 1.0, 0.0)) - origin
    z_axis = matrix.Transform(Gf.Vec3d(0.0, 0.0, 1.0)) - origin
    result = np.eye(4)
    result[:3, 0] = [x_axis[0], x_axis[1], x_axis[2]]
    result[:3, 1] = [y_axis[0], y_axis[1], y_axis[2]]
    result[:3, 2] = [z_axis[0], z_axis[1], z_axis[2]]
    result[:3, 3] = [origin[0], origin[1], origin[2]]
    return result


def _bbox_world(prim, bbox_cache):
    box = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return np.asarray(box.GetMin(), dtype=float), np.asarray(box.GetMax(), dtype=float)


def _corners(lower, upper):
    return np.array([
        [x, y, z]
        for x in (lower[0], upper[0])
        for y in (lower[1], upper[1])
        for z in (lower[2], upper[2])
    ], dtype=float)




def _bounded_directions(directions, maximum):
    """Bound dense USD hull SAT axes; omitted axes only add false positives."""
    directions = np.asarray(directions, dtype=float).reshape((-1, 3))
    if not len(directions):
        return directions
    norms = np.linalg.norm(directions, axis=1)
    valid = norms > 1.0e-9
    directions = directions[valid] / norms[valid, None]
    if not len(directions):
        return directions
    canonical = directions.copy()
    flip = ((canonical[:, 0] < -1.0e-10) |
            ((np.abs(canonical[:, 0]) <= 1.0e-10) & (canonical[:, 1] < -1.0e-10)) |
            ((np.abs(canonical[:, :2]) <= 1.0e-10).all(axis=1) & (canonical[:, 2] < 0.0)))
    canonical[flip] *= -1.0
    _, unique_indices = np.unique(np.round(canonical, 3), axis=0, return_index=True)
    directions = directions[np.sort(unique_indices)]
    if len(directions) > maximum:
        directions = directions[np.linspace(0, len(directions) - 1, maximum, dtype=int)]
    return directions


def _link_collision_hulls(stage, link_name, xform_cache):
    """Build convex hull proxies directly from each USD collision mesh."""
    try:
        from scipy.spatial import ConvexHull
    except Exception as exc:
        raise RuntimeError("Isaac Sim Python needs scipy.spatial.ConvexHull for this demo: %s" % exc)
    link_prim = stage.GetPrimAtPath(ARM_ROOT + "/" + link_name)
    if not link_prim.IsValid():
        return []
    link_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(link_prim))
    inverse_link = np.linalg.inv(link_world)
    hulls = []
    for prim in Usd.PrimRange(link_prim, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if prim.GetTypeName() != "Mesh" or "/collisions/" not in path:
            continue
        mesh_points = UsdGeom.Mesh(prim).GetPointsAttr().Get(Usd.TimeCode.Default())
        if mesh_points is None or len(mesh_points) == 0:
            continue
        points = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in mesh_points], dtype=float)
        if not np.all(np.isfinite(points)):
            continue
        mesh_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(prim))
        homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        link_points = (inverse_link @ (mesh_world @ homogeneous.T)).T[:, :3]
        hull = ConvexHull(link_points)
        vertices = link_points[np.asarray(hull.vertices, dtype=int)]
        normals = _bounded_directions(hull.equations[:, :3], MAX_SAT_FACE_AXES)
        hull_vertex_index = {int(original): i for i, original in enumerate(hull.vertices)}
        edge_indices = set()
        for face in np.asarray(hull.simplices, dtype=int):
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edge_indices.add(tuple(sorted((int(a), int(b)))))
        edges = []
        seen_edges = set()
        for a, b in edge_indices:
            if a not in hull_vertex_index or b not in hull_vertex_index:
                continue
            direction = vertices[hull_vertex_index[b]] - vertices[hull_vertex_index[a]]
            norm = float(np.linalg.norm(direction))
            if norm > 1.0e-9:
                direction /= norm
                canonical = direction if tuple(direction) >= tuple(-direction) else -direction
                key = tuple(np.round(canonical, 3))
                if key not in seen_edges:
                    seen_edges.add(key)
                    edges.append(direction)
        edges = _bounded_directions(edges, MAX_SAT_EDGE_AXES)
        hulls.append({"link": link_name, "vertices": vertices, "normals": normals,
                      "edges": np.asarray(edges, dtype=float), "source": path})
    return hulls




def _capture_collision_model(stage, model):
    """Snapshot USD collision meshes as per-link convex hulls."""
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    hulls = []
    present = set()
    for link_name in model["links"]:
        link_hulls = _link_collision_hulls(stage, link_name, xform_cache)
        if link_hulls:
            present.add(link_name)
            hulls.extend(link_hulls)
    required = {"openarm_link%d" % i for i in range(8)}
    missing = sorted(required - present)
    if missing:
        raise RuntimeError("USD collision meshes missing for links: " + ", ".join(missing))

    link7_prim = stage.GetPrimAtPath(ARM_ROOT + "/openarm_link7")
    link7_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(link7_prim))
    finger_relative = {}
    for finger in model["finger_names"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/" + finger)
        if prim.IsValid():
            finger_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(prim))
            finger_relative[finger] = np.linalg.inv(link7_world) @ finger_world

    measured_link_world = {}
    for link_name in model["links"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/" + link_name)
        if prim.IsValid():
            measured_link_world[link_name] = _gf_matrix_to_numpy(
                xform_cache.GetLocalToWorldTransform(prim))
    base_world = _gf_matrix_to_numpy(
        xform_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ARM_ROOT)))

    if convex_pick_place_state.get("holding_cube"):
        cube_prim = stage.GetPrimAtPath(CUBE_PATH)
        if cube_prim.IsValid():
            box_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            cube_lower, cube_upper = _bbox_world(cube_prim, box_cache)
            link7_world = measured_link_world["openarm_link7"]
            inverse_link7 = np.linalg.inv(link7_world)
            cube_world_corners = _corners(cube_lower, cube_upper)
            cube_h = np.concatenate([cube_world_corners, np.ones((8, 1))], axis=1)
            cube_local = (inverse_link7 @ cube_h.T).T[:, :3]
            inverse_rotation = inverse_link7[:3, :3]
            hulls.append({
                "link": "openarm_attached_cube", "parent_link": "openarm_link7",
                "vertices": cube_local, "normals": inverse_rotation @ np.eye(3),
                "edges": inverse_rotation @ np.eye(3), "source": CUBE_PATH,
            })

    neighbors = {name: set() for name in model["links"]}
    for child, parent in model["parent_map"].items():
        neighbors.setdefault(child, set()).add(parent)
        neighbors.setdefault(parent, set()).add(child)
    excluded = set()
    for source in neighbors:
        visited, frontier = {source}, {source}
        for _ in range(SELF_COLLISION_EXCLUSION_HOPS):
            frontier = set().union(*(neighbors.get(item, set()) for item in frontier)) - visited
            visited.update(frontier)
        excluded.update(frozenset((source, other)) for other in visited if other != source)
    self_pairs = []
    for i, first in enumerate(hulls):
        for j in range(i + 1, len(hulls)):
            second = hulls[j]
            first_parent = first.get("parent_link", first["link"])
            second_parent = second.get("parent_link", second["link"])
            attached_pair = "openarm_attached_cube" in (first["link"], second["link"])
            if attached_pair:
                arm_link = second_parent if first["link"] == "openarm_attached_cube" else first_parent
                if arm_link in ("openarm_left_finger", "openarm_right_finger", "openarm_link7"):
                    continue
            if first_parent != second_parent and frozenset((first_parent, second_parent)) not in excluded:
                self_pairs.append((i, j, first, second))
    return {
        "urdf": model, "base_world": base_world, "finger_relative": finger_relative,
        "hulls": hulls, "self_hull_pairs": self_pairs,
        "measured_link_world": measured_link_world, "limits": model["limits"],
    }


def _fk_local(q, urdf_model, finger_relative):
    q_by_name = dict(zip(ARM_JOINT_NAMES, q))
    transforms = {urdf_model["base_link"]: np.eye(4)}
    unresolved = list(urdf_model["joints"])
    for _ in range(len(unresolved) + 1):
        remaining = []
        progressed = False
        for joint in unresolved:
            parent = joint["parent"]
            if parent not in transforms:
                remaining.append(joint)
                continue
            name = joint["name"]
            value = q_by_name.get(name, 0.0)
            motion = _axis_motion(joint["type"], joint["axis"], value)
            transforms[joint["child"]] = transforms[parent] @ joint["origin"] @ motion
            progressed = True
        unresolved = remaining
        if not unresolved or not progressed:
            break
    if "openarm_link7" not in transforms:
        raise RuntimeError("Could not compute URDF forward kinematics to link7.")
    for finger, relative in finger_relative.items():
        transforms[finger] = transforms["openarm_link7"] @ relative
    return transforms










def _world_hulls(q, collision_model):
    transforms = _fk_local(q, collision_model["urdf"], collision_model["finger_relative"])
    result = []
    for hull in collision_model["hulls"]:
        parent_link = hull.get("parent_link", hull["link"])
        link_transform = collision_model["base_world"] @ transforms[parent_link]
        rotation, translation = link_transform[:3, :3], link_transform[:3, 3]
        result.append({
            "link": hull["link"], "source": hull["source"],
            "vertices": (rotation @ hull["vertices"].T).T + translation,
            "normals": (rotation @ hull["normals"].T).T,
            "edges": (rotation @ hull["edges"].T).T,
        })
    return result


def _sat_penetration(first, second):
    """Return minimum convex-polytope overlap in meters, or None if separated."""
    first_min, first_max = first["vertices"].min(axis=0), first["vertices"].max(axis=0)
    second_min, second_max = second["vertices"].min(axis=0), second["vertices"].max(axis=0)
    if np.any(first_max < second_min) or np.any(second_max < first_min):
        return None
    axes = np.concatenate((first["normals"], second["normals"]), axis=0)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1.0e-12)
    projection_a = first["vertices"] @ axes.T
    projection_b = second["vertices"] @ axes.T
    overlaps = np.minimum(projection_a.max(axis=0), projection_b.max(axis=0)) -\
        np.maximum(projection_a.min(axis=0), projection_b.min(axis=0))
    if np.any(overlaps < 0.0):
        return None
    minimum_overlap = float(np.min(overlaps))
    if len(first["edges"]) and len(second["edges"]):
        # At most 128 x 128 edge cross axes, even for high-resolution meshes.
        cross = np.cross(first["edges"][:, None, :], second["edges"][None, :, :]).reshape(-1, 3)
        lengths = np.linalg.norm(cross, axis=1)
        cross = cross[lengths > 1.0e-8]
        if len(cross):
            cross_axes = cross / np.linalg.norm(cross, axis=1, keepdims=True)
            projection_a = first["vertices"] @ cross_axes.T
            projection_b = second["vertices"] @ cross_axes.T
            cross_overlaps = np.minimum(projection_a.max(axis=0), projection_b.max(axis=0)) -\
                np.maximum(projection_a.min(axis=0), projection_b.min(axis=0))
            if np.any(cross_overlaps < 0.0):
                return None
            minimum_overlap = min(minimum_overlap, float(np.min(cross_overlaps)))
    return minimum_overlap


def _aabb_hull(lower, upper):
    return {"vertices": _corners(lower, upper), "normals": np.eye(3), "edges": np.eye(3)}


def _hull_aabb_signed_clearance(hull, lower, upper):
    """SAT signed clearance to an AABB; positive is separated, negative overlaps.

    This is a conservative separating-axis clearance, not an exact Euclidean
    distance. It includes hull face normals, box axes, and hull-edge/box-edge
    cross axes, which are the complete SAT directions for convex polytope/AABB.
    """
    vertices = hull["vertices"]
    hull_lower, hull_upper = vertices.min(axis=0), vertices.max(axis=0)
    axis_gap = np.maximum(np.maximum(lower - hull_upper, hull_lower - upper), 0.0)
    if np.any(axis_gap > 0.0):
        # Hull bounds enclose the geometry, so this AABB separation is a cheap,
        # conservative lower bound on true convex-hull clearance.
        return float(np.linalg.norm(axis_gap))
    box_vertices = _corners(lower, upper)
    axes = [hull["normals"], np.eye(3)]
    edges = hull["edges"]
    if len(edges):
        cross = np.cross(edges[:, None, :], np.eye(3)[None, :, :]).reshape((-1, 3))
        lengths = np.linalg.norm(cross, axis=1)
        cross = cross[lengths > 1.0e-9]
        if len(cross):
            axes.append(cross / np.linalg.norm(cross, axis=1, keepdims=True))
    axes = np.concatenate(axes, axis=0)
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1.0e-9] / lengths[lengths > 1.0e-9, None]
    p_hull, p_box = vertices @ axes.T, box_vertices @ axes.T
    gap_forward = p_box.min(axis=0) - p_hull.max(axis=0)
    gap_reverse = p_hull.min(axis=0) - p_box.max(axis=0)
    gaps = np.maximum(gap_forward, gap_reverse)
    if np.any(gaps > 0.0):
        return float(np.max(gaps))
    overlaps = np.minimum(p_hull.max(axis=0), p_box.max(axis=0)) - np.maximum(
        p_hull.min(axis=0), p_box.min(axis=0))
    return -float(np.min(overlaps))


def _tcp_world_from_q(q, collision_model):
    transforms = _fk_local(q, collision_model["urdf"], collision_model["finger_relative"])
    link7 = collision_model["base_world"] @ transforms["openarm_link7"]
    return (link7 @ np.r_[TCP_OFFSET_LINK7_M, 1.0])[:3]


def _actual_tcp_world(stage):
    prim = stage.GetPrimAtPath(ARM_ROOT + "/openarm_link7")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    matrix = _gf_matrix_to_numpy(cache.GetLocalToWorldTransform(prim))
    return (matrix @ np.r_[TCP_OFFSET_LINK7_M, 1.0])[:3]


def _refresh_finger_frames(stage, collision_model):
    """Track the two finger links as the gripper opens and closes."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    link7 = stage.GetPrimAtPath(ARM_ROOT + "/openarm_link7")
    if not link7.IsValid():
        return
    link7_world = _gf_matrix_to_numpy(cache.GetLocalToWorldTransform(link7))
    inverse_link7 = np.linalg.inv(link7_world)
    for finger in collision_model["urdf"]["finger_names"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/" + finger)
        if prim.IsValid():
            finger_world = _gf_matrix_to_numpy(cache.GetLocalToWorldTransform(prim))
            collision_model["finger_relative"][finger] = inverse_link7 @ finger_world


def _measure_clearances(q, collision_model, obstacles):
    world = _world_hulls(q, collision_model)
    minima = {}
    closest = (float("inf"), None, None)
    for obstacle in obstacles:
        best = float("inf")
        best_link = None
        for hull in world:
            if hull["link"] in obstacle.get("ignore_links", ()):
                continue
            margin = (0.0 if hull["link"] == "openarm_attached_cube" and
                      obstacle["name"] == "table" else obstacle["margin"])
            clearance = _hull_aabb_signed_clearance(
                hull, obstacle["lower"] - margin, obstacle["upper"] + margin)
            if clearance < best:
                best, best_link = clearance, hull["link"]
        minima[obstacle["name"]] = (best, best_link)
        if best < closest[0]:
            closest = (best, best_link, obstacle["name"])
    return minima, closest


def _diagnostic_header():
    fields = ["sim_time_s", "phase", "segment", "waypoint_index", "waypoint_count",
              "gripper_m", "tcp_x_m", "tcp_y_m", "tcp_z_m",
              "cube_x_m", "cube_y_m", "cube_z_m", "min_clearance_m",
              "closest_link", "closest_obstacle"]
    for name in ARM_JOINT_NAMES:
        fields.extend((name + "_actual_rad", name + "_velocity_rad_s",
                       name + "_target_rad"))
    return fields


def _flush_diagnostics():
    rows = convex_pick_place_state["diagnostic_rows"]
    if not rows:
        return
    write_header = not EXECUTION_CSV_PATH.exists() or EXECUTION_CSV_PATH.stat().st_size == 0
    EXECUTION_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXECUTION_CSV_PATH.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_diagnostic_header())
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    convex_pick_place_state["diagnostic_flush_rows"] += len(rows)
    rows.clear()


def _record_frame(stage, dt):
    state = convex_pick_place_state
    robot = state["robot"]
    q = np.asarray(robot.get_joint_positions(state["joint_indices"]), dtype=float)
    qd = np.asarray(robot.get_joint_velocities(state["joint_indices"]), dtype=float)
    target = state.get("command_q")
    if target is None:
        target = q
    tcp = _actual_tcp_world(stage)
    cube = _world_position(stage, CUBE_PATH)
    collision_model = state.get("diagnostic_collision_model")
    has_attached_cube = collision_model is not None and any(
        hull["link"] == "openarm_attached_cube" for hull in collision_model["hulls"])
    obstacles = _capture_obstacles(
        stage, include_cube=not state["holding_cube"] and not has_attached_cube,
        grasp_contact=state.get("segment_name") in ("grasp", "retreat"))
    if collision_model is None:
        collision_model = _capture_collision_model(stage, state["urdf_model"])
        state["diagnostic_collision_model"] = collision_model
    _refresh_finger_frames(stage, collision_model)
    clearance_by_name, closest = _measure_clearances(q, collision_model, obstacles)
    clearance, link, obstacle = closest
    if clearance < state["minimum_clearance"]:
        state["minimum_clearance"] = clearance
        state["minimum_clearance_pair"] = (link, obstacle)
    for name, (distance, _link) in clearance_by_name.items():
        current = state["min_clearance_by_obstacle"].get(name, float("inf"))
        state["min_clearance_by_obstacle"][name] = min(current, distance)
    state["diagnostic_elapsed"] += dt
    waypoint_count = len(state["path"]) if state.get("path") is not None else 0
    waypoint_index = state.get("path_index", 0)
    row = {
        "sim_time_s": round(state["diagnostic_elapsed"], 6),
        "phase": state.get("phase", ""), "segment": state.get("segment_name") or "",
        "waypoint_index": waypoint_index, "waypoint_count": waypoint_count,
        "gripper_m": float(robot.get_joint_positions(np.asarray([state["gripper_index"]]))[0]),
        "tcp_x_m": tcp[0], "tcp_y_m": tcp[1], "tcp_z_m": tcp[2],
        "cube_x_m": cube[0], "cube_y_m": cube[1], "cube_z_m": cube[2],
        "min_clearance_m": clearance, "closest_link": link or "",
        "closest_obstacle": obstacle or "",
    }
    for i, name in enumerate(ARM_JOINT_NAMES):
        row[name + "_actual_rad"] = q[i]
        row[name + "_velocity_rad_s"] = qd[i]
        row[name + "_target_rad"] = np.asarray(target)[i]
    state["diagnostic_rows"].append(row)
    state["actual_tcp_paths"].setdefault(state.get("segment_name") or "other", []).append(tcp.copy())
    state["actual_tcp_sequence"].append(tcp.copy())
    if len(state["diagnostic_rows"]) >= 300:
        _flush_diagnostics()


def _define_curve(stage, path, points, color, width=0.004):
    if len(points) < 2:
        return
    curve = UsdGeom.BasisCurves.Define(stage, path)
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreateCurveVertexCountsAttr([len(points)])
    curve.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in points])
    curve.CreateWidthsAttr([width] * len(points))
    curve.CreateDisplayColorAttr().Set([Gf.Vec3f(*color)])


def _start_path_replay(stage):
    state = convex_pick_place_state
    root_path = "/World/OpenArmPathDiagnostics"
    if stage.GetPrimAtPath(root_path).IsValid():
        stage.RemovePrim(root_path)
    UsdGeom.Scope.Define(stage, root_path)
    planned = state["planned_tcp_paths"]
    for index, item in enumerate(planned):
        _define_curve(stage, root_path + "/Planned_%02d_%s" % (index, item["segment"]),
                      item["points"], (0.1, 0.75, 1.0), 0.003)
    for index, (segment, points) in enumerate(state["actual_tcp_paths"].items()):
        if len(points) >= 2:
            _define_curve(stage, root_path + "/Actual_%02d_%s" % (index, segment),
                          points, (1.0, 0.65, 0.05), 0.005)
    actual_all = state["actual_tcp_sequence"]
    state["replay_points"] = actual_all
    state["replay_index"] = 0
    state["replay_elapsed"] = 0.0
    if actual_all:
        marker = UsdGeom.Sphere.Define(stage, REPLAY_MARKER_PATH)
        marker.CreateRadiusAttr(0.012)
        marker.CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.9, 0.05)])
        state["replay_marker"] = marker
        UsdGeom.Xformable(marker).AddTranslateOp().Set(Gf.Vec3d(*actual_all[0]))
    state["phase"] = "replay"
    state["finished"] = False
    print("Path diagnostics: planned TCP=cyan, measured TCP=orange, playback marker=yellow.")
    print("CSV feedback log: %s (%d rows)." % (
        EXECUTION_CSV_PATH, state["diagnostic_flush_rows"]))
    if state["minimum_clearance_pair"] is not None:
        print("Minimum measured SAT clearance to inflated obstacle AABBs: %.4f m (%s vs %s)." % (
            state["minimum_clearance"], *state["minimum_clearance_pair"]))
        print("Per-obstacle minimum clearance (m):", {
            key: round(value, 4) for key, value in state["min_clearance_by_obstacle"].items()})


def _update_path_replay(dt):
    state = convex_pick_place_state
    points = state["replay_points"]
    if not points:
        state["finished"] = True
        return
    state["replay_elapsed"] += dt * REPLAY_SPEED
    state["replay_index"] = min(len(points) - 1, int(state["replay_elapsed"] * 60.0))
    point = points[state["replay_index"]]
    UsdGeom.Xformable(state["replay_marker"].GetPrim()).GetOrderedXformOps()[0].Set(
        Gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
    if state["replay_index"] >= len(points) - 1:
        state["finished"] = True
        state["phase"] = "complete"
        print("Measured TCP path playback complete.")


def _hull_self_key(first, second):
    return tuple(sorted((first["source"], second["source"])))


def _is_collision(q, collision_model, obstacles):
    world = _world_hulls(q, collision_model)
    for index_a, index_b, first, second in collision_model["self_hull_pairs"]:
        penetration = _sat_penetration(world[index_a], world[index_b])
        if penetration is not None and penetration > collision_model["self_penetration_limits"][
                _hull_self_key(first, second)]:
            stats = collision_model.get("planner_collision_stats")
            if stats is not None:
                key = "self:%s/%s" % (first["link"], second["link"])
                stats[key] = stats.get(key, 0) + 1
            return True
    for obstacle in obstacles:
        for hull in world:
            if hull["link"] in obstacle.get("ignore_links", ()):
                continue
            margin = 0.0 if hull["link"] == "openarm_attached_cube" and obstacle["name"] == "table"\
                else obstacle["margin"]
            box = _aabb_hull(obstacle["lower"] - margin, obstacle["upper"] + margin)
            penetration = _sat_penetration(hull, box)
            allowed_contact = hull["link"] == "openarm_attached_cube" and obstacle["name"] == "table"
            if penetration is not None and (not allowed_contact or penetration > 0.005):
                stats = collision_model.get("planner_collision_stats")
                if stats is not None:
                    key = "obstacle:%s" % obstacle["name"]
                    stats[key] = stats.get(key, 0) + 1
                return True
    return False


def _collision_details(q, collision_model, obstacles, max_items=12):
    world = _world_hulls(q, collision_model)
    details = []
    for index_a, index_b, first, second in collision_model["self_hull_pairs"]:
        penetration = _sat_penetration(world[index_a], world[index_b])
        limit = collision_model.get("self_penetration_limits", {}).get(_hull_self_key(first, second), 0.0)
        if penetration is not None and penetration > limit:
            details.append("%s vs %s convex hull penetration %.4f m (allowed %.4f m)" % (
                first["link"], second["link"], penetration, limit))
    for obstacle in obstacles:
        for hull in world:
            if hull["link"] in obstacle.get("ignore_links", ()):
                continue
            margin = 0.0 if hull["link"] == "openarm_attached_cube" and obstacle["name"] == "table"\
                else obstacle["margin"]
            box = _aabb_hull(obstacle["lower"] - margin, obstacle["upper"] + margin)
            penetration = _sat_penetration(hull, box)
            allowed_contact = hull["link"] == "openarm_attached_cube" and obstacle["name"] == "table"
            if penetration is not None and (not allowed_contact or penetration > 0.005):
                details.append("%s vs %s convex/AABB overlap %.4f m" % (
                    hull["link"], obstacle["name"], penetration))
    return details[:max_items]


def _calibrate_reference_self_overlaps(reference_configurations, collision_model):
    """Allow only the worst convex-hull penetration found on the reference corridor."""
    maximum = {_hull_self_key(a, b): 0.0
               for _ia, _ib, a, b in collision_model["self_hull_pairs"]}
    for q in reference_configurations:
        world = _world_hulls(q, collision_model)
        for index_a, index_b, first, second in collision_model["self_hull_pairs"]:
            penetration = _sat_penetration(world[index_a], world[index_b])
            if penetration is not None:
                key = _hull_self_key(first, second)
                maximum[key] = max(maximum[key], penetration)
    collision_model["self_penetration_limits"] = {
        key: value + START_OVERLAP_TOLERANCE_M for key, value in maximum.items()
    }
    return sum(1 for value in maximum.values() if value > 0.0)


def _edge_clear(q0, q1, collision_model, obstacles):
    delta = q1 - q0
    steps = max(1, int(math.ceil(float(np.max(np.abs(delta))) / EDGE_SAMPLE_STEP_RAD)))
    for i in range(1, steps + 1):
        q = q0 + delta * (i / float(steps))
        if _is_collision(q, collision_model, obstacles):
            return False
    return True


def _suggest_static_obstacle_center(start, goal, collision_model, obstacles):
    """Find a model-space obstacle pose that blocks the direct edge, not endpoints."""
    dynamic = [item for item in obstacles if item["name"].startswith("dynamic_")]
    if not dynamic:
        return None
    size = float(np.max(dynamic[0]["upper"] - dynamic[0]["lower"]))
    half = np.full(3, size * 0.5, dtype=float)
    base = [item for item in obstacles if not item["name"].startswith("dynamic_")]
    steps = max(1, int(math.ceil(float(np.max(np.abs(goal - start))) /
                                 EDGE_SAMPLE_STEP_RAD)))
    for index in range(1, steps):
        q = start + (goal - start) * (index / float(steps))
        if _is_collision(q, collision_model, base):
            continue
        world_hulls = _world_hulls(q, collision_model)
        world_hulls.sort(key=lambda item: (
            0 if item["link"] == "openarm_attached_cube" else
            1 if item["link"] == "openarm_link7" else 2))
        for hull in world_hulls:
            center = (hull["vertices"].min(axis=0) + hull["vertices"].max(axis=0)) * 0.5
            lower, upper = center - half, center + half
            # Keep the suggested box physically clear of the fixed scene boxes.
            overlaps_scene = any(
                np.all(upper >= obstacle["lower"]) and np.all(lower <= obstacle["upper"])
                for obstacle in base
            )
            if overlaps_scene:
                continue
            candidate = {"name": "candidate", "lower": lower, "upper": upper,
                         "margin": OBSTACLE_MARGIN_M, "ignore_links": ()}
            if (_is_collision(start, collision_model, base + [candidate]) or
                    _is_collision(goal, collision_model, base + [candidate])):
                continue
            if _is_collision(q, collision_model, base + [candidate]):
                return center
    return None


def _trace(tree, node_index):
    path = []
    while node_index is not None:
        path.append(tree["nodes"][node_index])
        node_index = tree["parents"][node_index]
    path.reverse()
    return path


def _nearest(tree, target):
    nodes = np.asarray(tree["nodes"])
    index = int(np.argmin(np.linalg.norm(nodes - target[None, :], axis=1)))
    return index, nodes[index]


def _extend(tree, target, collision_model, obstacles):
    near_index, near = _nearest(tree, target)
    delta = target - near
    distance = float(np.linalg.norm(delta))
    if distance < 1.0e-9:
        return "reached", near_index
    candidate = target.copy() if distance <= RRT_EXTEND_STEP_RAD else near + delta * (RRT_EXTEND_STEP_RAD / distance)
    if not _edge_clear(near, candidate, collision_model, obstacles):
        return "trapped", None
    tree["nodes"].append(candidate)
    tree["parents"].append(near_index)
    index = len(tree["nodes"]) - 1
    return ("reached" if np.linalg.norm(candidate - target) < 1.0e-6 else "advanced"), index


def _connect(tree, target, collision_model, obstacles):
    while True:
        status, index = _extend(tree, target, collision_model, obstacles)
        if status != "advanced":
            return status, index


def _plan_rrt_connect(start, goal, collision_model, obstacles):
    limits = collision_model["limits"]
    if np.any(start < limits[:, 0]) or np.any(start > limits[:, 1]):
        raise RuntimeError("Measured start pose is outside URDF joint limits.")
    if np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1]):
        raise RuntimeError("Configured %s target is outside URDF joint limits." % convex_pick_place_state.get("segment_name"))
    direct_steps = max(1, int(math.ceil(
        float(np.max(np.abs(goal - start))) / EDGE_SAMPLE_STEP_RAD)))
    reference_path = [
        start + (goal - start) * (index / float(direct_steps))
        for index in range(direct_steps + 1)
    ]
    calibrated_pairs = _calibrate_reference_self_overlaps(reference_path, collision_model)
    collision_model["planner_collision_stats"] = {}
    print("Convex-hull self contacts bounded by %s reference corridor: %d pairs" %
          (convex_pick_place_state.get("segment_name"), calibrated_pairs))
    if _is_collision(start, collision_model, obstacles):
        details = _collision_details(start, collision_model, obstacles)
        raise RuntimeError("Measured start pose intersects the generated collision model/obstacles: " +
                           "; ".join(details))
    if _is_collision(goal, collision_model, obstacles):
        details = _collision_details(goal, collision_model, obstacles)
        raise RuntimeError("Target for %s intersects scene obstacles or exceeds reference self-overlap bounds: " %
                           convex_pick_place_state.get("segment_name") +
                           "; ".join(details))
    if _edge_clear(start, goal, collision_model, obstacles):
        print("Direct reference corridor passes table/cube checks and stays within its self-overlap envelope.")
        if convex_pick_place_state.get("segment_name") == "place":
            suggested = _suggest_static_obstacle_center(start, goal, collision_model, obstacles)
            if suggested is not None:
                print("Current static obstacle does not block the modeled place edge. "
                      "Model-derived candidate center (world m), clear of endpoints: %s" %
                      (tuple(np.round(suggested, 4)),))
            else:
                print("Current static obstacle does not block the modeled place edge, and no "
                      "endpoint-clear candidate was found along this direct joint-space path.")
        return [start.copy(), goal.copy()], 0

    rng = random.Random(321)
    tree_a = {"nodes": [start.copy()], "parents": [None]}
    tree_b = {"nodes": [goal.copy()], "parents": [None]}
    a_is_start = True
    for iteration in range(RRT_MAX_ITERATIONS):
        if rng.random() < RRT_GOAL_BIAS:
            sample = tree_b["nodes"][0].copy()
        elif rng.random() < RRT_CORRIDOR_BIAS:
            # Most useful solutions stay near the start-to-goal joint-space
            # corridor. Bias sampling there, while retaining global samples
            # below so the planner can still route around obstacles.
            alpha = rng.random()
            sample = start + alpha * (goal - start)
            noise_scale = rng.choice(RRT_CORRIDOR_NOISE_RAD)
            noise = np.asarray([rng.gauss(0.0, noise_scale) for _ in range(len(start))])
            sample = np.clip(sample + noise, limits[:, 0], limits[:, 1])
        else:
            sample = np.array([rng.uniform(lo, hi) for lo, hi in limits], dtype=float)
        status_a, index_a = _extend(tree_a, sample, collision_model, obstacles)
        if status_a != "trapped":
            q_new = tree_a["nodes"][index_a]
            status_b, index_b = _connect(tree_b, q_new, collision_model, obstacles)
            if status_b == "reached":
                path_a = _trace(tree_a, index_a)
                path_b = _trace(tree_b, index_b)
                if a_is_start:
                    path = path_a + list(reversed(path_b))[1:]
                else:
                    path = path_b + list(reversed(path_a))[1:]
                return path, iteration + 1
        tree_a, tree_b = tree_b, tree_a
        a_is_start = not a_is_start
    stats = collision_model.get("planner_collision_stats", {})
    top_rejections = sorted(stats.items(), key=lambda item: item[1], reverse=True)[:10]
    direct_path_collisions = []
    for fraction in np.linspace(0.1, 0.9, 9):
        q = start + float(fraction) * (goal - start)
        details = _collision_details(q, collision_model, obstacles, max_items=3)
        if details:
            direct_path_collisions.append("t=%.1f: %s" % (fraction, ", ".join(details)))
    raise RuntimeError(
        "RRT-Connect found no path after %d iterations. Most rejected samples: %s. "
        "Straight-line path samples: %s" % (
            RRT_MAX_ITERATIONS,
            "; ".join("%s=%d" % item for item in top_rejections) or "no collision counters",
            " | ".join(direct_path_collisions) or "no sampled collision"))


def _shortcut(path, collision_model, obstacles):
    if len(path) < 3:
        return path
    rng = random.Random(654)
    result = [p.copy() for p in path]
    for _ in range(SHORTCUT_ATTEMPTS):
        if len(result) < 3:
            break
        i, j = sorted(rng.sample(range(len(result)), 2))
        if j <= i + 1:
            continue
        if _edge_clear(result[i], result[j], collision_model, obstacles):
            result = result[:i + 1] + result[j:]
    dense = [result[0]]
    for first, second in zip(result[:-1], result[1:]):
        steps = max(1, int(math.ceil(float(np.max(np.abs(second - first))) / EDGE_SAMPLE_STEP_RAD)))
        for i in range(1, steps + 1):
            dense.append(first + (second - first) * (i / float(steps)))
    return dense








def _command_toward_waypoint(dt):
    path = convex_pick_place_state["path"]
    index = convex_pick_place_state["path_index"]
    command = convex_pick_place_state["command_q"]
    velocity = convex_pick_place_state["command_velocity"]
    target = path[index]
    error = target - command
    braking_speed = np.sqrt(np.maximum(0.0, 2.0 * MAX_JOINT_ACCEL_RAD_S2 * np.abs(error)))
    desired_speed = np.sign(error) * np.minimum(MAX_JOINT_SPEED_RAD_S, braking_speed)
    max_dv = MAX_JOINT_ACCEL_RAD_S2 * max(float(dt), 1.0e-4)
    velocity += np.clip(desired_speed - velocity, -max_dv, max_dv)
    velocity = np.clip(velocity, -MAX_JOINT_SPEED_RAD_S, MAX_JOINT_SPEED_RAD_S)
    updated = command + velocity * max(float(dt), 1.0e-4)
    crossed = (error * (target - updated) <= 0.0) & (np.abs(error) < 0.03)
    if np.any(crossed):
        updated[crossed] = target[crossed]
        velocity[crossed] = 0.0
    convex_pick_place_state["command_q"] = updated
    convex_pick_place_state["command_velocity"] = velocity
    if np.max(np.abs(target - updated)) < math.radians(0.15):
        convex_pick_place_state["command_q"] = target.copy()
        convex_pick_place_state["command_velocity"] = np.zeros(7, dtype=float)
        convex_pick_place_state["path_index"] += 1




def _capture_obstacles(stage, include_cube=True, grasp_contact=False):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    obstacles = []
    paths = [(TABLE_PATH, "table", True)]
    if include_cube:
        paths.append((CUBE_PATH, "cube", True))
    paths.extend((path, "dynamic_%d" % i, True)
                  for i, path in enumerate(EXTRA_DYNAMIC_OBSTACLE_PATHS))
    for path, name, required in paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            if required:
                raise RuntimeError("Required collision obstacle missing: " + path)
            continue
        lower, upper = _bbox_world(prim, cache)
        ignores = ()
        if name == "cube" and grasp_contact:
            ignores = ("openarm_left_finger", "openarm_right_finger")
        obstacles.append({"name": name, "path": path, "lower": lower,
                          "upper": upper, "margin": OBSTACLE_MARGIN_M,
                          "ignore_links": ignores})
    return obstacles


def _obstacle_snapshot(obstacles):
    return {item["path"]: (item["lower"].copy(), item["upper"].copy()) for item in obstacles}


def _obstacles_moved(previous, current):
    if previous is None:
        return False
    now = _obstacle_snapshot(current)
    if set(now) != set(previous):
        return True
    return any(max(float(np.max(np.abs(now[path][0] - previous[path][0]))),
                   float(np.max(np.abs(now[path][1] - previous[path][1])))) >
               OBSTACLE_REPLAN_THRESHOLD_M for path in now)


def _schedule_segment(target_deg, name):
    robot = convex_pick_place_state["robot"]
    stage = omni.usd.get_context().get_stage()
    current = np.asarray(robot.get_joint_positions(convex_pick_place_state["joint_indices"]), dtype=float)
    collision_model = _capture_collision_model(stage, convex_pick_place_state["urdf_model"])
    convex_pick_place_state["diagnostic_collision_model"] = collision_model
    include_cube = not convex_pick_place_state["holding_cube"]
    obstacles = _capture_obstacles(
        stage, include_cube=include_cube, grasp_contact=(name == "grasp" or name == "retreat"))
    target = np.radians(np.asarray(target_deg, dtype=float))
    convex_pick_place_state["plan_generation"] += 1
    generation = convex_pick_place_state["plan_generation"]
    convex_pick_place_state["pending_goal"] = target
    convex_pick_place_state["segment_name"] = name
    convex_pick_place_state["plan_result"] = None
    convex_pick_place_state["plan_error"] = None
    convex_pick_place_state["obstacle_snapshot"] = _obstacle_snapshot(obstacles)
    convex_pick_place_state["command_q"] = current.copy()
    convex_pick_place_state["command_velocity"] = np.zeros(7, dtype=float)
    convex_pick_place_state["path"] = None
    convex_pick_place_state["stable_frames"] = 0
    convex_pick_place_state["elapsed"] = 0.0
    convex_pick_place_state["progress_log_elapsed"] = 0.0
    convex_pick_place_state["phase"] = "planning"
    worker = threading.Thread(
        target=_worker_plan,
        args=(generation, current, target, collision_model, obstacles),
        name="OpenArmConvexPlan_%s" % name, daemon=True)
    convex_pick_place_state["plan_thread"] = worker
    worker.start()
    print("Planning segment %s from measured joints; obstacles refreshed." % name)
    for obstacle in obstacles:
        print("Obstacle %s AABB: %s to %s" % (
            obstacle["name"], tuple(np.round(obstacle["lower"], 4)),
            tuple(np.round(obstacle["upper"], 4))))


def _worker_plan(generation, start, goal, collision_model, obstacles):
    try:
        path, iterations = _plan_rrt_connect(start, goal, collision_model, obstacles)
        path = _shortcut(path, collision_model, obstacles)
        if generation == convex_pick_place_state["plan_generation"]:
            convex_pick_place_state["plan_result"] = (path, iterations)
    except Exception as exc:
        if generation == convex_pick_place_state["plan_generation"]:
            convex_pick_place_state["plan_error"] = str(exc)


def _preflight():
    if not URDF_PATH.is_file():
        raise RuntimeError("URDF missing: %s" % URDF_PATH)
    from isaacsim.core.prims import SingleArticulation
    stage = omni.usd.get_context().get_stage()
    if not stage.GetPrimAtPath(ARM_ROOT).IsValid():
        raise RuntimeError("OpenArm articulation missing at " + ARM_ROOT)
    model = _load_urdf_model(URDF_PATH)
    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_convex_pick_place")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles are not initialized.")
    names = list(robot.dof_names)
    missing = [name for name in ARM_JOINT_NAMES + ["openarm_finger_joint1"] if name not in names]
    if missing:
        raise RuntimeError("Missing articulation DOFs: " + ", ".join(missing))
    indices = np.asarray([names.index(name) for name in ARM_JOINT_NAMES], dtype=int)
    grip_index = names.index("openarm_finger_joint1")
    measured = np.asarray(robot.get_joint_positions(indices), dtype=float)
    collision = _capture_collision_model(stage, model)
    errors = {}
    fk = _fk_local(measured, collision["urdf"], collision["finger_relative"])
    for link_name in ("openarm_link%d" % i for i in range(8)):
        actual = collision["measured_link_world"].get(link_name)
        if actual is not None:
            expected = (collision["base_world"] @ fk[link_name])[:3, 3]
            errors[link_name] = float(np.linalg.norm(actual[:3, 3] - expected))
    print("URDF/USD FK position errors (m):", {key: round(value, 5) for key, value in errors.items()})
    if errors and max(errors.values()) > 0.03:
        raise RuntimeError("URDF FK disagrees with USD link frames; refusing to plan.")
    grip_position = float(robot.get_joint_positions(np.asarray([grip_index], dtype=int))[0])
    convex_pick_place_state.update({
        "robot": robot, "urdf_model": model, "joint_indices": indices,
        "gripper_index": grip_index, "gripper_command": grip_position,
        "command_q": measured.copy(), "command_velocity": np.zeros(7),
        "holding_cube": False, "finished": False,
        "diagnostic_rows": [], "diagnostic_elapsed": 0.0,
        "diagnostic_flush_rows": 0, "planned_tcp_paths": [],
        "actual_tcp_paths": {}, "replay_points": [], "replay_index": 0,
        "actual_tcp_sequence": [],
        "minimum_clearance": float("inf"), "minimum_clearance_pair": None,
        "min_clearance_by_obstacle": {}, "diagnostic_collision_model": None,
    })
    print("Per-frame CSV feedback log:", EXECUTION_CSV_PATH)
    convex_pick_place_state["cube_start_position"] = _world_position(stage, CUBE_PATH)
    convex_pick_place_state["cube_z_before_lift"] = None
    print("Convex-hull collision proxies: %d USD collision meshes across %d links" % (
        len(collision["hulls"]), len(set(item["link"] for item in collision["hulls"]))))
    print("RRT settings: %d iterations; edge sample %.3f rad; obstacle margin %.3f m" % (
        RRT_MAX_ITERATIONS, EDGE_SAMPLE_STEP_RAD, OBSTACLE_MARGIN_M))
    print("Self-collision: convex SAT on link pairs more than %d kinematic hops apart; "
          "reference-corridor penetration envelope." % SELF_COLLISION_EXCLUSION_HOPS)
    print("Initial arm joints (deg):", tuple(np.round(np.degrees(measured), 2)))
    print("Initial measured gripper position (m): %.4f" % grip_position)
    print("Task: pregrasp -> grasp -> lift -> place -> release -> retreat -> home")
    print("Moving obstacle paths:", EXTRA_DYNAMIC_OBSTACLE_PATHS or "none configured")
    _schedule_segment(PREGRASP_DEG, "pregrasp")


def _world_position(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        raise RuntimeError("Missing scene prim: " + path)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    p = cache.GetLocalToWorldTransform(prim).ExtractTranslation()
    return np.asarray([float(p[0]), float(p[1]), float(p[2])], dtype=float)


def _apply_targets(dt):
    from isaacsim.core.utils.types import ArticulationAction
    robot = convex_pick_place_state["robot"]
    grip_index = convex_pick_place_state["gripper_index"]
    if convex_pick_place_state["phase"] in ("close_gripper", "open_gripper"):
        goal = CLOSE_POSITION_M if convex_pick_place_state["phase"] == "close_gripper" else OPEN_POSITION_M
        rate = GRIPPER_CLOSE_RATE_M_S if goal < convex_pick_place_state["gripper_command"] else GRIPPER_OPEN_RATE_M_S
        convex_pick_place_state["gripper_command"] += float(np.clip(goal - convex_pick_place_state["gripper_command"], -rate * dt, rate * dt))
        convex_pick_place_state["phase_time"] += dt
    positions = np.concatenate((convex_pick_place_state["command_q"], [convex_pick_place_state["gripper_command"]]))
    indices = np.concatenate((convex_pick_place_state["joint_indices"], [grip_index]))
    robot.apply_action(ArticulationAction(joint_positions=positions, joint_indices=indices))


def _segment_finished(stage):
    name = convex_pick_place_state["segment_name"]
    if name == "pregrasp":
        _schedule_segment(LOWER_DEG, "grasp")
    elif name == "grasp":
        convex_pick_place_state["cube_z_before_lift"] = _world_position(stage, CUBE_PATH)[2]
        convex_pick_place_state["phase"] = "close_gripper"
        convex_pick_place_state["phase_time"] = 0.0
        convex_pick_place_state["stable_gripper_frames"] = 0
        convex_pick_place_state["gripper_log_elapsed"] = 0.0
        print("At grasp pose; closing gripper at limited target rate.")
    elif name == "lift":
        cube_z = _world_position(stage, CUBE_PATH)[2]
        lift = cube_z - convex_pick_place_state["cube_z_before_lift"]
        print("Cube lift verification (m): %.4f" % lift)
        if lift < MIN_CUBE_LIFT_M:
            raise RuntimeError("Grasp/lift verification failed; stopping before transfer.")
        convex_pick_place_state["holding_cube"] = True
        _schedule_segment(PLACE_DEG, "place")
    elif name == "place":
        convex_pick_place_state["phase"] = "place_settle"
        convex_pick_place_state["phase_time"] = 0.0
        convex_pick_place_state["place_cube_reference"] = _world_position(stage, CUBE_PATH)
        print("At place pose; waiting for motion to settle before release.")
    elif name == "retreat":
        _schedule_segment(HOME_DEG, "home")
    elif name == "home":
        _flush_diagnostics()
        _start_path_replay(stage)
        print("===== CONVEX COLLISION PICK/PLACE COMPLETE =====")
        print("Cube released; arm returned HOME.")


def _update(event):
    if not omni.timeline.get_timeline_interface().is_playing():
        return
    try:
        dt = max(1.0e-4, float(getattr(event, "dt", 1.0 / 60.0)))
        if convex_pick_place_state.get("phase") == "replay":
            _update_path_replay(dt)
            return
        if convex_pick_place_state.get("finished", True):
            return
        if convex_pick_place_state["phase"] == "wait_for_play":
            _preflight()
            return
        stage = omni.usd.get_context().get_stage()
        _record_frame(stage, dt)
        if convex_pick_place_state["phase"] == "planning":
            if convex_pick_place_state["plan_error"]:
                raise RuntimeError(convex_pick_place_state["plan_error"])
            if convex_pick_place_state["plan_result"] is None:
                _apply_targets(dt)
                return
            path, iterations = convex_pick_place_state["plan_result"]
            convex_pick_place_state["path"] = path
            convex_pick_place_state["path_index"] = 1 if len(path) > 1 else 0
            convex_pick_place_state["phase"] = "execute"
            convex_pick_place_state["elapsed"] = 0.0
            convex_pick_place_state["stable_frames"] = 0
            convex_pick_place_state["tracking_error_elapsed"] = 0.0
            planned_points = [_tcp_world_from_q(q, convex_pick_place_state["diagnostic_collision_model"])
                              for q in path]
            convex_pick_place_state["planned_tcp_paths"].append({
                "segment": convex_pick_place_state["segment_name"], "points": planned_points})
            print("Segment %s planned: %d waypoints, %d RRT iterations." % (
                convex_pick_place_state["segment_name"], len(path), iterations))

        if convex_pick_place_state["phase"] == "execute":
            convex_pick_place_state["elapsed"] += dt
            convex_pick_place_state["progress_log_elapsed"] += dt
            convex_pick_place_state["obstacle_check_elapsed"] += dt
            if convex_pick_place_state["elapsed"] > MAX_EXECUTION_SECONDS:
                actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(convex_pick_place_state["joint_indices"]), dtype=float)
                speed = np.asarray(convex_pick_place_state["robot"].get_joint_velocities(convex_pick_place_state["joint_indices"]), dtype=float)
                target = convex_pick_place_state["path"][-1]
                errors_deg = np.degrees(target - actual)
                raise RuntimeError(
                    "Segment execution timed out: %s; target error by joint (deg)=%s; "
                    "max speed=%.3f deg/s; waypoint=%d/%d" % (
                        convex_pick_place_state["segment_name"], tuple(np.round(errors_deg, 2)),
                        math.degrees(float(np.max(np.abs(speed)))), convex_pick_place_state["path_index"],
                        len(convex_pick_place_state["path"])))
            if convex_pick_place_state["obstacle_check_elapsed"] >= 0.20:
                convex_pick_place_state["obstacle_check_elapsed"] = 0.0
                live_obstacles = _capture_obstacles(
                    stage, include_cube=not convex_pick_place_state["holding_cube"],
                    grasp_contact=convex_pick_place_state["segment_name"] in ("grasp", "retreat"))
                if _obstacles_moved(convex_pick_place_state["obstacle_snapshot"], live_obstacles):
                    actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(convex_pick_place_state["joint_indices"]), dtype=float)
                    convex_pick_place_state["command_q"] = actual
                    convex_pick_place_state["command_velocity"] = np.zeros(7)
                    print("Obstacle moved during %s; holding and replanning from measured joints." %
                          convex_pick_place_state["segment_name"])
                    _schedule_segment(np.degrees(convex_pick_place_state["pending_goal"]), convex_pick_place_state["segment_name"])
                    _apply_targets(dt)
                    return
            if convex_pick_place_state["path_index"] < len(convex_pick_place_state["path"]):
                _command_toward_waypoint(dt)
            _apply_targets(dt)
            # Once the planner has issued the final target, persistent measured
            # error means the simulated robot is blocked or the model is wrong.
            # Hold the measured pose instead of driving into contact until the
            # much longer general execution timeout expires.
            if convex_pick_place_state["path_index"] >= len(convex_pick_place_state["path"]):
                actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(
                    convex_pick_place_state["joint_indices"]), dtype=float)
                target = convex_pick_place_state["path"][-1]
                endpoint_error = float(np.max(np.abs(target - actual)))
                if endpoint_error > TRACKING_ERROR_LIMIT_RAD:
                    convex_pick_place_state["tracking_error_elapsed"] += dt
                else:
                    convex_pick_place_state["tracking_error_elapsed"] = 0.0
                if convex_pick_place_state["tracking_error_elapsed"] >= TRACKING_ERROR_HOLD_SECONDS:
                    convex_pick_place_state["command_q"] = actual.copy()
                    convex_pick_place_state["command_velocity"] = np.zeros(7, dtype=float)
                    _apply_targets(dt)
                    raise RuntimeError(
                        "Tracking fault during %s: final target error %.2f deg stayed above %.1f deg "
                        "for %.1f s after the planned path ended. Arm commanded to hold measured pose. "
                        "Per-joint error (deg)=%s. The collision proxy may have missed physical contact; "
                        "do not retry this obstacle pose." % (
                            convex_pick_place_state["segment_name"], math.degrees(endpoint_error),
                            math.degrees(TRACKING_ERROR_LIMIT_RAD), TRACKING_ERROR_HOLD_SECONDS,
                            tuple(np.round(np.degrees(target - actual), 2))))
            if convex_pick_place_state["progress_log_elapsed"] >= 5.0:
                convex_pick_place_state["progress_log_elapsed"] = 0.0
                actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(convex_pick_place_state["joint_indices"]), dtype=float)
                target = convex_pick_place_state["path"][-1]
                print("Segment %s progress: %.1f s; commanded waypoint %d/%d; "
                      "final target error=%.2f deg; max joint speed=%.2f deg/s" % (
                          convex_pick_place_state["segment_name"], convex_pick_place_state["elapsed"], convex_pick_place_state["path_index"],
                          len(convex_pick_place_state["path"]), math.degrees(float(np.max(np.abs(target - actual)))),
                          math.degrees(float(np.max(np.abs(convex_pick_place_state["robot"].get_joint_velocities(
                              convex_pick_place_state["joint_indices"])))))))
            if convex_pick_place_state["path_index"] >= len(convex_pick_place_state["path"]):
                actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(convex_pick_place_state["joint_indices"]), dtype=float)
                speed = np.asarray(convex_pick_place_state["robot"].get_joint_velocities(convex_pick_place_state["joint_indices"]), dtype=float)
                settled = (np.max(np.abs(actual - convex_pick_place_state["path"][-1])) <= FINAL_ERROR_RAD and
                           np.max(np.abs(speed)) <= FINAL_SPEED_RAD_S)
                convex_pick_place_state["stable_frames"] = convex_pick_place_state["stable_frames"] + 1 if settled else 0
                if convex_pick_place_state["stable_frames"] >= FINAL_STABLE_FRAMES:
                    _segment_finished(stage)
        elif convex_pick_place_state["phase"] in ("close_gripper", "open_gripper"):
            _apply_targets(dt)
            grip_pos = float(convex_pick_place_state["robot"].get_joint_positions(
                np.asarray([convex_pick_place_state["gripper_index"]], dtype=int))[0])
            grip_vel = float(convex_pick_place_state["robot"].get_joint_velocities(
                np.asarray([convex_pick_place_state["gripper_index"]], dtype=int))[0])
            target = CLOSE_POSITION_M if convex_pick_place_state["phase"] == "close_gripper" else OPEN_POSITION_M
            # A cube between the fingers prevents the joint reaching its fully
            # closed target. Velocity settling ends the close phase; cube lift
            # immediately afterward is the actual grasp-success check.
            if convex_pick_place_state["phase"] == "close_gripper":
                settled = abs(grip_vel) < 0.01
            else:
                settled = abs(grip_pos - target) < 0.003 and abs(grip_vel) < 0.01
            convex_pick_place_state["stable_gripper_frames"] = convex_pick_place_state["stable_gripper_frames"] + 1 if settled else 0
            convex_pick_place_state["gripper_log_elapsed"] += dt
            if convex_pick_place_state["gripper_log_elapsed"] >= 1.0:
                convex_pick_place_state["gripper_log_elapsed"] = 0.0
                print("Gripper %s progress: commanded=%.4f m measured=%.4f m "
                      "velocity=%.4f m/s stable=%d/12" % (
                          "close" if convex_pick_place_state["phase"] == "close_gripper" else "open",
                          convex_pick_place_state["gripper_command"], grip_pos, grip_vel,
                          convex_pick_place_state["stable_gripper_frames"]))
            if convex_pick_place_state["phase_time"] > GRIPPER_PHASE_TIMEOUT_SECONDS:
                raise RuntimeError("Gripper %s failed to settle: measured=%.4f m velocity=%.4f m/s" % (
                    "close" if convex_pick_place_state["phase"] == "close_gripper" else "open", grip_pos, grip_vel))
            if convex_pick_place_state["phase_time"] >= GRIPPER_SETTLE_SECONDS and convex_pick_place_state["stable_gripper_frames"] >= 12:
                if convex_pick_place_state["phase"] == "close_gripper":
                    convex_pick_place_state["holding_cube"] = True
                    print("Gripper stopped at %.4f m; attempting lift to verify cube grasp." % grip_pos)
                    _schedule_segment(PREGRASP_DEG, "lift")
                else:
                    cube_pos = _world_position(stage, CUBE_PATH)
                    table = _capture_obstacles(stage, include_cube=False)[0]
                    on_table = (table["lower"][0] <= cube_pos[0] <= table["upper"][0] and
                                table["lower"][1] <= cube_pos[1] <= table["upper"][1] and
                                table["upper"][2] <= cube_pos[2] <= table["upper"][2] + 0.10)
                    drift = float(np.linalg.norm(cube_pos - convex_pick_place_state["place_cube_reference"]))
                    print("Place verification: on_table=%s drift=%.4f m position=%s" %
                          (on_table, drift, tuple(np.round(cube_pos, 4))))
                    if not on_table or drift > MAX_PLACE_DRIFT_M:
                        raise RuntimeError("Cube release verification failed; stopping before retreat.")
                    convex_pick_place_state["holding_cube"] = False
                    _schedule_segment(PREGRASP_DEG, "retreat")
        elif convex_pick_place_state["phase"] == "place_settle":
            _apply_targets(dt)
            convex_pick_place_state["phase_time"] += dt
            if convex_pick_place_state["phase_time"] >= PLACE_SETTLE_SECONDS:
                convex_pick_place_state["holding_cube"] = False
                convex_pick_place_state["phase"] = "open_gripper"
                convex_pick_place_state["phase_time"] = 0.0
                convex_pick_place_state["stable_gripper_frames"] = 0
                convex_pick_place_state["gripper_log_elapsed"] = 0.0
                print("Opening gripper to release cube.")
    except Exception as exc:
        # Best-effort stop at the current measured arm and gripper positions on
        # any runtime failure, including collision or tracking faults.
        try:
            if convex_pick_place_state.get("robot") is not None:
                actual = np.asarray(convex_pick_place_state["robot"].get_joint_positions(
                    convex_pick_place_state["joint_indices"]), dtype=float)
                convex_pick_place_state["command_q"] = actual.copy()
                convex_pick_place_state["command_velocity"] = np.zeros(7, dtype=float)
                if convex_pick_place_state.get("gripper_index") is not None:
                    convex_pick_place_state["gripper_command"] = float(
                        convex_pick_place_state["robot"].get_joint_positions(
                            np.asarray([convex_pick_place_state["gripper_index"]], dtype=int))[0])
                _apply_targets(max(1.0e-4, float(getattr(event, "dt", 1.0 / 60.0))))
        except Exception as hold_exc:
            print("Best-effort hold command failed: %s" % hold_exc)
        try:
            _flush_diagnostics()
            if convex_pick_place_state.get("minimum_clearance_pair") is not None:
                print("Partial-run minimum SAT clearance: %.4f m (%s vs %s)." % (
                    convex_pick_place_state["minimum_clearance"],
                    *convex_pick_place_state["minimum_clearance_pair"]))
        except Exception as log_exc:
            print("Feedback CSV flush failed: %s" % log_exc)
        convex_pick_place_state["finished"] = True
        convex_pick_place_state["phase"] = "failed"
        print("CONVEX COLLISION PICK/PLACE ERROR: %s" % exc)


app = omni.kit.app.get_app()
convex_pick_place_state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Convex_Collision_Pick_Place")
builtins._openarm_convex_pick_place_subscription = convex_pick_place_state["subscription"]
print("Convex collision pick/place script loaded. Press Play to plan and run the sequence.")
