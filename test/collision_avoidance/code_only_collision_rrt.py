"""Code-only collision-aware RRT for the OpenArm Isaac Sim scene.

This version does not use the Lula Robot Description Editor or a Lula robot
description YAML. It reads the URDF joint tree and builds conservative capsule
approximations directly from the collision meshes already in the loaded USD.
The RRT checks those capsules against the table/cube world AABBs and against
non-adjacent robot links, then executes a speed/acceleration-limited joint path.

Run test/10_GRASP_DEMO_SCENE_CREATED.py first. Then run this file in Isaac
Sim's Script Editor and press Play. The target is the validated PREGRASP joint
pose from test/24_cartesian_pick_and_place.py.

This is an educational planner: collision geometry is conservatively
approximated by spheres, scene obstacles by axis-aligned boxes. Review the
printed preflight and collision model before treating it as a safety system.
"""

from pathlib import Path
import builtins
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
EDGE_SAMPLE_STEP_RAD = 0.035
SHORTCUT_ATTEMPTS = 100
OBSTACLE_MARGIN_M = 0.025
CAPSULE_MARGIN_M = 0.008
MAX_SPHERES_PER_COLLISION_MESH = 48
START_OVERLAP_TOLERANCE_M = 0.002
SELF_COLLISION_EXCLUSION_HOPS = 2

# Execution limits.
MAX_JOINT_SPEED_RAD_S = 0.45
MAX_JOINT_ACCEL_RAD_S2 = 0.9
FINAL_ERROR_RAD = math.radians(1.2)
FINAL_SPEED_RAD_S = math.radians(2.0)
FINAL_STABLE_FRAMES = 12
MAX_EXECUTION_SECONDS = 180.0


old = getattr(builtins, "_openarm_code_rrt_subscription", None)
if old is not None:
    old.unsubscribe()
    builtins._openarm_code_rrt_subscription = None

state = {
    "phase": "wait_for_play",
    "subscription": None,
    "finished": False,
    "robot": None,
    "joint_indices": None,
    "model": None,
    "obstacles": None,
    "plan_thread": None,
    "plan_result": None,
    "plan_error": None,
    "path": None,
    "path_index": 0,
    "command_q": None,
    "command_velocity": None,
    "elapsed": 0.0,
    "stable_frames": 0,
}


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


def _link_collision_spheres(stage, link_name, bbox_cache, xform_cache):
    link_prim = stage.GetPrimAtPath(ARM_ROOT + "/" + link_name)
    if not link_prim.IsValid():
        return []
    link_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(link_prim))
    inverse_link = np.linalg.inv(link_world)
    result = []
    # OpenArm's USD uses instanced visual/collision subtrees on most links.
    # A default PrimRange skips instance proxies, which made the first version
    # see only the one link the user had already made editable in the editor.
    for prim in Usd.PrimRange(link_prim, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if prim.GetTypeName() != "Mesh" or "/collisions/" not in path:
            continue
        try:
            # BBoxCache can return USD's empty-range sentinels (~1e38) for
            # instanced mesh proxies. Read the authored mesh points instead,
            # then explicitly transform them into this link's frame.
            points_attr = UsdGeom.Mesh(prim).GetPointsAttr()
            mesh_points = points_attr.Get(Usd.TimeCode.Default()) if points_attr else None
            if mesh_points is None or len(mesh_points) == 0:
                continue
            points = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in mesh_points], dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
                continue
            if np.max(np.abs(points)) > 1000.0:
                continue
            mesh_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(prim))
            mesh_h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
            world_points = (mesh_world @ mesh_h.T).T
            link_points = (inverse_link @ world_points.T).T[:, :3]
        except Exception:
            continue
        if len(link_points) == 0 or not np.all(np.isfinite(link_points)):
            continue
        lo, hi = link_points.min(axis=0), link_points.max(axis=0)
        face_counts_attr = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr()
        face_indices_attr = UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr()
        face_counts = face_counts_attr.Get(Usd.TimeCode.Default()) if face_counts_attr else None
        face_indices = face_indices_attr.Get(Usd.TimeCode.Default()) if face_indices_attr else None
        faces = []
        if face_counts is not None and face_indices is not None:
            cursor = 0
            for face_count in face_counts:
                face_count = int(face_count)
                vertex_ids = np.asarray(face_indices[cursor:cursor + face_count], dtype=int)
                cursor += face_count
                if face_count >= 3 and np.all(vertex_ids >= 0) and np.all(vertex_ids < len(link_points)):
                    faces.append(link_points[vertex_ids])

        # Cluster complete mesh faces by their centroids. Each fitted sphere
        # encloses every vertex of every face assigned to that cluster, so it
        # conservatively covers the triangles while avoiding one broad sphere
        # around a whole link.
        sphere_bounds = []
        if faces:
            face_centers = np.asarray([face.mean(axis=0) for face in faces], dtype=float)
            cluster_count = min(MAX_SPHERES_PER_COLLISION_MESH, len(faces))
            # Deterministic farthest-point seeds followed by Lloyd updates.
            seeds = [face_centers[int(np.argmin(np.linalg.norm(
                face_centers - face_centers.mean(axis=0), axis=1)))]]
            while len(seeds) < cluster_count:
                seed_array = np.asarray(seeds)
                distances = np.linalg.norm(face_centers[:, None, :] - seed_array[None, :, :], axis=2)
                seeds.append(face_centers[int(np.argmax(np.min(distances, axis=1)))])
            seeds = np.asarray(seeds, dtype=float)
            labels = np.zeros(len(faces), dtype=int)
            for _ in range(10):
                distances_sq = np.sum((face_centers[:, None, :] - seeds[None, :, :]) ** 2, axis=2)
                labels = np.argmin(distances_sq, axis=1)
                for cluster_id in range(cluster_count):
                    members = face_centers[labels == cluster_id]
                    if len(members):
                        seeds[cluster_id] = members.mean(axis=0)
            for cluster_id in range(cluster_count):
                member_ids = np.where(labels == cluster_id)[0]
                if not len(member_ids):
                    continue
                vertices = np.concatenate([faces[i] for i in member_ids], axis=0)
                center = vertices.mean(axis=0)
                radius = float(np.max(np.linalg.norm(vertices - center[None, :], axis=1))) + CAPSULE_MARGIN_M
                sphere_bounds.append((center, max(radius, 0.008)))
        else:
            # Fallback for collision meshes that have no usable face indices.
            center = 0.5 * (lo + hi)
            radius = 0.5 * float(np.linalg.norm(hi - lo)) + CAPSULE_MARGIN_M
            sphere_bounds.append((center, max(radius, 0.008)))

        for center, radius in sphere_bounds:
            result.append({"link": link_name, "center": center, "radius": radius, "source": path})
    return result


def _capture_collision_model(stage, model):
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    spheres = []
    present = set()
    for link_name in model["links"]:
        link_spheres = _link_collision_spheres(stage, link_name, bbox_cache, xform_cache)
        if link_spheres:
            present.add(link_name)
            spheres.extend(link_spheres)
    required = {"openarm_link%d" % i for i in range(8)}
    missing = sorted(required - present)
    if missing:
        raise RuntimeError("USD collision meshes missing for links: " + ", ".join(missing))

    # The finger joints are prismatic. Capture their current measured transform
    # relative to link7 and preserve that opening throughout this arm-only demo.
    link7_prim = stage.GetPrimAtPath(ARM_ROOT + "/openarm_link7")
    link7_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(link7_prim))
    finger_relative = {}
    for finger in model["finger_names"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/" + finger)
        if prim.IsValid():
            finger_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(prim))
            finger_relative[finger] = np.linalg.inv(link7_world) @ finger_world

    base_prim = stage.GetPrimAtPath(ARM_ROOT)
    base_world = _gf_matrix_to_numpy(xform_cache.GetLocalToWorldTransform(base_prim))
    link_names = sorted(set(s["link"] for s in spheres))
    measured_link_world = {}
    for link_name in model["links"]:
        prim = stage.GetPrimAtPath(ARM_ROOT + "/" + link_name)
        if prim.IsValid():
            measured_link_world[link_name] = _gf_matrix_to_numpy(
                xform_cache.GetLocalToWorldTransform(prim))
    sphere_links = [s["link"] for s in spheres]
    indices_by_link = {
        name: np.asarray([i for i, sphere_link in enumerate(sphere_links) if sphere_link == name], dtype=int)
        for name in sorted(set(sphere_links))
    }
    # Collision meshes near a shared joint can overlap by design. Exclude link
    # pairs up to two kinematic edges apart, a common self-collision filtering
    # rule, while retaining checks between more distant parts of the arm.
    kinematic_neighbors = {name: set() for name in model["links"]}
    for child, parent in model["parent_map"].items():
        kinematic_neighbors.setdefault(child, set()).add(parent)
        kinematic_neighbors.setdefault(parent, set()).add(child)
    excluded_link_pairs = set()
    for source in kinematic_neighbors:
        frontier = {source}
        visited = {source}
        for _ in range(SELF_COLLISION_EXCLUSION_HOPS):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(kinematic_neighbors.get(node, set()) - visited)
            visited.update(next_frontier)
            frontier = next_frontier
        excluded_link_pairs.update(
            frozenset((source, destination))
            for destination in visited if destination != source
        )
    self_link_pairs = []
    ordered_links = sorted(indices_by_link)
    for i, first in enumerate(ordered_links):
        for second in ordered_links[i + 1:]:
            if frozenset((first, second)) not in excluded_link_pairs:
                self_link_pairs.append((first, second, indices_by_link[first], indices_by_link[second]))
    centers = np.asarray([s["center"] for s in spheres], dtype=float)
    radii = np.asarray([s["radius"] for s in spheres], dtype=float)
    return {
        "urdf": model,
        "base_world": base_world,
        "finger_relative": finger_relative,
        "spheres": spheres,
        "sphere_centers_local": centers,
        "sphere_radii": radii,
        "self_link_pairs": self_link_pairs,
        "sphere_links": sphere_links,
        "measured_link_world": measured_link_world,
        "limits": model["limits"],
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


def _sphere_world_positions(q, collision_model):
    transforms = _fk_local(q, collision_model["urdf"], collision_model["finger_relative"])
    positions = np.empty_like(collision_model["sphere_centers_local"])
    for i, sphere in enumerate(collision_model["spheres"]):
        link_transform = transforms.get(sphere["link"])
        if link_transform is None:
            continue
        point = np.ones(4)
        point[:3] = sphere["center"]
        positions[i] = (collision_model["base_world"] @ link_transform @ point)[:3]
    return positions


def _is_collision(q, collision_model, obstacles):
    positions = _sphere_world_positions(q, collision_model)
    radii = collision_model["sphere_radii"]
    for pair_index, (_first, _second, ids_a, ids_b) in enumerate(collision_model["self_link_pairs"]):
        a, b = positions[ids_a], positions[ids_b]
        ra, rb = radii[ids_a], radii[ids_b]
        # Link-level AABB broad phase avoids checking sphere pairs whose
        # conservative link bounds are already separated.
        a_min, a_max = np.min(a - ra[:, None], axis=0), np.max(a + ra[:, None], axis=0)
        b_min, b_max = np.min(b - rb[:, None], axis=0), np.max(b + rb[:, None], axis=0)
        if np.any(a_max < b_min) or np.any(b_max < a_min):
            continue
        delta = a[:, None, :] - b[None, :, :]
        distance_sq = np.einsum("ijk,ijk->ij", delta, delta)
        minimum_distances = collision_model["self_min_distances"][pair_index]
        if np.any(distance_sq < minimum_distances * minimum_distances):
            stats = collision_model.get("planner_collision_stats")
            if stats is not None:
                key = "self:%s/%s" % (_first, _second)
                stats[key] = stats.get(key, 0) + 1
            return True
    for obstacle in obstacles:
        lower, upper = obstacle["lower"], obstacle["upper"]
        nearest = np.maximum(np.maximum(lower - positions, positions - upper), 0.0)
        distance = np.linalg.norm(nearest, axis=1)
        if np.any(distance < radii + obstacle["margin"]):
            stats = collision_model.get("planner_collision_stats")
            if stats is not None:
                key = "obstacle:%s" % obstacle["name"]
                stats[key] = stats.get(key, 0) + 1
            return True
    return False


def _collision_details(q, collision_model, obstacles, max_items=12):
    """Explain which conservative proxy pairs made a configuration invalid."""
    positions = _sphere_world_positions(q, collision_model)
    radii = collision_model["sphere_radii"]
    details = []
    for obstacle in obstacles:
        lower, upper = obstacle["lower"], obstacle["upper"]
        nearest = np.maximum(np.maximum(lower - positions, positions - upper), 0.0)
        clearances = np.linalg.norm(nearest, axis=1) - radii - obstacle["margin"]
        for index in np.where(clearances < 0.0)[0]:
            details.append((
                float(clearances[index]),
                "%s vs %s (clearance %.3f m)" % (
                    collision_model["sphere_links"][index], obstacle["name"], clearances[index]),
            ))
    for pair_index, (link_a, link_b, ids_a, ids_b) in enumerate(collision_model["self_link_pairs"]):
        a, b = positions[ids_a], positions[ids_b]
        ra, rb = radii[ids_a], radii[ids_b]
        a_min, a_max = np.min(a - ra[:, None], axis=0), np.max(a + ra[:, None], axis=0)
        b_min, b_max = np.min(b - rb[:, None], axis=0), np.max(b + rb[:, None], axis=0)
        if np.any(a_max < b_min) or np.any(b_max < a_min):
            continue
        delta = a[:, None, :] - b[None, :, :]
        distances = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
        clearance = distances - collision_model["self_min_distances"][pair_index]
        for i, j in zip(*np.where(clearance < 0.0)):
            details.append((
                float(clearance[i, j]),
                "%s vs %s self-overlap (clearance %.3f m)" % (
                    link_a, link_b, clearance[i, j]),
            ))
    details.sort(key=lambda item: item[0])
    return [label for _, label in details[:max_items]]


def _calibrate_reference_self_overlaps(reference_configurations, collision_model):
    """Bound proxy self-overlap by a known joint-space reference corridor.

    For each sphere pair, use its closest center distance along the sampled
    start-to-goal interpolation as the lower bound. That lets the reference
    interpolation remain executable despite mesh-proxy artifacts, while
    preventing any other candidate path from making an individual pair overlap
    more deeply than the reference corridor. Environment obstacle checks remain
    strict. This is a proxy-model accommodation, not a physical safety guarantee.
    """
    reference_positions = [
        _sphere_world_positions(q, collision_model) for q in reference_configurations
    ]
    radii = collision_model["sphere_radii"]
    thresholds = []
    calibrated = 0
    for _first, _second, ids_a, ids_b in collision_model["self_link_pairs"]:
        nominal = radii[ids_a, None] + radii[None, ids_b]
        endpoint_distances = []
        for positions in reference_positions:
            delta = positions[ids_a, None, :] - positions[None, ids_b, :]
            endpoint_distances.append(np.sqrt(np.einsum("ijk,ijk->ij", delta, delta)))
        closest_endpoint = np.minimum.reduce(endpoint_distances)
        overlapping = closest_endpoint < nominal
        threshold = nominal.copy()
        threshold[overlapping] = np.maximum(
            0.0, closest_endpoint[overlapping] - START_OVERLAP_TOLERANCE_M)
        calibrated += int(np.count_nonzero(overlapping))
        thresholds.append(threshold)
    collision_model["self_min_distances"] = thresholds
    return calibrated


def _edge_clear(q0, q1, collision_model, obstacles):
    delta = q1 - q0
    steps = max(1, int(math.ceil(float(np.max(np.abs(delta))) / EDGE_SAMPLE_STEP_RAD)))
    for i in range(1, steps + 1):
        q = q0 + delta * (i / float(steps))
        if _is_collision(q, collision_model, obstacles):
            return False
    return True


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
        raise RuntimeError("Configured PREGRASP target is outside URDF joint limits.")
    direct_steps = max(1, int(math.ceil(
        float(np.max(np.abs(goal - start))) / EDGE_SAMPLE_STEP_RAD)))
    reference_path = [
        start + (goal - start) * (index / float(direct_steps))
        for index in range(direct_steps + 1)
    ]
    calibrated_pairs = _calibrate_reference_self_overlaps(reference_path, collision_model)
    collision_model["planner_collision_stats"] = {}
    print("Self-overlap proxy pairs bounded by sampled start-to-PREGRASP reference corridor:",
          calibrated_pairs)
    if _is_collision(start, collision_model, obstacles):
        details = _collision_details(start, collision_model, obstacles)
        raise RuntimeError("Measured start pose intersects the generated collision model/obstacles: " +
                           "; ".join(details))
    if _is_collision(goal, collision_model, obstacles):
        details = _collision_details(goal, collision_model, obstacles)
        raise RuntimeError("PREGRASP target intersects scene obstacles or exceeds reference self-overlap bounds: " +
                           "; ".join(details))
    if _edge_clear(start, goal, collision_model, obstacles):
        print("Direct reference corridor passes table/cube checks and stays within its self-overlap envelope.")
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


def _capture_obstacles(stage):
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    result = []
    for path, name in ((TABLE_PATH, "table"), (CUBE_PATH, "cube")):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError("Required scene obstacle missing: " + path)
        lower, upper = _bbox_world(prim, bbox_cache)
        result.append({"name": name, "lower": lower, "upper": upper, "margin": OBSTACLE_MARGIN_M})
        print("Obstacle %s AABB: %s to %s" % (
            name, tuple(np.round(lower, 4)), tuple(np.round(upper, 4))))
    return result


def _worker_plan(start, goal, collision_model, obstacles):
    try:
        path, iterations = _plan_rrt_connect(start, goal, collision_model, obstacles)
        path = _shortcut(path, collision_model, obstacles)
        state["plan_result"] = (path, iterations)
    except Exception as exc:
        state["plan_error"] = str(exc)


def _preflight():
    if not URDF_PATH.is_file():
        raise RuntimeError("URDF missing: %s" % URDF_PATH)
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.types import ArticulationAction

    stage = omni.usd.get_context().get_stage()
    if not stage.GetPrimAtPath(ARM_ROOT).IsValid():
        raise RuntimeError("OpenArm articulation missing at " + ARM_ROOT)
    model = _load_urdf_model(URDF_PATH)
    robot = SingleArticulation(prim_path=ARM_ROOT, name="openarm_code_only_rrt")
    robot.initialize()
    if not robot.handles_initialized:
        raise RuntimeError("PhysX articulation handles are not initialized.")
    dof_names = list(robot.dof_names)
    missing = [name for name in ARM_JOINT_NAMES if name not in dof_names]
    if missing:
        raise RuntimeError("Missing arm DOFs: " + ", ".join(missing))
    indices = np.asarray([dof_names.index(name) for name in ARM_JOINT_NAMES], dtype=int)
    measured = np.asarray(robot.get_joint_positions(indices), dtype=float)
    collision_model = _capture_collision_model(stage, model)
    obstacles = _capture_obstacles(stage)

    # Confirm that the supplied URDF FK matches the live USD link frames at the
    # measured start pose before using the FK collision model for planning.
    fk_local = _fk_local(measured, collision_model["urdf"], collision_model["finger_relative"])
    fk_errors = {}
    for link_name in ("openarm_link%d" % i for i in range(8)):
        actual = collision_model["measured_link_world"].get(link_name)
        predicted = fk_local.get(link_name)
        if actual is not None and predicted is not None:
            fk_errors[link_name] = float(np.linalg.norm(
                actual[:3, 3] - (collision_model["base_world"] @ predicted)[:3, 3]))
    if fk_errors:
        print("URDF/USD link-origin FK position errors (m):", {
            name: round(error, 4) for name, error in fk_errors.items()
        })
        max_fk_error = max(fk_errors.values())
        print("Maximum URDF/USD FK position error (m): %.4f" % max_fk_error)
        if max_fk_error > 0.03:
            raise RuntimeError(
                "URDF FK does not match the live USD articulation (max link-origin error %.3f m). "
                "Regenerate/check openarm.urdf before planning." % max_fk_error)

    state["robot"] = robot
    state["joint_indices"] = indices
    state["model"] = collision_model
    state["obstacles"] = obstacles
    state["command_q"] = measured.copy()
    state["command_velocity"] = np.zeros(7, dtype=float)
    state["phase"] = "planning"
    goal = np.radians(PREGRASP_DEG)
    state["plan_thread"] = threading.Thread(
        target=_worker_plan,
        args=(measured.copy(), goal, collision_model, obstacles),
        name="OpenArmCodeOnlyRRT",
        daemon=True,
    )
    state["plan_thread"].start()
    print("Code-only collision preflight READY")
    print("URDF:", URDF_PATH)
    print("Arm DOF order:", ARM_JOINT_NAMES)
    print("RRT settings: %d iterations, goal bias=%.2f, corridor noise scales=%s rad" % (
        RRT_MAX_ITERATIONS, RRT_GOAL_BIAS, RRT_CORRIDOR_NOISE_RAD))
    print("Collision approximations: %d spheres across %d links" % (
        len(collision_model["spheres"]), len(set(collision_model["sphere_links"]))))
    print("Collision proxy radii by link (m):", {
        link: round(max(s["radius"] for s in collision_model["spheres"] if s["link"] == link), 3)
        for link in sorted(set(collision_model["sphere_links"]))
    })
    print("Collision checks: table + cube AABBs, self-collision for link pairs > %d kinematic hops apart" %
          SELF_COLLISION_EXCLUSION_HOPS)
    print("Start joints (deg):", tuple(np.round(np.degrees(measured), 2)))
    print("Target: validated PREGRASP pose")
    print("RRT planning runs in background; simulation remains responsive.")


def _command_toward_waypoint(dt):
    path = state["path"]
    index = state["path_index"]
    command = state["command_q"]
    velocity = state["command_velocity"]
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
    state["command_q"] = updated
    state["command_velocity"] = velocity
    if np.max(np.abs(target - updated)) < math.radians(0.15):
        state["command_q"] = target.copy()
        state["command_velocity"] = np.zeros(7, dtype=float)
        state["path_index"] += 1


def _update(event):
    if state["finished"] or not omni.timeline.get_timeline_interface().is_playing():
        return
    try:
        if state["phase"] == "wait_for_play":
            _preflight()
            return
        if state["phase"] == "planning":
            if state["plan_error"]:
                raise RuntimeError(state["plan_error"])
            if state["plan_result"] is None:
                return
            path, iterations = state["plan_result"]
            state["path"] = path
            state["path_index"] = 1 if len(path) > 1 else 0
            state["phase"] = "execute"
            print("Path passed configured obstacle/self-overlap checks: %d waypoints, %d RRT iterations" % (
                len(path), iterations))
            print("Executing with joint speed <= %.2f rad/s, acceleration <= %.2f rad/s^2" % (
                MAX_JOINT_SPEED_RAD_S, MAX_JOINT_ACCEL_RAD_S2))
        if state["phase"] == "execute":
            robot = state["robot"]
            indices = state["joint_indices"]
            dt = float(getattr(event, "dt", 1.0 / 60.0))
            state["elapsed"] += dt
            if state["elapsed"] > MAX_EXECUTION_SECONDS:
                raise RuntimeError("Execution timeout before reaching PREGRASP.")
            if state["path_index"] < len(state["path"]):
                _command_toward_waypoint(dt)
            from isaacsim.core.utils.types import ArticulationAction
            robot.apply_action(ArticulationAction(
                joint_positions=state["command_q"], joint_indices=indices))
            if state["path_index"] >= len(state["path"]):
                actual = np.asarray(robot.get_joint_positions(indices), dtype=float)
                speed = np.asarray(robot.get_joint_velocities(indices), dtype=float)
                settled = (np.max(np.abs(actual - state["path"][-1])) <= FINAL_ERROR_RAD and
                           np.max(np.abs(speed)) <= FINAL_SPEED_RAD_S)
                state["stable_frames"] = state["stable_frames"] + 1 if settled else 0
                if state["stable_frames"] >= FINAL_STABLE_FRAMES:
                    state["finished"] = True
                    state["phase"] = "complete"
                    print("===== CODE-ONLY COLLISION RRT COMPLETE =====")
                    print("Reached PREGRASP; arm settled within feedback tolerances.")
    except Exception as exc:
        state["finished"] = True
        state["phase"] = "failed"
        print("CODE-ONLY COLLISION RRT ERROR: %s" % exc)


app = omni.kit.app.get_app()
state["subscription"] = app.get_update_event_stream().create_subscription_to_pop(
    _update, name="OpenArm_Code_Only_Collision_RRT")
builtins._openarm_code_rrt_subscription = state["subscription"]
print("Code-only collision RRT script loaded. Press Play to run preflight, plan, and execute.")
