# OpenArm V18.0.4 - Read-only finger collision surface topology exporter
# Run in Isaac Sim 4.5.0 Script Editor with the OpenArm stage loaded.
# This script only reads USD geometry and writes files. It does not modify
# joint targets, drives, materials, collision settings, rigid bodies, or motion.

import os
import json
import numpy as np
import omni.usd
from pxr import Usd, UsdGeom, Gf

FINGER_MESHES = {
    "right": "/openarm/openarm_right_finger/collisions/openarm_right_finger_collision/mesh",
    "left": "/openarm/openarm_left_finger/collisions/openarm_left_finger_collision/mesh",
}

OUTPUT_DIRS = [os.path.expanduser("~"), "/tmp"]
BASE_NAME = "openarm_v19_finger_surface_source"


def _matrix_to_rows(matrix):
    return [[float(matrix[r][c]) for c in range(4)] for r in range(4)]


def _read_mesh(stage, mesh_path, xform_cache):
    prim = stage.GetPrimAtPath(mesh_path)
    if not prim.IsValid():
        raise RuntimeError("Missing collision mesh prim: " + mesh_path)
    if prim.GetTypeName() != "Mesh":
        raise RuntimeError("Expected UsdGeom.Mesh at: " + mesh_path)

    mesh = UsdGeom.Mesh(prim)
    points_value = mesh.GetPointsAttr().Get(Usd.TimeCode.Default())
    counts_value = mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.Default())
    indices_value = mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.Default())
    if points_value is None or counts_value is None or indices_value is None:
        raise RuntimeError("Mesh points or topology are unavailable: " + mesh_path)

    points_local = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in points_value], dtype=np.float64)
    face_counts = np.asarray([int(v) for v in counts_value], dtype=np.int32)
    face_indices = np.asarray([int(v) for v in indices_value], dtype=np.int64)
    if len(points_local) == 0 or len(face_counts) == 0 or len(face_indices) == 0:
        raise RuntimeError("Mesh is empty: " + mesh_path)
    if int(np.sum(face_counts)) != len(face_indices):
        raise RuntimeError("Topology count mismatch: " + mesh_path)
    if int(np.min(face_indices)) < 0 or int(np.max(face_indices)) >= len(points_local):
        raise RuntimeError("Face index is outside the vertex array: " + mesh_path)

    world_matrix = xform_cache.GetLocalToWorldTransform(prim)
    points_world = np.asarray([
        [float((world_matrix.Transform(Gf.Vec3d(*p.tolist())))[axis]) for axis in range(3)]
        for p in points_local
    ], dtype=np.float64)

    # Fan-triangulate polygon faces while preserving source face IDs.
    triangles = []
    triangle_face_ids = []
    cursor = 0
    for face_id, count in enumerate(face_counts.tolist()):
        ids = face_indices[cursor:cursor + count]
        cursor += count
        if count < 3:
            continue
        for k in range(1, count - 1):
            tri = (int(ids[0]), int(ids[k]), int(ids[k + 1]))
            triangles.append(tri)
            triangle_face_ids.append(face_id)

    triangles = np.asarray(triangles, dtype=np.int64)
    triangle_face_ids = np.asarray(triangle_face_ids, dtype=np.int64)
    tri_world = points_world[triangles]
    cross = np.cross(tri_world[:, 1] - tri_world[:, 0], tri_world[:, 2] - tri_world[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    valid = areas > 1.0e-12
    normals_world = np.zeros_like(cross)
    normals_world[valid] = cross[valid] / (2.0 * areas[valid, None])

    return {
        "points_local": points_local,
        "points_world": points_world,
        "face_counts": face_counts,
        "face_indices": face_indices,
        "triangles": triangles,
        "triangle_face_ids": triangle_face_ids,
        "triangle_normals_world_raw": normals_world,
        "triangle_areas_m2": areas,
        "world_matrix": _matrix_to_rows(world_matrix),
        "aabb_world_min": np.min(points_world, axis=0).tolist(),
        "aabb_world_max": np.max(points_world, axis=0).tolist(),
    }


def run_export():
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage is currently loaded.")

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    meshes = {}
    metadata = {
        "type": "V18.0.4_READ_ONLY_FINGER_COLLISION_SURFACE_TOPOLOGY",
        "source_stage": str(stage.GetRootLayer().identifier),
        "coordinate_note": "Both local-space and world-space vertices are included.",
        "topology_note": "Original polygon topology plus fan-triangulated faces and source face IDs are included.",
        "meshes": {},
        "export_paths": [],
        "read_only": True,
    }

    for label, mesh_path in FINGER_MESHES.items():
        data = _read_mesh(stage, mesh_path, xform_cache)
        meshes[label + "_points_local"] = data.pop("points_local")
        meshes[label + "_points_world"] = data.pop("points_world")
        meshes[label + "_face_counts"] = data.pop("face_counts")
        meshes[label + "_face_indices"] = data.pop("face_indices")
        meshes[label + "_triangles"] = data.pop("triangles")
        meshes[label + "_triangle_face_ids"] = data.pop("triangle_face_ids")
        meshes[label + "_triangle_normals_world_raw"] = data.pop("triangle_normals_world_raw")
        meshes[label + "_triangle_areas_m2"] = data.pop("triangle_areas_m2")
        metadata["meshes"][label] = {"path": mesh_path, **data}
        print("[V18.0.4] %s mesh: vertices=%d polygons=%d triangles=%d" % (
            label, len(meshes[label + "_points_local"]),
            len(meshes[label + "_face_counts"]), len(meshes[label + "_triangles"])))
        print("[V18.0.4] %s world AABB min=%s max=%s" % (
            label, tuple(np.round(metadata["meshes"][label]["aabb_world_min"], 6)),
            tuple(np.round(metadata["meshes"][label]["aabb_world_max"], 6))))

    errors = []
    for directory in OUTPUT_DIRS:
        try:
            os.makedirs(directory, exist_ok=True)
            npz_path = os.path.join(directory, BASE_NAME + ".npz")
            json_path = os.path.join(directory, BASE_NAME + ".json")
            np.savez_compressed(npz_path, **meshes)
            metadata["export_paths"].append({"npz": npz_path, "json": json_path})
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            print("[V18.0.4] Exported mesh arrays:", npz_path)
            print("[V18.0.4] Exported metadata:", json_path)
        except Exception as exc:
            errors.append({"directory": directory, "error": "%s: %s" % (type(exc).__name__, str(exc))})

    print("[V18.0.4] Export errors:", errors)
    if not metadata["export_paths"]:
        raise RuntimeError("No output files were written. Errors: %s" % errors)
    print("[V18.0.4] READ-ONLY EXPORT COMPLETE. No USD or physics settings were changed.")


run_export()
