"""Write a copy of a merged rock USD with low rocks removed and/or every rock scaled.

Rocks are found as connected pieces of the merged mesh. A rock's height is its top minus the
terrain height under its XY centre (a plane fitted to nearby terrain points).

--remove-below H   delete rocks whose height is <= H metres
--scale S          scale each remaining rock uniformly about the ground point under its centre,
                   so on planar ground the rock's contact stays on the ground

The cached PhysX collision mesh (physxCookedData) is dropped so PhysX rebuilds collisions from the
edited geometry; otherwise collisions would still use the original rocks.

Run inside the container (needs pxr):
    T=rover_envs/assets/terrains/mars/terrain1
    /isaac-sim/python.sh tools/edit_rocks.py --remove-below 0.25 \
        $T/rocks_merged.usd $T/terrain_only.usd $T/rocks_no_low.usd
"""
import argparse

import numpy as np
from pxr import Sdf, Usd, UsdGeom, Vt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def mesh_prims(stage):
    return [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]


def terrain_points(path):
    stage = Usd.Stage.Open(path)
    points = []
    for mesh in mesh_prims(stage):
        xform = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        p = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        points.append(p @ xform[:3, :3] + xform[3, :3])
    return np.concatenate(points)


def ground_heights(tree, terrain, centers, radius=0.6):
    """Height of a plane fitted to terrain points near each XY centre."""
    heights = np.empty(len(centers))
    for i, c in enumerate(centers):
        r = radius
        idx = tree.query_ball_point(c, r)
        while len(idx) < 6:
            r *= 2
            idx = tree.query_ball_point(c, r)
        p = terrain[idx]
        a = np.c_[p[:, 0] - c[0], p[:, 1] - c[1], np.ones(len(p))]
        heights[i] = np.linalg.lstsq(a, p[:, 2], rcond=None)[0][2]
    return heights


def per_corner_attributes(prim, corners):
    """Attributes with one value per face corner (normals, face-varying primvars)."""
    out = []
    for attr in prim.GetAttributes():
        value = attr.Get()
        if attr.GetName() != "faceVertexIndices" and hasattr(value, "__len__") and not isinstance(value, str) \
                and len(value) == corners:
            out.append(attr)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rocks")
    parser.add_argument("terrain")
    parser.add_argument("output")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--remove-below", type=float, default=None, metavar="H")
    args = parser.parse_args()

    terrain = terrain_points(args.terrain)
    tree = cKDTree(terrain[:, :2])

    Sdf.Layer.FindOrOpen(args.rocks).Export(args.output)
    stage = Usd.Stage.Open(args.output)
    for mesh in mesh_prims(stage):
        prim = mesh.GetPrim()
        xform = np.array(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
        if not np.allclose(xform, np.eye(4)):
            raise ValueError(f"{mesh.GetPath()} has a non-identity transform; not supported")
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        corner_attrs = per_corner_attributes(prim, len(indices))
        # Connect each face corner to the next one in the same face.
        ends = np.cumsum(counts) - 1
        starts = np.repeat(ends + 1 - counts, counts)
        nxt = np.arange(len(indices)) + 1
        nxt[ends] = starts[ends]
        n = len(points)
        graph = coo_matrix((np.ones(len(indices)), (indices, indices[nxt])), shape=(n, n))
        count, labels = connected_components(graph, directed=False)

        lo = np.full((count, 3), np.inf); hi = np.full((count, 3), -np.inf)
        np.minimum.at(lo, labels, points); np.maximum.at(hi, labels, points)
        centers = (lo[:, :2] + hi[:, :2]) / 2
        ground = ground_heights(tree, terrain, centers)
        height = hi[:, 2] - ground
        q = [10, 25, 50, 75, 90]
        print(f"{mesh.GetPath()}: {count} rocks, {n} points, {len(counts)} faces")
        print("  height above ground (m) p10/25/50/75/90:", np.round(np.percentile(height, q), 2))

        keep_rock = np.ones(count, bool) if args.remove_below is None else height > args.remove_below
        pivot = np.c_[centers, ground]
        points = pivot[labels] + args.scale * (points - pivot[labels])

        # Drop faces (and their per-corner data) of removed rocks, then unused points.
        keep_face = keep_rock[labels[indices[starts[ends]]]]
        keep_corner = np.repeat(keep_face, counts)
        used = np.zeros(n, bool); used[indices[keep_corner]] = True
        remap = np.cumsum(used) - 1
        for attr in corner_attrs:
            value = attr.Get()
            attr.Set(type(value).FromNumpy(np.asarray(value)[keep_corner]))
        new_points = points[used].astype(np.float32)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(new_points))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(counts[keep_face].astype(np.int32)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(remap[indices[keep_corner]].astype(np.int32)))
        mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([new_points.min(0), new_points.max(0)])))
        cooked = [a.GetName() for a in prim.GetAttributes() if a.GetName().startswith("physxCookedData")]
        for name in cooked:
            prim.RemoveProperty(name)

        new_height = args.scale * height[keep_rock]
        print(f"  kept {keep_rock.sum()} rocks, {used.sum()} points, {keep_face.sum()} faces; "
              f"dropped cached collision data {cooked}")
        print("  new height above ground (m) p10/25/50/75/90:", np.round(np.percentile(new_height, q), 2))
        print(f"  rocks <= 25 cm tall: before {np.mean(height <= .25):.1%}, after {np.mean(new_height <= .25):.1%}")
    stage.GetRootLayer().Save()
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
