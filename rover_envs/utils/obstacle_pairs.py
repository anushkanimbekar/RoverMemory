"""CPU-only start/goal validation on a conservative traversability grid."""
import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def astar(free, start, goal, resolution, max_length=30.0):
    """Four-connected grid route; no diagonal corner cutting. Coordinates are (row, col)."""
    if not free[start] or not free[goal]:
        return None
    queue = [(0., 0., start)]
    costs = {start: 0.}
    parents = {}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost != costs.get(cell):
            continue
        if cell == goal:
            path = [cell]
            while cell != start:
                cell = parents[cell]
                path.append(cell)
            return np.array(path[::-1])
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = cell[0] + dr, cell[1] + dc
            if not (0 <= nxt[0] < free.shape[0] and 0 <= nxt[1] < free.shape[1]) or not free[nxt]:
                continue
            new = cost + resolution
            estimate = resolution * math.hypot(nxt[0] - goal[0], nxt[1] - goal[1])
            if new + estimate > max_length or new >= costs.get(nxt, float('inf')):
                continue
            costs[nxt] = new
            parents[nxt] = cell
            heapq.heappush(queue, (new + estimate, new, nxt))
    return None


def planning_grid(heights, rocks, steep, resolution, clearance=0.8):
    """Conservative 0.25 m free-space grid; returns (free[row, col], grid resolution in m).

    Rocks are inflated by ``clearance``; steep and missing terrain are blocked. Maximum
    pooling over the coarse-cell diagonal keeps coarse cells blocked if any point they
    represent is near a hazard.
    """
    factor = max(1, round(.25 / resolution))
    grid_res = factor * resolution
    obstacle_distance = distance_transform_edt(~rocks.astype(bool)) * resolution
    blocked = (obstacle_distance <= clearance) | steep.astype(bool) | ~np.isfinite(heights)
    # Inflate by coarse-cell diagonal to include all points represented by a cell.
    pad = math.ceil(math.sqrt(2) * grid_res / resolution)
    blocked = maximum_filter(blocked, size=2 * pad + 1)
    return ~blocked[::factor, ::factor], grid_res


def grid_distances(free, source, resolution):
    """Shortest 8-connected path length (m) from ``source`` (row, col) to every cell.

    Diagonal moves may not cut blocked corners. Blocked or unreachable cells are inf.
    """
    rows, cols = free.shape
    ids = np.arange(rows * cols).reshape(rows, cols)
    edges = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), rows - max(0, dr)
        c0, c1 = max(0, -dc), cols - max(0, dc)
        ok = free[r0:r1, c0:c1] & free[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        if dr and dc:
            ok &= free[r0 + dr:r1 + dr, c0:c1] & free[r0:r1, c0 + dc:c1 + dc]
        a, b = ids[r0:r1, c0:c1][ok], ids[r0 + dr:r1 + dr, c0 + dc:c1 + dc][ok]
        edges.append((a, b, np.full(len(a), resolution * math.hypot(dr, dc))))
    a, b, w = (np.concatenate(x) for x in zip(*edges))
    graph = coo_matrix((w, (a, b)), shape=(rows * cols, rows * cols)).tocsr()
    return dijkstra(graph, directed=False, indices=ids[source]).reshape(rows, cols)


def geodesic_fields(free, grid_res, min_x, min_y, goals, half_width=13.0):
    """Per-goal path-around-obstacles distance maps in a square window centred on each goal.

    Cells that are blocked or unreachable take the value of the nearest reachable cell plus
    the straight-line distance to it, so the field stays finite wherever the rover can be.

    Returns:
        fields (P, W, W) float32 in metres, indexed [row (world y), col (world x)];
        origins (P, 2) world XY of each window's lower-left corner.
    """
    n = math.ceil(half_width / grid_res)
    width = 2 * n + 1
    fields = np.empty((len(goals), width, width), dtype=np.float32)
    origins = np.empty((len(goals), 2), dtype=np.float32)
    for i, goal in enumerate(np.asarray(goals, dtype=float)):
        col, row = np.floor((goal[:2] - (min_x, min_y)) / grid_res).astype(int)
        window = np.zeros((width, width), dtype=bool)
        rs, cs = slice(max(0, row - n), min(free.shape[0], row + n + 1)), slice(max(0, col - n), min(free.shape[1], col + n + 1))
        window[rs.start - (row - n):rs.stop - (row - n), cs.start - (col - n):cs.stop - (col - n)] = free[rs, cs]
        window[n, n] = True  # The goal itself is always a valid endpoint.
        distance = grid_distances(window, (n, n), grid_res)
        reachable = np.isfinite(distance)
        gap, (nr, nc) = distance_transform_edt(~reachable, sampling=grid_res, return_indices=True)
        fields[i] = distance[nr, nc] + gap
        origins[i] = (min_x + (col - n) * grid_res, min_y + (row - n) * grid_res)
    return fields, origins


def lookup_geodesic(fields, origins, resolution, xy, pair_ids):
    """Torch lookup of ``geodesic_fields`` output at world ``xy`` (N, 2) for pairs ``pair_ids`` (N,).

    Returns NaN where a point lies outside its pair's window.
    """
    import torch

    cell = torch.floor((xy - origins[pair_ids]) / resolution).long()
    col, row = cell[:, 0], cell[:, 1]
    width = fields.shape[1]
    inside = (row >= 0) & (row < width) & (col >= 0) & (col < width)
    value = fields[pair_ids, row.clamp(0, width - 1), col.clamp(0, width - 1)]
    return torch.where(inside, value, torch.full_like(value, float("nan")))


def build_pairs(heights, rocks, steep, starts, min_x, min_y, resolution,
                count=512, radius=9.0, clearance=0.8, seed=12345, x_range=None):
    """Select unique spawn locations with rock-blocked, reachable goals.

    Clearance is a circular XY approximation, not a full vehicle dynamics proof.
    Uses maximum pooling so coarse cells intersecting hazards remain blocked.
    ``x_range=(low, high)`` keeps only pairs whose start and goal world X both lie inside it.
    """
    inside = (lambda x: True) if x_range is None else (lambda x: x_range[0] <= x <= x_range[1])
    free, grid_res = planning_grid(heights, rocks, steep, resolution, clearance)
    rng = np.random.default_rng(seed)
    accepted, routes = [], []
    offset = np.array([min_x, min_y])
    def cell(xy):
        c = np.floor((xy - offset) / grid_res).astype(int)
        return int(c[1]), int(c[0])
    for index in rng.permutation(len(starts)):
        start = np.asarray(starts[index], dtype=float)
        sc = cell(start[:2])
        if not free[sc] or not inside(start[0]):
            continue
        for theta in rng.uniform(0, 2 * np.pi, 64):
            xy = start[:2] + radius * np.array([np.cos(theta), np.sin(theta)])
            gc = cell(xy)
            if not (0 <= gc[0] < free.shape[0] and 0 <= gc[1] < free.shape[1]) or not free[gc] or not inside(xy[0]):
                continue
            # Keep goal at least 7 m inside the map, like the original task.
            if np.any(xy - offset < 7) or np.any(xy - offset > np.array(heights.shape[::-1]) * resolution - 7):
                continue
            # Require actual rock on the middle 60% of the centerline, not merely a nearby rock.
            line = start[:2] + np.linspace(.2, .8, math.ceil(radius / resolution) + 1)[:, None] * (xy - start[:2])
            pixels = np.floor((line - offset) / resolution).astype(int)
            if not np.any(rocks[pixels[:, 1], pixels[:, 0]]):
                continue
            route = astar(free, sc, gc, grid_res, max_length=3 * radius)
            if route is None:
                continue
            world_route = offset + route[:, ::-1] * grid_res
            # The task terminates when goal distance exceeds radius + 3 metres.
            if np.max(np.linalg.norm(world_route - xy, axis=1)) > radius + 2.5:
                continue
            pixel = np.floor((xy - offset) / resolution).astype(int)
            goal = np.array([*xy, heights[pixel[1], pixel[0]]])
            accepted.append((start, goal))
            routes.append(world_route)
            break
        if len(accepted) >= count:
            break
    if len(accepted) < count:
        raise RuntimeError(f"Only {len(accepted)} of {count} obstacle pairs validated; no unconstrained fallback")
    return np.asarray(accepted), routes
