import unittest
import numpy as np
from rover_envs.utils.obstacle_pairs import astar, build_pairs, geodesic_fields, grid_distances


class ObstaclePairTests(unittest.TestCase):
    def test_detour_and_disconnected_wall(self):
        free = np.ones((30, 30), dtype=bool)
        free[5:25, 15] = False
        route = astar(free, (15, 5), (15, 25), .25)
        self.assertIsNotNone(route)
        self.assertTrue(free[route[:, 0], route[:, 1]].all())
        self.assertGreater(len(route)-1, 20)
        free[:, 15] = False
        self.assertIsNone(astar(free, (15, 5), (15, 25), .25))

    def test_pairs_blocked_reachable_and_repeatable(self):
        h = np.zeros((200, 200)); rock = np.zeros_like(h, dtype=bool)
        rock[80:120, 96:104] = True
        starts = np.array([[x, y, 0.] for x in [18., 19., 20.] for y in np.linspace(19., 31., 25)])
        kwargs = dict(heights=h, rocks=rock, steep=np.zeros_like(rock), starts=starts,
                      min_x=0, min_y=0, resolution=.25, count=4)
        pairs, routes = build_pairs(**kwargs)
        self.assertTrue(np.array_equal(pairs, build_pairs(**kwargs)[0]))
        for (a, b), route in zip(pairs, routes):
            self.assertAlmostEqual(np.linalg.norm(a[:2]-b[:2]), 9.)
            line = a[:2] + np.linspace(.2, .8, 1000)[:, None]*(b[:2]-a[:2])
            pix = (line/.25).astype(int)
            self.assertTrue(rock[pix[:, 1], pix[:, 0]].any())
            rp = (route/.25).astype(int)
            self.assertFalse(rock[rp[:, 1], rp[:, 0]].any())
            self.assertLessEqual((len(route)-1)*.25, 27.01)
        kwargs['rocks'] = np.zeros_like(rock)
        with self.assertRaisesRegex(RuntimeError, 'no unconstrained fallback'):
            build_pairs(**kwargs)


    def test_grid_distances_octile_and_no_corner_cutting(self):
        free = np.ones((5, 5), dtype=bool)
        d = grid_distances(free, (0, 0), .25)
        self.assertAlmostEqual(d[0, 4], 1.0)
        self.assertAlmostEqual(d[4, 4], 4 * .25 * np.sqrt(2))
        free = np.ones((2, 2), dtype=bool); free[0, 1] = False
        self.assertAlmostEqual(grid_distances(free, (0, 0), 1.)[1, 1], 2.0)  # around, not diagonally through
        free[1, 0] = False
        self.assertTrue(np.isinf(grid_distances(free, (0, 0), 1.)[1, 1]))

    def test_geodesic_field_detours_around_wall_and_is_finite(self):
        free = np.ones((120, 120), dtype=bool)
        free[40:80, 60] = False  # wall 10 m long at x = 15 m
        goal = np.array([[17.6, 15.1, 0.]])  # just east of the wall's middle
        fields, origins = geodesic_fields(free, .25, 0., 0., goal, half_width=13.)
        field, origin = fields[0], origins[0]
        self.assertTrue(np.isfinite(field).all())
        def at(x, y):
            col, row = np.floor((np.array([x, y]) - origin) / .25).astype(int)
            return field[row, col]
        self.assertAlmostEqual(at(17.6, 15.1), 0.)
        # Open side: close to straight-line (8-connected grid overestimates by at most ~8%).
        self.assertLess(at(21.6, 15.1), 4. * 1.09)
        # Behind the wall: must go around a 5 m half-wall, far more than the 3.6 m straight line.
        self.assertGreater(at(14., 15.1), 9.)
        # Blocked wall cell: nearest reachable value plus the gap, still finite and > 0.
        self.assertGreater(at(15.1, 15.1), 0.)

    def test_pairs_unchanged_by_requesting_extra_validation_pairs(self):
        h = np.zeros((200, 200)); rock = np.zeros_like(h, dtype=bool)
        rock[80:120, 96:104] = True
        starts = np.array([[x, y, 0.] for x in [18., 19., 20.] for y in np.linspace(19., 31., 25)])
        kwargs = dict(heights=h, rocks=rock, steep=np.zeros_like(rock), starts=starts,
                      min_x=0, min_y=0, resolution=.25)
        self.assertTrue(np.array_equal(build_pairs(count=3, **kwargs)[0], build_pairs(count=5, **kwargs)[0][:3]))

    def test_x_range_keeps_start_and_goal_inside(self):
        h = np.zeros((200, 200)); rock = np.zeros_like(h, dtype=bool)
        rock[80:120, 96:104] = True
        starts = np.array([[x, y, 0.] for x in [18., 19., 20.] for y in np.linspace(19., 31., 25)])
        kwargs = dict(heights=h, rocks=rock, steep=np.zeros_like(rock), starts=starts,
                      min_x=0, min_y=0, resolution=.25)
        pairs, _ = build_pairs(count=3, x_range=(18.5, 28.5), **kwargs)
        self.assertTrue(np.all((pairs[:, :, 0] >= 18.5) & (pairs[:, :, 0] <= 28.5)))
        # Goals 9 m away cannot both clear the rock and stay left of x = 22 m.
        with self.assertRaisesRegex(RuntimeError, 'Only 0 of 1'):
            build_pairs(count=1, x_range=(0., 22.), **kwargs)


if __name__ == '__main__':
    unittest.main()
