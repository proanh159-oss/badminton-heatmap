import numpy as np
import court
from heatmap import Heatmap, select

H = court.homography([[400, 200], [880, 200], [1100, 700], [180, 700]])
got = court.to_court(H, [[400, 200], [1100, 700]])
assert np.allclose(got, [[0, 0], [court.W, court.L]], atol=1e-3)
assert court.to_court(H, []).shape == (0, 2)
pts = [(3, 10), (3, 2), (20, 10), (2, 11)]           # gần, xa, ngoài sân, người thừa
assert select(pts, "bottom", 1) == [(3.0, 10.0)]
assert len(select(pts, "both", 1)) == 2
hm = Heatmap()
hm.add([(3, 10)], 0.5)
hm.add([(-0.3, 13.8)], 0.1)
assert abs(hm.grid.sum() - 0.6) < 1e-6
assert hm.render("bottom").shape == (335, 305, 3)
from itertools import permutations
good = [[257, 253], [585, 253], [668, 525], [165, 525]]
assert all(court.order(list(p)) == good for p in permutations(good))
print("OK")
