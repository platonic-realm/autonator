"""Editable shapes: geometry, edits and snapping on synthetic images."""
import numpy as np
import pytest
from scipy import ndimage

from autonator import shapes


def circle(cy, cx, r, n=24, clockwise=False):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if clockwise:
        a = -a
    return np.stack([cy + r * np.sin(a), cx + r * np.cos(a)], 1).tolist()


def disk_image(cy=100, cx=100, r=50, size=200, inside=0.8, outside=0.1):
    yy, xx = np.mgrid[:size, :size]
    return np.where((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r, inside, outside).astype(np.float32)


def radii(points, cy=100, cx=100):
    P = np.asarray(points)
    return np.hypot(P[:, 0] - cy, P[:, 1] - cx)


@pytest.mark.parametrize("clockwise", [False, True])
def test_closed_normals_point_outward(clockwise):
    s = {"kind": "closed", "smooth": False, "points": circle(100, 100, 40, clockwise=clockwise)}
    C = shapes.resample(shapes.curve(s), True, 2.0)
    N = shapes.normals(C, True)
    out = np.sum((C - [100, 100]) * N, 1)
    assert (out > 0).mean() > 0.95


def test_spline_passes_through_points_and_raster_area():
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, 40, n=8)}
    C = shapes.curve(s, 1.0)
    for p in s["points"]:
        assert np.min(np.linalg.norm(C - p, axis=1)) < 1.0
    m = shapes.raster(s, (0, 0, 200, 200))
    assert abs(m.sum() - np.pi * 40 ** 2) / (np.pi * 40 ** 2) < 0.03


def test_open_shape_raster_is_a_band():
    s = {"kind": "open", "smooth": False, "width": 5, "points": [[50, 20], [50, 180]]}
    m = shapes.raster(s, (0, 0, 100, 200))
    assert 4 <= m[:, 100].sum() <= 6


def test_edit_points_move_delete_insert():
    P = [[0, 0], [1, 1], [2, 2], [3, 3]]
    out = shapes.edit_points(P, move={"1": [10, 10]}, delete=[2], insert_after={"3": [[4, 4]], "-1": [[-1, -1]]})
    assert out == [[-1, -1], [0, 0], [10, 10], [3, 3], [4, 4]]
    with pytest.raises(ValueError):
        shapes.edit_points(P, move={"9": [0, 0]})


def test_replace_section_wraps_on_closed_shapes():
    P = [[i, i] for i in range(6)]
    assert shapes.replace_section(P, 1, 2, [[9, 9]], True) == [[0, 0], [9, 9], [3, 3], [4, 4], [5, 5]]
    assert shapes.replace_section(P, 4, 1, [[9, 9]], True) == [[9, 9], [2, 2], [3, 3]]
    with pytest.raises(ValueError):
        shapes.replace_section(P, 4, 1, [[9, 9]], False)


@pytest.mark.parametrize("start_r", [35, 65])
def test_snap_to_edge_finds_the_disk_border(start_r):
    im = disk_image()
    im = ndimage.gaussian_filter(im, 1) + np.random.default_rng(0).normal(0, 0.03, im.shape).astype(np.float32)
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, start_r, n=12)}
    pts, info = shapes.snap(s, im, (0, 0), "edge", reach=25, sigma=2.0)
    r = radii(pts)
    assert abs(np.median(r) - 50) < 1.5 and r.std() < 1.5, (np.median(r), r.std(), info)


def test_snap_respects_inside_sign_and_section():
    # bright ring between r=40 and r=60 on dark: two edges; inside="dark" must pick the outer one (r=60)
    yy, xx = np.mgrid[:200, :200]
    rr = np.hypot(yy - 100, xx - 100)
    im = np.where((rr >= 40) & (rr <= 60), 0.8, 0.1).astype(np.float32)
    im = ndimage.gaussian_filter(im, 1)
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, 50, n=12)}
    pts, _ = shapes.snap(s, im, (0, 0), "edge", reach=15, inside="bright")  # brighter inside: the outer edge
    assert abs(np.median(radii(pts)) - 60) < 2
    pts, _ = shapes.snap(s, im, (0, 0), "edge", reach=15, inside="dark")  # darker inside: the inner edge
    assert abs(np.median(radii(pts)) - 40) < 2
    # only the section between points 0 and 3 moves; the opposite side stays at r=50
    pts, _ = shapes.snap(s, im, (0, 0), "edge", reach=15, inside="bright", section=(0, 3))
    P = np.asarray(pts)
    far = P[np.hypot(P[:, 0] - 100, P[:, 1] - 50) < 15]  # around the leftmost point (angle 180 deg)
    assert len(far) and abs(radii(far).mean() - 50) < 1.5


def test_snap_to_ridge_follows_a_line():
    im = np.zeros((120, 200), np.float32)
    im[60:63, :] = 1.0
    im = ndimage.gaussian_filter(im, 1)
    s = {"kind": "open", "smooth": False, "points": [[50, 10], [70, 100], [52, 190]]}
    pts, _ = shapes.snap(s, im, (0, 0), "ridge", reach=15, sigma=1.5)
    P = np.asarray(pts)
    assert P[0].tolist() == [50, 10] and P[-1].tolist() == [52, 190]  # the ends of an open line stay
    inner = P[(P[:, 1] > 30) & (P[:, 1] < 170)]  # beyond the taper from the fixed ends
    assert np.abs(inner[:, 0] - 61).max() < 2.5


def test_offset_closed_is_constant_distance():
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, 40, n=10)}
    out = shapes.offset_points(s, 10, 0)
    assert abs(np.median(radii(out)) - 50) < 1.0
    inn = shapes.offset_points(s, -10, 0)
    assert abs(np.median(radii(inn)) - 30) < 1.0


def test_push_moves_only_near_the_point():
    s = {"kind": "closed", "smooth": False, "points": circle(100, 100, 40, n=72)}
    out = np.asarray(shapes.push_points(s, [100, 140], 8, 15, 2.0))
    r = radii(out)
    near = np.hypot(out[:, 0] - 100, out[:, 1] - 148) < 4
    assert near.any() and r[near].max() > 46
    far = out[:, 1] < 100
    assert np.abs(r[far] - 40).max() < 1.0


def test_smooth_reduces_jitter_and_keeps_open_ends():
    rng = np.random.default_rng(1)
    x = np.linspace(0, 200, 101)
    P = np.stack([50 + rng.normal(0, 2, x.size), x], 1)
    s = {"kind": "open", "smooth": False, "points": P.tolist()}
    out = np.asarray(shapes.smooth_points(s, 6, 10))
    assert out[:, 0].std() < P[:, 0].std() / 2
    assert np.allclose(out[0], P[0]) and np.allclose(out[-1], P[-1])


def test_from_mask_outline():
    m = disk_image() > 0.5
    pts = shapes.from_mask(m, (10, 20))
    assert abs(np.median(radii(pts, 110, 120)) - 50) < 1.0


def test_storage_and_history(tmp_path):
    s = shapes.put(tmp_path, {"axis": None, "index": None, "kind": "closed", "smooth": True, "width": 3,
                              "note": "", "points": circle(50, 50, 20, n=6)})
    old = s["points"]
    s["points"] = circle(50, 50, 25, n=6)
    shapes.put(tmp_path, s, old_points=old)
    g = shapes.get(tmp_path, s["id"])
    assert g["history"][-1] == old
    shapes.delete(tmp_path, s["id"])
    with pytest.raises(ValueError):
        shapes.get(tmp_path, s["id"])


def test_corners_keep_the_spline_sharp():
    sq = [[50, 50, 1], [50, 150, 1], [150, 150, 1], [150, 50, 1]]
    s = {"kind": "closed", "smooth": True, "points": sq}
    C = shapes.curve(s, 1.0)
    # with all four points as corners the spline is the square itself: no overshoot outside it
    assert C[:, 0].min() > 49 and C[:, 0].max() < 151 and C[:, 1].min() > 49 and C[:, 1].max() < 151
    s2 = {"kind": "closed", "smooth": True, "points": [p[:2] for p in sq]}
    C2 = shapes.curve(s2, 1.0)
    assert C2[:, 0].min() < 45  # without corners it bulges


def test_section_snap_keeps_other_points_and_reports_numbers():
    im = ndimage.gaussian_filter(disk_image(), 1)
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, 60, n=12)}
    pts, info = shapes.snap(s, im, (0, 0), "edge", reach=20, sigma=2.0, section=(2, 5))
    a, b = info["section_now"]
    assert pts[:3] == [list(p) for p in s["points"][:3]]
    assert pts[b:] == [list(p) for p in s["points"][5:]]
    mid = np.asarray(pts[a + 1:b])
    r = radii(mid)
    assert len(mid) and abs(np.median(r) - 50) < 3  # the middle of the section reached the edge


def test_snap_keeps_corners_fixed():
    im = ndimage.gaussian_filter(disk_image(), 1)
    pts0 = circle(100, 100, 58, n=12)
    pts0[4] = [*pts0[4], 1.0]
    s = {"kind": "closed", "smooth": True, "points": pts0}
    pts, _ = shapes.snap(s, im, (0, 0), "edge", reach=15)
    corner = [p for p in pts if len(p) > 2 and p[2]]
    assert len(corner) == 1 and np.allclose(corner[0][:2], pts0[4][:2])


def test_smooth_keeps_corners():
    pts0 = circle(100, 100, 50, n=30)
    pts0[0] = [*pts0[0], 1.0]
    s = {"kind": "closed", "smooth": False, "points": pts0}
    out = shapes.smooth_points(s, 5, 10)
    corner = [p for p in out if len(p) > 2 and p[2]]
    assert len(corner) == 1 and np.allclose(corner[0][:2], pts0[0][:2])


# ---------------------------------------------------------------- corners as section names
def with_corners(points, ids):
    return [[*p[:2], 1.0] if i in ids else list(p[:2]) for i, p in enumerate(points)]


def corner_xy(points):
    return np.asarray([p[:2] for p in points if len(p) > 2 and p[2]])


def test_corner_section_wraps_and_validates():
    pts = with_corners(circle(100, 100, 50, n=12), {2, 6, 9})
    assert shapes.corner_section(pts, [0, 1], True) == (2, 6)
    assert shapes.corner_section(pts, [2, 3], True) == (9, 2)  # wraps: last corner to the first
    with pytest.raises(ValueError):
        shapes.corner_section(pts, [1, 4], True)  # 4 % 3 == 1: the same corner
    with pytest.raises(ValueError):
        shapes.corner_section(pts, [2, 3], False)
    with pytest.raises(ValueError):
        shapes.corner_section(circle(100, 100, 50), [0, 1], True)  # no corners


@pytest.mark.parametrize("corners,stop", [([2, 0], 2), ([2, 1], 6)])
def test_wrapped_corner_snap_keeps_corner_numbers(corners, stop):
    im = ndimage.gaussian_filter(disk_image(), 1)
    pts0 = with_corners(circle(100, 100, 58, n=12), {2, 6, 9})
    s = {"kind": "closed", "smooth": True, "points": pts0}
    sec = shapes.corner_section(pts0, corners, True)  # from corner 2 (point 9) round past point 0
    assert sec == (9, stop)
    pts, info = shapes.snap(s, im, (0, 0), "edge", reach=15, section=sec)
    assert np.allclose(corner_xy(pts), corner_xy(pts0))  # same corners, same order, exactly in place
    a, b = info["section_now"]
    assert np.allclose(pts[a][:2], pts0[9][:2]) and np.allclose(pts[b][:2], pts0[stop][:2])
    mid = np.asarray([p[:2] for p in pts[a + 1:] + pts[:b]])
    inner = mid[np.min(np.linalg.norm(mid[:, None] - corner_xy(pts0)[None], axis=2), 1) > 15]
    assert len(inner) and np.abs(radii(inner) - 50).max() < 3


def test_snap_sections_resolves_corners_after_each_snap():
    im = ndimage.gaussian_filter(disk_image(), 1)
    pts0 = with_corners(circle(100, 100, 58, n=12), {0, 4, 8})
    s = {"kind": "closed", "smooth": True, "points": pts0}
    secs = [{"corners": [0, 1], "feature": "edge", "reach": 15, "spacing": 5},
            {"corners": [1, 2], "feature": "edge", "reach": 15, "spacing": 5}]
    pts, infos = shapes.snap_sections(s, secs, lambda cur, reach, sigma, ch: (im, (0, 0)))
    assert len(infos) == 2 and not any(i.get("unchanged") for i in infos)
    assert np.allclose(corner_xy(pts), corner_xy(pts0))
    a, _ = shapes.corner_section(pts, [0, 1], True)
    _, b = shapes.corner_section(pts, [1, 2], True)
    P = np.asarray([p[:2] for p in pts[a:b + 1]])
    inner = P[np.min(np.linalg.norm(P[:, None] - corner_xy(pts0)[None], axis=2), 1) > 15]
    assert len(inner) > 4 and np.abs(radii(inner) - 50).max() < 3
    rest = np.asarray([p[:2] for p in pts[b + 1:]])  # the third stretch was not snapped
    assert np.abs(radii(rest) - 58).max() < 1.5
    with pytest.raises(ValueError):
        shapes.snap_sections(s, [{"corners": [0, 1], "feature": "edge"}], lambda *a: (im, (0, 0)))
    with pytest.raises(ValueError):  # corners and start/stop together are ambiguous
        shapes.snap_sections(s, [{"corners": [0, 1], "start": 0, "stop": 3, "feature": "edge", "reach": 5}],
                             lambda *a: (im, (0, 0)))
    assert "section_now" not in infos[0] and "section_now" in infos[1]  # only the last range is still valid


# ---------------------------------------------------------------- push / offset keep corners
def test_push_fades_to_zero_at_corners_and_keeps_them():
    pts0 = with_corners(circle(100, 100, 40, n=72), {0})  # corner at [100, 140]
    s = {"kind": "closed", "smooth": False, "points": pts0}
    a = np.deg2rad(25)
    out = shapes.push_points(s, [100 + 40 * np.sin(a), 100 + 40 * np.cos(a)], 8, 30, 0)
    cs = corner_xy(out)
    assert len(cs) == 1 and np.allclose(cs[0], [100, 140])
    assert np.allclose(out[0][:2], [100, 140])  # the first corner is still point 0
    assert radii(np.asarray([p[:2] for p in out])).max() > 45  # the push itself happened


def test_offset_keeps_corners_in_order():
    sq = [[50, 50, 1], [50, 150, 1], [150, 150, 1], [150, 50, 1]]
    s = {"kind": "closed", "smooth": False, "points": sq}
    for by in (-10, 10):
        out = shapes.offset_points(s, by, 0)
        cs = corner_xy(out)
        assert len(cs) == 4
        d = np.linalg.norm(cs - np.asarray(sq)[:, :2], axis=1)  # k-th new corner next to the k-th old one
        assert d.max() < 16, (by, cs)
    line = {"kind": "open", "smooth": False, "points": [[50, 20], [50, 100, 1], [90, 180]]}
    out = shapes.offset_points(line, 5, 0)
    assert len(corner_xy(out)) == 1


# ---------------------------------------------------------------- snap reporting
def test_snap_counts_weak_at_limit_once_and_refuses_a_missing_feature():
    # a faint outward ramp pulls every sample to the reach limit, where the feature is still weak (a strong edge
    # far away sets the scale)
    yy, xx = np.mgrid[:200, :200]
    rr = np.hypot(yy - 100, xx - 100)
    im = (0.02 * (rr / 100) ** 2 + np.where(rr > 90, 0.8, 0.0)).astype(np.float32)
    s = {"kind": "closed", "smooth": True, "points": circle(100, 100, 40, n=12)}
    pts, info = shapes.snap(s, im, (0, 0), "edge", reach=8)
    assert info["weak_samples"] + info["at_reach_limit"] > info["samples"]  # both at many samples
    assert info["flagged"] <= info["samples"]
    assert info.get("unchanged") and pts == [list(p) for p in s["points"]]


def test_tissue_edge_on_a_dim_specimen_with_grey_uneven_background():
    yy, xx = np.mgrid[:300, :300]
    bg = 0.25 + 0.06 * xx / 300  # grey, uneven
    im = np.where(np.hypot(yy - 150, xx - 150) <= 60, bg + 0.05, bg)  # dim tissue
    im = im + np.random.default_rng(0).normal(0, 0.01, im.shape)
    im[np.hypot(yy - 30, xx - 30) <= 12] = 1.0  # a bright speck dominates the global range
    s = {"kind": "closed", "smooth": True, "points": circle(150, 150, 48, n=12)}
    pts, info = shapes.snap(s, im.astype(np.float32), (0, 0), "tissue_edge", reach=20, sigma=2.0)
    assert not info.get("unchanged") and info["weak_samples"] < 0.2 * info["samples"], info
    r = radii(pts, 150, 150)
    assert abs(np.median(r) - 60) < 2.5 and r.std() < 2.5, (np.median(r), r.std())


# ---------------------------------------------------------------- band
def test_band_is_the_stretch_moved_inward():
    pts0 = with_corners(circle(100, 100, 50, n=24), {0, 12})
    s = {"kind": "closed", "smooth": True, "points": pts0}
    out = shapes.band_points(s, 0, 12, 10, spacing=5)
    P = np.asarray([p[:2] for p in out])
    assert np.abs(radii(P) - 40).max() < 1.5
    assert len(corner_xy(out)) == 2 and out[0][2] == 1.0 and out[-1][2] == 1.0
    assert (P[1:-1, 0] > 100).all()  # the stretch from angle 0 to 180 through 90 (rows down)


# ---------------------------------------------------------------- tools (server functions called directly)
@pytest.fixture
def server(tmp_path, configured):
    for name, im in (("a", ndimage.gaussian_filter(disk_image(), 1)), ("b", 1 - disk_image()),
                     ("c", disk_image(size=150))):
        np.save(tmp_path / f"{name}.npy", im.astype(np.float32))
        configured.create_task(name=name, image=str(tmp_path / f"{name}.npy"), axes="yx", pixel_size=[1.0, 1.0])
    return configured


def new_shape(app, task, points, **kw):
    app.shape_new(task=task, points=points, show=False, **kw)
    return max(shapes.load_all(app.get_task(task).root))


def test_tool_snap_and_replace_by_corners(server):
    sid = new_shape(server, "a", with_corners(circle(100, 100, 58, n=12), {0, 4, 8}))
    root = server.get_task("a").root
    server.shape_snap(task="a", shape=sid, feature="edge", reach=15, corners=[1, 2], show=False)
    pts = shapes.get(root, sid)["points"]
    assert len(corner_xy(pts)) == 3
    server.shape_snap_sections(task="a", shape=sid, show=False, sections=[
        {"corners": [0, 1], "feature": "edge", "reach": 15}, {"corners": [2, 0], "feature": "edge", "reach": 15}])
    pts = shapes.get(root, sid)["points"]
    P = np.asarray([p[:2] for p in pts])
    far = np.min(np.linalg.norm(P[:, None] - corner_xy(pts)[None], axis=2), 1) > 15
    assert np.abs(radii(P[far]) - 50).max() < 3
    server.shape_replace(task="a", shape=sid, corners=[0, 1], points=[[150, 150]], show=False)
    pts2 = shapes.get(root, sid)["points"]
    assert np.allclose(corner_xy(pts2), corner_xy(pts))
    a, b = shapes.corner_section(pts2, [0, 1], True)
    assert b == a + 2 and pts2[a + 1] == [150.0, 150.0]


def test_tool_band_distance_copy_and_compare_view(server):
    sid = new_shape(server, "a", with_corners(circle(100, 100, 50, n=24), {0, 6}))
    root = server.get_task("a").root
    server.shape_band(task="a", shape=sid, corners=[0, 1], width=10, show=False)
    bid = max(shapes.load_all(root))
    band = shapes.get(root, bid)
    assert band["kind"] == "open" and np.abs(radii(shapes.xy(band["points"])) - 40).max() < 1.5
    txt = server.shape_distance(task="a", shape=sid, other=bid, corners=[0, 1])
    assert "points 0..6" in txt and "median 10 px" in txt, txt
    server.shape_band(task="a", shape=sid, corners=[0, 1], width=10, as_new=False, show=False)
    pts = shapes.get(root, sid)["points"]
    a, b = shapes.corner_section(pts, [0, 1], True)
    assert np.abs(radii(shapes.xy(pts[a:b + 1])) - 40).max() < 1.5
    assert np.abs(radii(shapes.xy(pts[b + 1:])) - 50).max() < 0.5  # the rest stays
    out = server.shape_copy(task="a", shape=sid, to_task="b", show=False)
    cid = max(shapes.load_all(server.get_task("b").root))
    assert shapes.get(server.get_task("b").root, cid)["points"] == pts, out
    with pytest.raises(Exception, match="plane sizes differ"):
        server.shape_copy(task="a", shape=sid, to_task="c", show=False)
    view = server.shape_view(task="a", shape=sid, compare_task="b")
    assert len(view) == 2 and "left panel b" in view[0]
    with pytest.raises(Exception):
        server.shape_view(task="a", shape=sid, compare_task="c")
