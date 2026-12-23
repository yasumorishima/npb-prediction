"""Makes site/parks/<ballpark>.json of the 12 home ballparks of NPB (feet, plate at 0/0, y to centre field; same format as in mlb-win-probability).
python build.py [ballpark ...]   needs osm/ (fetch.py), shapely, scipy, numpy."""
import json, math, os, re, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union
from looks import P
FT, RAD, ALL = 0.3048, math.pi / 180, range(-180, 181)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "site", "parks")
ANCHOR = [-45, -22.5, 0, 22.5, 45]
LEVELS = {"house": 7, "detached": 7, "residential": 8, "garage": 4, "shed": 3, "apartments": 24, "hotel": 40, "office": 30, "commercial": 14, "retail": 9, "school": 13, "hospital": 28, "university": 18, "warehouse": 12, "roof": 6, "kiosk": 3, "temple": 12, "shrine": 9, "train_station": 10}
class Map:
    def __init__(s, k):
        d = json.load(open(f"osm/{k}.json")); s.c = d["c"]; la, lo, _ = s.c
        kx, ky = 111412.84 * math.cos(la * RAD) - 93.5 * math.cos(3 * la * RAD), 111132.95 - 559.85 * math.cos(2 * la * RAD)
        s.n = {e["id"]: ((e["lon"] - lo) * kx, (e["lat"] - la) * ky) for e in d["elements"] if e["type"] == "node"}
        s.w = {e["id"]: e for e in d["elements"] if e["type"] == "way"}; s.r = {e["id"]: e for e in d["elements"] if e["type"] == "relation"}
    def line(s, w): return [s.n[x] for x in w["nodes"] if x in s.n]
    def poly(s, e):
        if e["type"] == "way":
            p = s.line(e); return Polygon(p).buffer(0) if len(p) > 3 and e["nodes"][0] == e["nodes"][-1] else None
        L = {"outer": [], "inner": []}
        for m in e["members"]:
            if m["type"] == "way" and m["ref"] in s.w and len(s.line(s.w[m["ref"]])) > 1: L["inner" if m["role"] == "inner" else "outer"].append(LineString(s.line(s.w[m["ref"]])))
        A = {k: unary_union(list(polygonize(linemerge(v) if len(v) > 1 else v[0]))) if v else Polygon() for k, v in L.items()}
        return None if A["outer"].is_empty else A["outer"].difference(A["inner"])
def polar(poly, far=True):
    out = []
    for a in ALL:
        x = LineString([(0, 0), (2500 * math.sin(a * RAD), 2500 * math.cos(a * RAD))]).intersection(poly.boundary)
        r = [math.hypot(*c) for g in ([] if x.is_empty else getattr(x, "geoms", [x])) for c in g.coords]; out.append((max if far else min)(r) if r else 0)
    return out
def curve(v):  # a smooth fence through the published distances
    o = []
    for a in range(-45, 46):
        i = min(3, int((a + 45) / 22.5)); u = (a + 45) / 22.5 - i; o.append(v[i] + (v[i + 1] - v[i]) * (1 - math.cos(math.pi * u)) / 2)
    return o
def usual(f):  # foul ground where the map has none
    pts = [(f[a + 45] * math.sin(a * RAD), f[a + 45] * math.cos(a * RAD)) for a in range(-45, 46)]
    side = lambda e, s: [(s * e * .7071, e * .7071), (s * (e * .55 + 22), e * .55 - 18), (s * 95, 45), (s * 50, -22), (s * 22, -52)]
    return pts + side(f[90], 1) + side(f[0], -1)[::-1]
def lay(ring, X):  # the usual outline laid on the mapped pitch -> where the plate is, which way centre field is, median gap in metres
    c = LineString(list(X) + [X[0]]); A = np.array([c.interpolate(t).coords[0] for t in np.arange(0, c.length, 3)]); b = ring.exterior; tree = cKDTree([b.interpolate(t).coords[0] for t in np.arange(0, b.length, 1)])
    T = lambda v, X: np.c_[X[:, 0] * math.cos(v[2]) + X[:, 1] * math.sin(v[2]) + v[0], -X[:, 0] * math.sin(v[2]) + X[:, 1] * math.cos(v[2]) + v[1]]
    best, c0, cen = None, np.array(ring.centroid.coords[0]), np.array(Polygon(X).centroid.coords[0])
    for a in range(0, 360, 15):
        g = lambda v: tree.query(T(v, A))[0]; s = least_squares(g, [*(c0 - T([0, 0, a * RAD], cen[None])[0]), a * RAD], loss="soft_l1"); r = float(np.median(g(s.x)))
        if best is None or r < best[3]: best = (s.x[0], s.x[1], math.degrees(s.x[2]) % 360, r)
    return best
def height(t):
    m = re.match(r"[\d.]+", t.get("height", "") or t.get("building:height", ""))
    if m: return float(m.group())
    m = re.match(r"[\d.]+", t.get("building:levels", "")); return float(m.group()) * 3.4 + 1.5 if m else LEVELS.get(t.get("building"), 10)
def ring_of(g, tol): g = g.simplify(tol); c = list(g.exterior.coords)[:-1]; c = c if g.exterior.is_ccw else c[::-1]; return [round(v) for p in c for v in p]
def park(k):
    q, o = P[k], Map(k); L = q["look"]; near = q.get("near", {})
    v = [None if x is None else x / FT for x in q["m"]]; guess = [x or v[2] - 12 for x in v]; ring = None
    if q.get("pitch"):
        kind, i = q["pitch"]; p = o.poly((o.w if kind == "way" else o.r)[i]); G = list(getattr(p, "geoms", [p]))
        ring = Polygon(max((h for g in G for h in g.interiors), key=lambda h: Polygon(h).area)) if kind == "hole" else max(G, key=lambda g: g.area)
    fit = None; plate = q.get("plate")
    if not plate and ring is not None: fit = lay(ring, np.array(usual(curve(guess))) * FT); plate = fit[:3]
    if not plate: st = max((g for e in [*o.w.values(), *o.r.values()] if e.get("tags", {}).get("leisure") == "stadium" for g in [o.poly(e)] if g is not None and g.distance(Point(0, 0)) < 90 and 20000 < g.area < 60000), key=lambda g: g.area).centroid; plate = [st.x, st.y - 47, 0]
    x0, y0, az = plate; c, s = math.cos(az * RAD), math.sin(az * RAD); T = lambda g: affine_transform(g, [c / FT, -s / FT, s / FT, c / FT, (-x0 * c + y0 * s) / FT, (-x0 * s - y0 * c) / FT])
    fair = curve(guess); d = None; gap = None
    if ring is not None:
        r = polar(T(ring)); d = [max(x, 46) for x in r]; fair = d[135:226]; gap = [None if v[j] is None else round((fair[round(a) + 45] - v[j]) * FT, 1) for j, a in enumerate(ANCHOR)]
        A = [(a, v[j] - fair[round(a) + 45]) for j, a in enumerate(ANCHOR) if v[j]]
        fair = [x + float(np.interp(a, *zip(*A))) for a, x in zip(range(-45, 46), fair)]
        # the foul side meets the corrected poles
        for a, z in ((-45, -1), (45, 1)):
            e = fair[a + 45] - d[a + 180]
            for j in range(1, 25): d[a + z * j + 180] = max(40, d[a + z * j + 180] + e * (1 - j / 25))
    else: d = polar(Polygon(usual(fair)).buffer(0))
    if L.get("smooth"): fair = [sum(fair[min(90, max(0, i + j))] for j in range(-3, 4)) / 7 for i in range(91)]
    d[135:226] = fair
    field = Polygon([(d[i] * math.sin(a * RAD), d[i] * math.cos(a * RAD)) for i, a in enumerate(ALL)][:-1]).buffer(0)
    st, city = [], []
    for e in [*o.w.values(), *o.r.values()]:
        t = e.get("tags", {})
        if not (("building" in t and t["building"] != "no") or t.get("leisure") == "stadium"): continue
        try: g = o.poly(e)
        except Exception: continue
        if g is None or g.is_empty: continue
        g = max(getattr(T(g), "geoms", [T(g)]), key=lambda z: z.area); nm = t.get("name", "")
        if (t.get("building") in ("stadium", "grandstand") or t.get("leisure") == "stadium") and g.distance(field) < 120 and g.area < 60000 / FT ** 2 or (g.distance(field) < 22 and g.area > 9000): st.append(g); continue
        if g.distance(field) < 60 or "building" not in t: continue
        z = next((near[w] for w in near if w in nm), None); city.append((g, (z[1] if z else height(t)) / FT, z[0] if z else 0))
    foot = unary_union([x.buffer(6) for x in st] + [field]).buffer(-6) if st else field; r = polar(foot); bowl = [max(sorted(r[max(0, i - 3):i + 4])[len(r[max(0, i - 3):i + 4]) // 2], d[i]) for i in range(361)]
    bowl = [max(sum(bowl[(i + j) % 360] for j in range(-6, 7)) / 13, d[i]) for i in range(361)]
    if q.get("round"):  # a dome is a circle: the area of the building tells its size
        S = max(st, key=lambda g: g.area); m = S.centroid; bowl = [max(x, d[i] + 40) for i, x in enumerate(polar(Point(m.x, m.y).buffer(math.sqrt(S.area / math.pi), 64)))]
    B = []
    if (L.get("roof") or {}).get("k") not in ("dome", "air"):
        for g, h, col in city:
            m = g.centroid; r = math.hypot(m.x, m.y); a = math.degrees(math.atan2(m.x, m.y))
            if g.area < 700 or (foot.intersection(g).area > .4 * g.area and not col) or r > 2300 or (abs(a) > 105 and h < 95) or h < 16: continue
            B.append((h * math.sqrt(g.area) / (r + 200) * (2 if col else 1) * (1.6 if abs(a) < 60 else 1), g, h, col))
        B = sorted(B, key=lambda z: -z[0])[:240]
    res = dict(id=k, n=q["n"], ja=q["ja"], team=q["team"], turf=q.get("turf", 0), b=[[round(h), col, *ring_of(g, 4 if h < 60 else 2.5)] for _, g, h, col in B], az=round(az) % 360, mast=[])
    if q.get("approx") or not (fit or q.get("plate")): res["approx"] = 1
    if L.get("water"):
        a, rr = L["water"]; pt = Point(rr * math.sin(a * RAD), rr * math.cos(a * RAD)); m = o.c[2]; bb = box(-m, -m, m, m); w = []
        ls = [o.line(o.w[x["ref"]]) for e in o.r.values() if e.get("tags", {}).get("natural") in ("water", "bay") for x in e["members"] if x["type"] == "way" and x["ref"] in o.w] + [o.line(e) for e in o.w.values() if e.get("tags", {}).get("natural") in ("coastline", "water")]
        for g in polygonize(unary_union([LineString(l).intersection(bb.buffer(1)) for l in ls if len(l) > 1] + [bb.exterior])):
            if T(g).buffer(8).contains(pt): w.append(ring_of(T(g), 8))
        assert w, f"{k}: no water at {a} degrees"; res["w"] = w
    hh = q["h"] if isinstance(q["h"], list) else [q["h"]] * 5
    res["d"] = [round(x, 1) for x in d]; res["h"] = [round(hh[min(range(5), key=lambda j: abs(ANCHOR[j] - a))] / FT, 1) for a in range(-45, 46)]
    res["g"] = [round(max(20, x - 15), 1) for x in d]; res["o"] = [round(x) for x in bowl]; res["look"] = {a: b for a, b in L.items() if a not in ("water", "smooth")}
    print(k, "plate", [round(x, 1) for x in plate], "median gap m", fit and round(fit[3], 2), "map minus published m", gap, "bowl", [round(bowl[a + 180] - d[a + 180]) for a in (-40, 0, 40, 90, 180, -90)], "buildings", len(B))
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, f"{k}.json"), "w"), separators=(",", ":"), ensure_ascii=False)
if __name__ == "__main__":
    for k in sys.argv[1:] or P: park(k)
