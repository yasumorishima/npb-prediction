"""The map (OpenStreetMap) around the 12 home ballparks of NPB: one small extract each, into osm/."""
import json, math, os, time, urllib.request
P = {"koshien": (34.72130, 135.36165), "jingu": (35.67450, 139.71700), "yokohama": (35.44345, 139.64010), "tokyo": (35.70560, 139.75190), "nagoya": (35.18595, 136.94745), "mazda": (34.39200, 132.48470),
     "paypay": (33.59535, 130.36215), "escon": (42.98960, 141.54930), "zozo": (35.64515, 140.03105), "rakuten": (38.25610, 140.90250), "belluna": (35.76855, 139.42050), "kyocera": (34.66930, 135.47610)}
if __name__ == "__main__":
    os.makedirs("osm", exist_ok=True)
    for k, (la, lo) in P.items():
        a = 650 / 111320; b = a / math.cos(math.radians(la))
        u = f"https://api.openstreetmap.org/api/0.6/map.json?bbox={lo-b:.5f},{la-a:.5f},{lo+b:.5f},{la+a:.5f}"
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "ballpark-shapes/1.0"}), timeout=90))
        d["c"] = [la, lo, 650]; json.dump(d, open(f"osm/{k}.json", "w")); print(k, len(d["elements"])); time.sleep(1)
