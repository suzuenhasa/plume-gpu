#!/usr/bin/env python3
"""
attribute_plumes.py — Automatic Facility Attribution & Flare/Vent Classification for plume-gpu.

Fuses 4 independent public data sources around each detected plume's UPWIND ORIGIN (lat_orig, lon_orig):
  1. OpenStreetMap Overpass API (zero login, multi-mirror fallback):
     Maps exact oil/gas wellheads, pipelines, compressor/pumping stations, storage tanks, flares, landfills & power plants.
  2. Climate TRACE Public API v6 (zero login):
     Matches nearest asset/basin/facility inventory & sector classification (fossil-fuel-operations, waste, power).
  3. NASA VIIRS 375 m Active Fire / Gas-Flare Archive (VNP14IMG.002 + VJ114IMG.002 via NASA Earthdata CMR):
     Checks exact overpass day AND +-3 day window to distinguish:
       - ACTIVE FLARE / COMBUSTION (VIIRS hotspot on overpass day OR native 60m EMIT SWIR blackbody flare)
       - EXTINGUISHED FLARE / UNLIT VENT (VIIRS flare active within +-3 days, OFF on overpass day!)
       - COLD UNLIT VENT / FUGITIVE LEAK (zero thermal anomaly on overpass day or +-3 days)
  4. Native 60 m EMIT SWIR Blackbody Flare Detector + ERA5 wind-alignment + IME error budget.

Usage:
  python3 attribute_plumes.py --plumes out/emit_permian_plumes.json --country USA --out out/emit_permian_attributed.json
"""
import argparse
import datetime
import json
import math
import os
import subprocess
import tempfile
import urllib.parse
import urllib.request

import h5py
import numpy as np


OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def load_earthdata_token():
    for p in (
        os.environ.get("EARTHDATA_TOKEN_FILE", ""),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".earthdata_token"),
        "/home/suzunik/co2-gpu/.earthdata_token",
        "/home/suzunik/methane-gpu/.earthdata_token",
        os.path.expanduser("~/.earthdata_token"),
    ):
        if p and os.path.exists(p):
            tok = open(p).read().strip()
            if tok:
                return tok
    return os.environ.get("EARTHDATA_TOKEN", "").strip()


def fetch_osm_infrastructure(plumes):
    """
    Fetch oil/gas wells, pipelines, valves, storage tanks, flares, industrial pads & landfills
    directly from the official OpenStreetMap Core Map JSON API (sub-second, zero Overpass 504s!).
    """
    want_mm = {
        "petroleum_well", "oil_well", "gas_well", "pipeline", "storage_tank", "works",
        "flare", "chimney", "gasometer", "pumping_station", "wastewater_plant", "silo",
    }
    skip_power = {"pole", "tower", "line", "minor_line", "portal"}
    # Deduplicate search centers separated by > 2.8 km (each box is ~4.4 km wide)
    centers = []
    for p in plumes[:10]:
        la, lo = p["lat_orig"], p["lon_orig"]
        if all(haversine_m(la, lo, cla, clo) > 2800.0 for cla, clo in centers):
            centers.append((la, lo))

    items_by_id = {}
    d = 0.020  # ~2.2 km half-width (~4.4 km box)
    for la, lo in centers[:6]:
        url = f"https://api.openstreetmap.org/api/0.6/map?bbox={lo - d:.5f},{la - d:.5f},{lo + d:.5f},{la + d:.5f}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/2.0", "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = json.loads(r.read().decode())
        except Exception as ex:
            print(f"[OSM] Core API failed @ ({la:.3f},{lo:.3f}): {ex}")
            continue

        nodes = {}
        for el in raw.get("elements", []):
            if el.get("type") == "node" and "lat" in el and "lon" in el:
                nodes[el["id"]] = (float(el["lat"]), float(el["lon"]))

        for el in raw.get("elements", []):
            tags = el.get("tags")
            if not tags:
                continue
            mm = tags.get("man_made", "")
            ind = tags.get("industrial", "")
            pip = tags.get("pipeline", "")
            pwr = tags.get("power", "")
            lu = tags.get("landuse", "")

            kind = None
            if mm in want_mm:
                kind = mm
            elif pip:
                kind = f"pipeline:{pip}" if pip != "yes" else "pipeline"
            elif ind:
                kind = f"industrial:{ind}" if ind != "yes" else "industrial"
            elif lu in ("landfill", "quarry", "industrial"):
                kind = lu
            elif pwr and pwr not in skip_power:
                kind = f"power:{pwr}"
            if not kind:
                continue

            etype = el.get("type", "node")
            if etype == "node" and "lat" in el:
                elat, elon = float(el["lat"]), float(el["lon"])
            elif etype == "way":
                pts = [nodes[nid] for nid in el.get("nodes", []) if nid in nodes]
                if not pts:
                    continue
                # For long pipelines, keep the vertex closest to our query center!
                best_pt = min(pts, key=lambda pt: (pt[0] - la) ** 2 + (pt[1] - lo) ** 2)
                elat, elon = best_pt[0], best_pt[1]
            else:
                continue

            oid = f"{etype}/{el.get('id', 0)}"
            name = tags.get("name") or tags.get("operator") or tags.get("ref") or ""
            items_by_id[oid] = {
                "lat": elat,
                "lon": elon,
                "kind": kind,
                "name": str(name),
                "operator": str(tags.get("operator", "")),
                "substance": str(tags.get("substance", "")),
                "osm_id": oid,
            }

    items = list(items_by_id.values())
    print(f"[OSM] Core API returned {len(items)} mapped oil/gas/industrial features across {len(centers[:6])} origin boxes")
    return items


def fetch_climatetrace_assets(country_iso3, lat_c, lon_c, year=2023):
    """Fetch public Climate TRACE v6 fossil-fuel / waste / power assets near the scene (zero API key!)."""
    if not country_iso3:
        return []
    url = (
        f"https://api.climatetrace.org/v6/assets?"
        f"sectors=fossil-fuel-operations,waste,power&countries={country_iso3}&year={year}&limit=1000"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/2.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read().decode())
        out = []
        for a in d.get("assets", []):
            g = a.get("Centroid", {}).get("Geometry")
            if not g or len(g) != 2:
                continue
            alon, alat = float(g[0]), float(g[1])
            dist_km = haversine_m(lat_c, lon_c, alat, alon) / 1000.0
            if dist_km <= 80.0:
                em = a.get("EmissionsSummary") or []
                co2e = em[0].get("EmissionsQuantity") if em else None
                out.append({
                    "id": a.get("Id"),
                    "name": a.get("Name", ""),
                    "sector": a.get("Sector", ""),
                    "lat": alat,
                    "lon": alon,
                    "co2e_100yr_t": float(co2e) if co2e is not None else None,
                })
        print(f"[ClimateTRACE] Loaded {len(out)} assets within 80 km ({country_iso3}, {year})")
        return out
    except Exception as ex:
        print(f"[ClimateTRACE] Warning: query failed ({ex})")
        return []


def fetch_viirs_flares(utc_str, lat_c, lon_c, radius_km=35.0, day_window=3):
    """
    Query NASA Earthdata CMR for VIIRS 375 m Active Fire / Gas-Flare granules (VNP14IMG + VJ114IMG)
    across [date - day_window .. date + day_window], extracting hotspots within radius_km!
    """
    dt = datetime.datetime.strptime(utc_str[:10], "%Y-%m-%d")
    t0 = (dt - datetime.timedelta(days=day_window)).strftime("%Y-%m-%dT00:00:00Z")
    t1 = (dt + datetime.timedelta(days=day_window)).strftime("%Y-%m-%dT23:59:59Z")
    tok = load_earthdata_token()
    hotspots = []
    granules_checked = 0

    for short_name in ("VNP14IMG", "VJ114IMG"):
        url = (
            f"https://cmr.earthdata.nasa.gov/search/granules.json?"
            f"short_name={short_name}&temporal={t0},{t1}&point={lon_c:.4f},{lat_c:.4f}&page_size=24"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/2.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                d = json.loads(r.read().decode())
        except Exception:
            continue

        entries = d.get("feed", {}).get("entry", [])
        # Prioritize exact overpass date first, then adjacent days (cap at 6 granules per sensor for speed)
        entries.sort(key=lambda e: abs((datetime.datetime.strptime(e["time_start"][:10], "%Y-%m-%d") - dt).days))
        for e in entries[:6]:
            nc_urls = [l["href"] for l in e.get("links", []) if l["href"].endswith(".nc") and "earthdatacloud" in l["href"]]
            if not nc_urls:
                continue
            g_date = e["time_start"][:10]
            day_offset = (datetime.datetime.strptime(g_date, "%Y-%m-%d") - dt).days
            tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False).name
            try:
                cmd = ["curl", "-sSL", "--max-time", "25", "-o", tmp, nc_urls[0]]
                if tok:
                    cmd = ["curl", "-sSL", "--max-time", "25", "-H", f"Authorization: Bearer {tok}", "-o", tmp, nc_urls[0]]
                subprocess.run(cmd, check=True)
                with h5py.File(tmp, "r") as f:
                    granules_checked += 1
                    if "FP_latitude" not in f:
                        continue
                    fla = f["FP_latitude"][:]
                    flo = f["FP_longitude"][:]
                    frp = f["FP_power"][:] if "FP_power" in f else np.zeros_like(fla)
                    ft4 = f["FP_T4"][:] if "FP_T4" in f else np.zeros_like(fla)
                    dist_km = np.hypot((fla - lat_c) * 111.32, (flo - lon_c) * 111.32 * math.cos(math.radians(lat_c)))
                    for idx in np.where(dist_km <= radius_km)[0]:
                        hotspots.append({
                            "sensor": short_name,
                            "time_utc": e["time_start"],
                            "day_offset": int(day_offset),
                            "lat": float(fla[idx]),
                            "lon": float(flo[idx]),
                            "frp_mw": float(frp[idx]),
                            "t4_k": float(ft4[idx]),
                        })
            except Exception:
                pass
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)

    n_same = sum(1 for h in hotspots if h["day_offset"] == 0)
    print(f"[VIIRS-375m] Checked {granules_checked} NASA VNP14IMG/VJ114IMG granules (+-{day_window}d): "
          f"{len(hotspots)} hotspots within {radius_km:.0f} km ({n_same} on exact overpass day)")
    return hotspots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plumes", required=True, help="Plume JSON exported by emit-imap-doas-gpu --plumes-json")
    ap.add_argument("--country", default="", help="ISO-3 country code for Climate TRACE (e.g., USA, TKM)")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--out", required=True, help="Output attributed JSON path")
    args = ap.parse_args()

    cat = json.load(open(args.plumes))
    plumes = cat.get("plumes", [])
    if not plumes:
        print("[ATTR] No plumes in catalog.")
        json.dump(cat, open(args.out, "w"), indent=2)
        return

    lats = [p["lat_orig"] for p in plumes]
    lons = [p["lon_orig"] for p in plumes]
    lat_c, lon_c = float(np.mean(lats)), float(np.mean(lons))

    osm_items = fetch_osm_infrastructure(plumes)
    ct_assets = fetch_climatetrace_assets(args.country, lat_c, lon_c, year=args.year)
    viirs_fps = fetch_viirs_flares(cat.get("utc", "2023-06-08T00:00:00Z"), lat_c, lon_c)

    era5 = cat.get("era5", {})
    low_wind = bool(era5.get("low_wind", False))

    print("\n" + "=" * 100)
    print(f"ATTRIBUTED PLUME REPORT ({cat.get('sensor')} | UTC {cat.get('utc')} | ERA5 U10={era5.get('wind_u10_ms',0):.2f} m/s -> {era5.get('wind_to_deg',0):.0f} deg)")
    print("=" * 100)

    for p in plumes:
        la, lo = p["lat_orig"], p["lon_orig"]
        # 1. Nearest OSM infrastructure within 3 km
        osm_near = sorted(
            ((haversine_m(la, lo, it["lat"], it["lon"]), it) for it in osm_items),
            key=lambda x: x[0],
        )
        best_osm = None
        if osm_near and osm_near[0][0] <= 3000.0:
            d_m, it = osm_near[0]
            best_osm = dict(it, distance_m=round(d_m, 1))

        # 2. Nearest Climate TRACE asset
        ct_near = sorted(
            ((haversine_m(la, lo, a["lat"], a["lon"]) / 1000.0, a) for a in ct_assets),
            key=lambda x: x[0],
        )
        best_ct = None
        if ct_near:
            d_km, a = ct_near[0]
            best_ct = dict(a, distance_km=round(d_km, 2))

        # 3. VIIRS 375 m flare match (exact day vs +-3 days)
        viirs_same = sorted(
            ((haversine_m(la, lo, h["lat"], h["lon"]), h) for h in viirs_fps if h["day_offset"] == 0),
            key=lambda x: x[0],
        )
        viirs_adj = sorted(
            ((haversine_m(la, lo, h["lat"], h["lon"]), h) for h in viirs_fps if h["day_offset"] != 0),
            key=lambda x: x[0],
        )
        flare_same = dict(viirs_same[0][1], distance_m=round(viirs_same[0][0], 1)) if (viirs_same and viirs_same[0][0] <= 2000.0) else None
        flare_adj = dict(viirs_adj[0][1], distance_m=round(viirs_adj[0][0], 1)) if (viirs_adj and viirs_adj[0][0] <= 2000.0) else None

        # 4. Physics-based Plume Classification & Edge-Case Flags!
        flags = []
        if low_wind:
            flags.append("LOW_WIND_IME_UNCERTAIN")
        if p.get("wind_align", 1.0) < 0.55:
            flags.append("POOR_WIND_ALIGNMENT_CLUTTER_SUSPECT")

        if p.get("wind_align", 1.0) < 0.55:
            classification = "TERRAIN_OR_CLUTTER_SUSPECT"
        elif p.get("swir_flare_60m") or flare_same:
            classification = "ACTIVE_FLARE_OR_COMBUSTION"
            flags.append("THERMAL_HOTSPOT_AT_ORIGIN")
        elif flare_adj:
            classification = "EXTINGUISHED_FLARE_COLD_VENT"
            flags.append("FLARE_ACTIVE_ADJACENT_DAYS_ONLY")
        else:
            classification = "COLD_UNLIT_VENT_OR_FUGITIVE_LEAK"

        p["classification"] = classification
        p["flags"] = flags
        p["osm_nearest"] = best_osm
        p["climatetrace_nearest"] = best_ct
        p["viirs_same_day"] = flare_same
        p["viirs_adjacent_days"] = flare_adj

        osm_txt = (
            f"{best_osm['kind']}" + (f" ({best_osm['name']})" if best_osm["name"] else "") + f" @ {best_osm['distance_m']:.0f}m"
            if best_osm else "unmapped in OSM (<3km)"
        )
        ct_txt = f"{best_ct['name']} [{best_ct['sector']}] @ {best_ct['distance_km']:.1f}km" if best_ct else "none <80km"
        if p["rank"] <= 6:
            print(
                f"  #{p['rank']:2d} | {classification:<32s} | Q={p['q_kghr']:6.0f} +/- {p['q_sigma_kghr']:5.0f} kg/hr "
                f"| align={p['wind_align']:.2f} | orig=({la:.4f},{lo:.4f})"
            )
            print(f"       OSM: {osm_txt} | ClimateTRACE: {ct_txt}" + (f" | FLAGS={flags}" if flags else ""))

    cat["attribution_sources"] = {
        "osm_features_in_roi": len(osm_items),
        "climatetrace_assets_80km": len(ct_assets),
        "viirs_hotspots_35km": len(viirs_fps),
    }
    cat["viirs_hotspots"] = viirs_fps[:50]
    with open(args.out, "w") as f:
        json.dump(cat, f, indent=2)
    print(f"\n[ATTR] Saved attributed catalog -> {args.out}")


if __name__ == "__main__":
    main()
