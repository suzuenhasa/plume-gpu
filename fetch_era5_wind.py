#!/usr/bin/env python3
"""
fetch_era5_wind.py — Free, zero-login hourly ECMWF ERA5 Reanalysis wind &
surface meteorology fetcher for plume-gpu (via Open-Meteo Archive API).

Given a plume site (lat, lon) and satellite overpass UTC timestamp, returns:
  - 10m & 100m wind speed [m/s] (for exact Varon et al. IME kg/hr flux!)
  - 10m wind direction [deg FROM north] & downwind plume axis [deg TO north]
  - Local surface pressure [hPa], 2m temperature [K], and relative humidity [%]
    (for exact local ideal-gas column mass scaling & LUT pressure correction!)
"""
import argparse
import json
import math
import urllib.request


def fetch_era5_overpass(lat, lon, date_str, utc_hour, utc_min=0):
    """Fetch hourly ERA5 wind (10m & 100m) + surface P/T/RH and interpolate to exact UTC minute."""
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={date_str}&end_date={date_str}"
        "&hourly=wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m,"
        "surface_pressure,temperature_2m,relative_humidity_2m"
        "&wind_speed_unit=ms&timezone=UTC"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "plume-gpu/v2"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    h = d["hourly"]
    h0 = max(0, min(23, int(utc_hour)))
    h1 = min(23, h0 + 1)
    f = max(0.0, min(1.0, float(utc_min) / 60.0))

    def lerp(key, default):
        arr = h.get(key, [])
        v0 = float(arr[h0]) if len(arr) > h0 and arr[h0] is not None else default
        v1 = float(arr[h1]) if len(arr) > h1 and arr[h1] is not None else v0
        return (1.0 - f) * v0 + f * v1

    # Vector-average wind (u, v) cleanly across hour boundary!
    def lerp_wind(sp_k, dir_k):
        sp0 = float(h[sp_k][h0]); dr0 = math.radians(float(h[dir_k][h0]))
        sp1 = float(h[sp_k][h1]); dr1 = math.radians(float(h[dir_k][h1]))
        # Meteorological wind direction = FROM north; u = -sp*sin(dir), v = -sp*cos(dir)
        u = (1.0 - f) * (-sp0 * math.sin(dr0)) + f * (-sp1 * math.sin(dr1))
        v = (1.0 - f) * (-sp0 * math.cos(dr0)) + f * (-sp1 * math.cos(dr1))
        sp = math.hypot(u, v)
        # Downwind bearing (direction plume blows TOWARD, clockwise from North)
        to_deg = (math.degrees(math.atan2(u, v)) + 360.0) % 360.0
        from_deg = (to_deg + 180.0) % 360.0
        return sp, from_deg, to_deg, u, v

    u10, from10, to10, ux10, vy10 = lerp_wind("wind_speed_10m", "wind_direction_10m")
    u100, from100, to100, _, _ = lerp_wind("wind_speed_100m", "wind_direction_100m")
    ps_hpa = lerp("surface_pressure", 1013.25)
    t2_k   = lerp("temperature_2m", 23.0) + 273.15
    rh_pct = lerp("relative_humidity_2m", 30.0)
    return {
        "lat": lat, "lon": lon, "date": date_str, "utc": f"{h0:02d}:{int(utc_min):02d}Z",
        "u10_ms": round(u10, 3), "wind_from_deg": round(from10, 1), "plume_to_deg": round(to10, 1),
        "u10_east": round(ux10, 3), "v10_north": round(vy10, 3),
        "u100_ms": round(u100, 3), "plume100_to_deg": round(to100, 1),
        "ps_hpa": round(ps_hpa, 2), "t2_k": round(t2_k, 2), "rh_pct": round(rh_pct, 1),
        "elevation_m": float(d.get("elevation", 0.0) or 0.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--hour", type=int, required=True)
    ap.add_argument("--minute", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    res = fetch_era5_overpass(args.lat, args.lon, args.date, args.hour, args.minute)
    print(f"[ERA5] {res['date']} {res['utc']} @ ({res['lat']:.4f}N, {res['lon']:.4f}E, z={res['elevation_m']:.0f}m):")
    print(f"       U10 = {res['u10_ms']:.2f} m/s (from {res['wind_from_deg']:.0f} deg -> plume blows toward {res['plume_to_deg']:.0f} deg)")
    print(f"       U100= {res['u100_ms']:.2f} m/s (plume toward {res['plume100_to_deg']:.0f} deg) | Ps={res['ps_hpa']:.1f} hPa | T={res['t2_k']-273.15:.1f} C | RH={res['rh_pct']:.0f}%")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[ERA5] Saved {args.out_json}")


if __name__ == "__main__":
    main()
