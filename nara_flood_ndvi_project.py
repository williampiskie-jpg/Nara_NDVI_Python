"""
Nara Nature Park riparian recovery after the 2018 Father's Day flood
=====================================================================

Question: how did the vegetation along the Pilgrim River near Nara Nature Park
(Houghton, MI) react to the June 17, 2018 flood (and the second flood on
July 12, 2018), and how much has it rebounded since?

Approach (what this script does, in order):
  1. Build study zones in ArcGIS Pro's geodatabase using arcpy:
       - upstream and downstream riparian strips (buffers around the river line)
       - an "upland control" ring in the forest away from the river
       - "combined" = upstream + downstream together
  2. Find every usable Landsat scene over the area (Esri imagery layer, 2013 on).
  3. Measure the average NDVI of every zone in every scene and save it to a CSV.
  4. Build one July-August NDVI value per year per zone, compare to the
     2013-2017 (pre-flood) baseline, and throw out cloudy/hazy dates.
  5. Make three graphs.

Before the first run:
  - Have a line layer called pilgrim_centerline drawn along the river in
    NaraRiparian.gdb, split into two segments with zone = 'upstream' / 'downstream'.
    The script creates the empty layer for me the first time and the layer must be hand drawn or based on external data.
  - Optional: a polygon layer called exclude_nlcd (NLCD open water + developed
    land) in the same geodatabase, used to clean the control ring.

Outputs (all saved in the project folder):
  ndvi_observations.csv   every scene x every zone (the main database)
  scenes_used.csv         list of scenes that were measured
  scenes_excluded.csv     dates dropped as cloud/haze
  ndvi_composites.csv     yearly July-August values, baseline, anomaly, recovery ratio
  graph1/2/3 .png         the graphs

Cladue, a generative AI, was used to help with this project.
"""

import os
import functools

import arcpy
import pandas as pd
import matplotlib.pyplot as plt

from arcgis.gis import GIS
from arcgis.features import GeoAccessor          # imported so pandas can read feature classes (pd.DataFrame.spatial)
from arcgis.geometry.filters import intersects
from arcgis.raster.functions import band_arithmetic


# =============================================================================
# SETTINGS - everything I might want to change is up here
# =============================================================================

# ---- folders and file names ----
folder   = r"X:\PYTHON\finalProject"
gdb_name = "NaraRiparian.gdb"
gdb      = os.path.join(folder, gdb_name)

centerline = os.path.join(gdb, "pilgrim_centerline")   # the river line I draw in Pro
zones_fc   = os.path.join(gdb, "zones")                # the finished zone polygons
exclude_fc = os.path.join(gdb, "exclude_nlcd")         # optional: water + developed areas to cut out of the control

OBS_CSV   = os.path.join(folder, "ndvi_observations.csv")
SCENE_CSV = os.path.join(folder, "scenes_used.csv")
EXCL_CSV  = os.path.join(folder, "scenes_excluded.csv")
COMP_CSV  = os.path.join(folder, "ndvi_composites.csv")

# ---- zone geometry ----
# UTM zone 16N (NAD83) so that buffer distances are real meters in Houghton.
# (Web Mercator, which the imagery uses, stretches distances by ~1.5x up here.)
sr = arcpy.SpatialReference(26916)
RIPARIAN_WIDTH_M = {"upstream": 45, "downstream": 45}   # meters on EACH side of the river; widen downstream if needed
CONTROL_INNER_M  = 150    # control ring starts this far from the river...
CONTROL_OUTER_M  = 400    # ...and ends this far from the river
REBUILD_ZONES    = False  # False = reuse the 'zones' layer if it exists (so my hand edits in Pro are not overwritten)

# ---- imagery and measurement ----
LANDSAT_ITEM_ID = "d9b466d6a9e647ce8d1dd5fe12eb434b"   # the Landsat item from our lab
MAX_CLOUD = 0.30          # only use scenes with 30% cloud cover or less (whole scene, not just the park)
START     = "2013-01-01"  # Landsat 8 started in 2013
METRIC    = "ndvi_mean"   # or "ndvi_median_px". Whichever I pick is used for ALL zones.

# ---- flood dates ----
FLOOD1 = pd.Timestamp("2018-06-17")   # Father's Day flood
FLOOD2 = pd.Timestamp("2018-07-12")   # second flood

# ---- analysis choices ----
SUMMER_MONTHS = [7, 8]          # July-August only, so I compare leaf-on to leaf-on
BASELINE_YEARS = (2013, 2017)   # "normal" = the 5 summers before the flood
CLOUD_GAP = 0.10                # drop a date if the control NDVI is this far below its usual summer value
SEGMENTS = ["upstream", "downstream", "combined"]   # the zones that get graphed

arcpy.env.overwriteOutput = True

# Connect to the portal and grab the Landsat layer (same way as in class)
gis = GIS("home")
landsat_item = gis.content.get(LANDSAT_ITEM_ID)
landsat = landsat_item.layers[0]


# =============================================================================
# STEP 1: build the zones with arcpy
# =============================================================================

def build_zones():
    """Makes the geodatabase, checks the river line, then builds the zone polygons.
    Returns False if the river line has not been drawn yet."""

    # make the folder and geodatabase if they are not there yet
    os.makedirs(folder, exist_ok=True)
    if not arcpy.Exists(gdb):
        arcpy.management.CreateFileGDB(folder, gdb_name)

    # make an empty river-line layer the first time so I have something to draw in
    if not arcpy.Exists(centerline):
        arcpy.management.CreateFeatureclass(gdb, "pilgrim_centerline", "POLYLINE", spatial_reference=sr)
        arcpy.management.AddField(centerline, "zone", "TEXT", field_length=30)

    # if nothing is drawn yet, stop and remind me what to do
    n_lines = int(arcpy.management.GetCount(centerline)[0])
    if n_lines == 0:
        print("The river line layer is empty.")
        print("In ArcGIS Pro: add", centerline)
        print("Draw the river as 2 connected segments with zone = 'upstream' and 'downstream', save edits, then run again.")
        return False

    # make sure the zone names are what the rest of the code expects
    names = sorted({row[0] for row in arcpy.da.SearchCursor(centerline, ["zone"])})
    print("River line zones found:", names)
    if set(names) != set(RIPARIAN_WIDTH_M.keys()):
        raise ValueError(f"Expected zones {sorted(RIPARIAN_WIDTH_M)} but found {names}")

    # ---- riparian strips ----
    # store the buffer width for each segment in a field, then buffer using that field
    if "buff_m" not in [f.name for f in arcpy.ListFields(centerline)]:
        arcpy.management.AddField(centerline, "buff_m", "DOUBLE")
    with arcpy.da.UpdateCursor(centerline, ["zone", "buff_m"]) as cursor:
        for row in cursor:
            row[1] = RIPARIAN_WIDTH_M[row[0]]
            cursor.updateRow(row)

    rip = os.path.join(gdb, "riparian_buffer")
    # "FLAT" line ends so the upstream and downstream pieces meet instead of overlapping
    arcpy.analysis.Buffer(centerline, rip, "buff_m", "FULL", "FLAT", "LIST", "zone")

    # ---- upland control ring ----
    # (a ring = the area within 400 m of the river minus the area within 150 m)
    cl_all = os.path.join(gdb, "centerline_all")
    arcpy.management.Dissolve(centerline, cl_all)       # one line for the whole river
    outer = os.path.join(gdb, "ctrl_outer")
    inner = os.path.join(gdb, "ctrl_inner")
    ring  = os.path.join(gdb, "ctrl_ring")
    arcpy.analysis.Buffer(cl_all, outer, f"{CONTROL_OUTER_M} Meters", "FULL", "ROUND", "ALL")
    arcpy.analysis.Buffer(cl_all, inner, f"{CONTROL_INNER_M} Meters", "FULL", "ROUND", "ALL")
    arcpy.analysis.Erase(outer, inner, ring)
    arcpy.management.AddField(ring, "zone", "TEXT", field_length=30)
    arcpy.management.CalculateField(ring, "zone", "'control_upland'", "PYTHON3")

    # cut water and developed land out of the CONTROL only. The first test showed the
    # raw ring included lake water and town (some NDVI pixels were negative).
    # I do not cut it from the river strips because that could remove real park vegetation.
    if arcpy.Exists(exclude_fc):
        ctrl_clean = os.path.join(gdb, "ctrl_clean")
        arcpy.analysis.Erase(ring, exclude_fc, ctrl_clean)
        ring = ctrl_clean
        print("Control ring cleaned with", exclude_fc)
    else:
        print("WARNING: no exclude_nlcd layer found, so the control ring still includes water/developed land.")

    # ---- put it all in one layer ----
    arcpy.management.Merge([rip, ring], zones_fc)

    # print the size of each zone so I can check it is big enough (want 30+ Landsat pixels)
    arcpy.management.AddField(zones_fc, "area_m2", "DOUBLE")
    arcpy.management.CalculateField(zones_fc, "area_m2", "!shape.area@squaremeters!", "PYTHON3")
    totals = {}
    with arcpy.da.SearchCursor(zones_fc, ["zone", "area_m2"]) as cursor:
        for z, a in cursor:
            totals[z] = totals.get(z, 0) + a
    for z, a in totals.items():
        print(f"  {z:15s} {a / 1e4:8.1f} ha   ~{a / 900:6.0f} Landsat pixels (30 m)")
    print("Zones saved to", zones_fc, "- check them in Pro against the basemap before trusting the results.")
    return True


def load_zone_geometries():
    """Reads the zones layer and returns a dictionary {zone name: polygon geometry}."""
    zdf = pd.DataFrame.spatial.from_featureclass(zones_fc)
    print("zones in file:", sorted(zdf["zone"].unique()))

    def union_all(geoms):
        # in case a zone has more than one polygon, merge them into one shape
        return functools.reduce(lambda a, b: a.union(b), list(geoms))

    geoms = {}
    for z in ["upstream", "downstream", "control_upland"]:
        sub = zdf[zdf["zone"] == z]
        if len(sub) == 0:
            print(f"WARNING: zone '{z}' not found, skipping it")
            continue
        geoms[z] = union_all(sub["SHAPE"])

    # "combined" is a real geometric union of up + down, so it is weighted by area.
    # (Averaging the two zone means would NOT give the same answer.)
    if "upstream" in geoms and "downstream" in geoms:
        geoms["combined"] = geoms["upstream"].union(geoms["downstream"])
    print("measuring zones:", list(geoms.keys()))
    return geoms


# =============================================================================
# STEP 2: find the Landsat scenes
# =============================================================================

def get_scene_list(geoms):
    """Finds every Landsat scene (cloud <= MAX_CLOUD) that covers the study area."""
    search_area = functools.reduce(lambda a, b: a.union(b), list(geoms.values()))
    r = landsat.filter_by(
        where=f"(Category = 1) AND (CloudCover <= {MAX_CLOUD}) AND AcquisitionDate >= timestamp '{START} 00:00:00'",
        geometry=intersects(search_area)
    ).query(out_fields="AcquisitionDate, CloudCover, WRS_Row, Name, OBJECTID",
            order_by_fields="AcquisitionDate ASC").df

    # the dates come back as milliseconds, so convert them
    r["AcquisitionDate"] = pd.to_datetime(r["AcquisitionDate"], unit="ms")

    # the layer did not always return every column (WRS_Row was missing once), so fill in blanks
    for col in ["OBJECTID", "Name", "AcquisitionDate", "CloudCover", "WRS_Row"]:
        if col not in r.columns:
            print(f"note: '{col}' not returned by the layer, leaving it blank")
            r[col] = None

    scenes = r[["OBJECTID", "Name", "AcquisitionDate", "CloudCover", "WRS_Row"]].reset_index(drop=True)
    scenes.to_csv(SCENE_CSV, index=False)
    print(len(scenes), "scenes from", scenes["AcquisitionDate"].min().date(), "to", scenes["AcquisitionDate"].max().date())
    return scenes


# =============================================================================
# STEP 3: measure NDVI for every scene and zone
# =============================================================================

def measure_ndvi(objectid, geom):
    """Returns the NDVI statistics (mean, median, min, max, std, pixel count) for ONE scene inside ONE polygon."""
    # filter_by keeps only this scene, then band_arithmetic turns it into NDVI.
    # For Landsat 8/9 in this layer: b5 = near infrared, b4 = red.
    scene = landsat.filter_by(f"OBJECTID={objectid}")
    ndvi = band_arithmetic(scene, "(b5 - b4) / (b5 + b4)")

    # ask the service for the statistics inside the polygon
    result = ndvi.compute_stats_and_histograms(geom)
    stats = result["statistics"][0]
    if isinstance(stats, list):
        stats = stats[0]

    # sanity check: NDVI must be between -1 and 1. If it is not, the NDVI formula was not applied.
    if not (-1.0 <= float(stats["mean"]) <= 1.0):
        raise ValueError(f"mean {stats['mean']} is outside the NDVI range")
    return stats

# NOTE: I tried an NDWI water mask on the server too but it gave a KeyError, so I left it out.
# Water is handled by the zone polygons (control ring cleaned with NLCD) instead.


def sanity_test(scenes, geoms):
    """Measures one summer scene in every zone so I can eyeball the numbers before the long run."""
    summer = scenes[scenes["AcquisitionDate"].dt.month.isin(SUMMER_MONTHS)]
    first = summer.iloc[0]
    print("test scene:", int(first["OBJECTID"]), first["AcquisitionDate"].date())
    for z, g in geoms.items():
        s = measure_ndvi(int(first["OBJECTID"]), g)
        print(f"  {z:15s} mean={s['mean']:.3f} median={s['median']:.3f} min={s['min']:.3f} count={s['count']}")
    print("healthy summer forest should have a mean of roughly 0.4 to 0.9")


def flood_period(date):
    """Labels a date as before the flood, after flood 1, or after flood 2."""
    if date < FLOOD1:
        return "pre_flood"
    if date < FLOOD2:
        return "after_flood1"
    return "after_flood2"


def run_measurements(scenes, geoms):
    """Loops over every scene and zone and appends the results to OBS_CSV.
    It saves as it goes, and skips anything already in the file, so I can stop it and rerun it."""

    done = set()
    if os.path.exists(OBS_CSV):
        prev = pd.read_csv(OBS_CSV)
        done = set(zip(prev["objectid"].astype(int), prev["zone"]))
        print("resuming: already have", len(done), "scene-zone results")

    for i, sc in scenes.iterrows():
        oid = int(sc["OBJECTID"])
        rows = []
        for zone_name, geom in geoms.items():
            if (oid, zone_name) in done:
                continue
            row = dict(objectid=oid, scene_name=sc["Name"], acq_date=sc["AcquisitionDate"],
                       year=sc["AcquisitionDate"].year, month=sc["AcquisitionDate"].month,
                       cloud_cover=sc["CloudCover"], wrs_row=sc["WRS_Row"],
                       period=flood_period(sc["AcquisitionDate"]), zone=zone_name)
            try:
                s = measure_ndvi(oid, geom)
                row.update(ndvi_mean=float(s["mean"]),
                           ndvi_median_px=float(s.get("median", float("nan"))),
                           ndvi_std=float(s.get("standardDeviation", float("nan"))),   # the layer calls it 'standardDeviation'
                           ndvi_min=float(s["min"]), ndvi_max=float(s["max"]),
                           pixel_count=int(s.get("count", 0)), status="ok")
            except Exception as e:
                # if one scene fails I do not want to lose everything, so just note the error
                row.update(ndvi_mean=None, ndvi_median_px=None, ndvi_std=None, ndvi_min=None,
                           ndvi_max=None, pixel_count=None, status=f"error: {type(e).__name__}")
            rows.append(row)

        if rows:
            pd.DataFrame(rows).to_csv(OBS_CSV, mode="a", header=not os.path.exists(OBS_CSV), index=False)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(scenes)} scenes done")

    obs = pd.read_csv(OBS_CSV)
    print(obs["status"].value_counts())


# =============================================================================
# STEP 4: yearly composites, baseline, cloud screen
# =============================================================================

def build_composites():
    """Makes one July-August value per zone per year and compares it to the 2013-2017 baseline.
    Returns the composites table plus the scene-level data (with cloudy dates removed)."""

    obs = pd.read_csv(OBS_CSV, parse_dates=["acq_date"])
    ok = obs[obs["status"] == "ok"].copy()

    # July-August only. For 2018 I leave out the Jul 7 scene (after flood 1 but before flood 2)
    # so the 2018 value only has scenes that are after BOTH floods.
    ja = ok[ok["month"].isin(SUMMER_MONTHS) & (ok["period"] != "after_flood1")]

    # ---- cloud / haze screen ----
    # If the control is far below its normal summer NDVI on some date, that is clouds or haze
    # (the whole landscape cannot die in one day). I drop that date for ALL zones.
    ctrl = ja[ja["zone"] == "control_upland"]
    ctrl_typical = ctrl[METRIC].median()
    bad_ids = sorted(ctrl.loc[ctrl[METRIC] < ctrl_typical - CLOUD_GAP, "objectid"].astype(int).unique())
    bad = (ctrl[ctrl["objectid"].isin(bad_ids)][["objectid", "acq_date", METRIC]]
           .rename(columns={METRIC: "control_ndvi"}))
    bad.to_csv(EXCL_CSV, index=False)
    print(f"control typical Jul-Aug NDVI = {ctrl_typical:.3f}; dropping {len(bad_ids)} cloudy/hazy dates:")
    print(bad.sort_values("acq_date").round(3).to_string(index=False))

    ja = ja[~ja["objectid"].isin(bad_ids)]
    ok_clean = ok[~ok["objectid"].isin(bad_ids)]

    # ---- one value per zone per year ----
    # the median across the scenes in a year is less sensitive to a leftover bad scene than the mean
    comp = (ja.groupby(["zone", "year"])
              .agg(ndvi_median=(METRIC, "median"), ndvi_mean=(METRIC, "mean"), n_scenes=(METRIC, "size"))
              .reset_index())

    # ---- baseline = the summers before the flood ----
    b0, b1 = BASELINE_YEARS
    base = (comp[comp["year"].between(b0, b1)]
              .groupby("zone")
              .agg(baseline_mean=("ndvi_median", "mean"), baseline_sd=("ndvi_median", "std"),
                   baseline_years=("ndvi_median", "size"))
              .reset_index())
    comp = comp.merge(base, on="zone", how="left")

    # anomaly = how far a year is from the baseline; recovery ratio 1.0 = back to normal;
    # z score = anomaly measured in baseline standard deviations (beyond +/-2 = unusual)
    comp["anomaly"] = comp["ndvi_median"] - comp["baseline_mean"]
    comp["recovery_ratio"] = comp["ndvi_median"] / comp["baseline_mean"]
    comp["z_score"] = comp["anomaly"] / comp["baseline_sd"]
    comp.to_csv(COMP_CSV, index=False)

    print("\nYearly Jul-Aug NDVI after cloud screening:")
    print(comp.pivot(index="year", columns="zone", values="ndvi_median").round(3))
    print("\nscenes behind each yearly value (1-2 scenes = be careful):")
    print(comp.pivot(index="year", columns="zone", values="n_scenes"))

    # ---- is the control any good? ----
    # Look at the pre-flood summer scenes only. (Using all seasons makes everything look
    # correlated because every zone goes green in summer and white in winter.)
    pre = ja[ja["period"] == "pre_flood"]
    wide = pre.pivot_table(index="objectid", columns="zone", values=METRIC)
    print("\ncontrol check on", len(wide), "pre-flood summer scenes")
    print("correlation between zones:")
    print(wide.corr().round(2))
    print("mean NDVI per zone (big gap = different vegetation type):")
    print(wide.mean().round(3))

    return comp, ok_clean


# =============================================================================
# STEP 5: graphs
# =============================================================================

def make_graphs(comp, ok):
    """Makes the three graphs and saves them as PNGs."""

    # ---------- Graph 1: every scene, by zone ----------
    # the gray band = the baseline (2013-2017 mean +/- 1 standard deviation)
    colors = {"pre_flood": "tab:green", "after_flood1": "tab:orange", "after_flood2": "tab:red"}
    ctrl_pts = ok[(ok["zone"] == "control_upland") & ok["month"].isin(SUMMER_MONTHS)]

    fig, axes = plt.subplots(len(SEGMENTS), 1, figsize=(12, 10), sharex=True, sharey=True)
    for ax, z in zip(axes, SEGMENTS):
        d = ok[(ok["zone"] == z) & ok["month"].isin(SUMMER_MONTHS)]
        b = comp[comp["zone"] == z].iloc[0]
        sd = 0 if pd.isna(b["baseline_sd"]) else b["baseline_sd"]
        ax.axhspan(b["baseline_mean"] - sd, b["baseline_mean"] + sd, color="gray", alpha=0.2,
                   label="2013-2017 baseline (mean +/- 1 SD)")
        ax.scatter(ctrl_pts["acq_date"], ctrl_pts[METRIC], s=10, color="lightgray", label="control (upland)")
        for period, c in colors.items():
            s = d[d["period"] == period]
            ax.scatter(s["acq_date"], s[METRIC], s=22, color=c, label=period.replace("_", " "))
        ax.axvline(FLOOD1, color="black", ls=":", lw=1)
        ax.axvline(FLOOD2, color="black", ls="--", lw=1)
        ax.set_title(z)
        ax.set_ylabel("NDVI")
    axes[0].legend(loc="lower left", fontsize=8, ncol=3)
    fig.suptitle("NDVI per Landsat scene, July-August (dotted = Jun 17 flood, dashed = Jul 12 flood)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "graph1_all_scenes.png"), dpi=200)
    plt.show()

    # ---------- Graph 2: yearly composites vs baseline and control ----------
    # the little numbers on each point are how many scenes went into that year's value
    c = comp[comp["zone"] == "control_upland"].sort_values("year")
    fig, axes = plt.subplots(len(SEGMENTS), 1, figsize=(10, 10), sharex=True, sharey=True)
    for ax, z in zip(axes, SEGMENTS):
        d = comp[comp["zone"] == z].sort_values("year")
        b = d.iloc[0]
        sd = 0 if pd.isna(b["baseline_sd"]) else b["baseline_sd"]
        ax.axhspan(b["baseline_mean"] - sd, b["baseline_mean"] + sd, color="gray", alpha=0.2,
                   label="2013-2017 baseline (mean +/- 1 SD)")
        ax.plot(c["year"], c["ndvi_median"], "--o", color="gray", label="control (upland)")
        ax.plot(d["year"], d["ndvi_median"], "-o", color="tab:blue", label=z)
        for x, y, n in zip(d["year"], d["ndvi_median"], d["n_scenes"]):
            ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
        ax.axvline(2018, color="red", ls=":", label="flood year")
        ax.set_title(z)
        ax.set_ylabel("NDVI")
    axes[0].legend(loc="lower left", fontsize=8, ncol=2)
    axes[-1].set_xlabel("year (small numbers = scenes in each composite)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "graph2_yearly_composites.png"), dpi=200)
    plt.show()

    # ---------- Graph 3: recovery relative to the control ----------
    # each zone's anomaly minus the control's anomaly, so weather that hit everything equally cancels out
    m = comp.pivot(index="year", columns="zone", values="anomaly")
    adjusted = m[SEGMENTS].sub(m["control_upland"], axis=0)
    ax = adjusted.plot(kind="bar", figsize=(11, 5), width=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("NDVI anomaly minus control anomaly")
    ax.set_title("Recovery relative to the upland control (below 0 = lower than expected)")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "graph3_control_adjusted.png"), dpi=200)
    plt.show()
    print(adjusted.round(3))


# =============================================================================
# RUN EVERYTHING
# =============================================================================

def main():
    # Step 1: zones (skipped if they already exist and REBUILD_ZONES is False)
    if REBUILD_ZONES or not arcpy.Exists(zones_fc):
        if not build_zones():
            return                      # river line not drawn yet, so stop here
    geoms = load_zone_geometries()

    # Step 2: scene list
    scenes = get_scene_list(geoms)

    # Step 3: quick test first, then the long run (which saves as it goes and can be resumed)
    sanity_test(scenes, geoms)
    run_measurements(scenes, geoms)

    # Steps 4 and 5: composites and graphs
    comp, ok_clean = build_composites()
    make_graphs(comp, ok_clean)


if __name__ == "__main__":
    main()

