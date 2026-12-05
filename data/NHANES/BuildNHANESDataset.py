"""
Build a mortality dataset from continuous NHANES (1999-2018) in the same layout as data/NHANESI_subset_X.csv / _y.csv,
for DecisionTree/TreeEnsembleEpidemiologyRiskModel.py.

Usage (from the repository root):
    python data/NHANES/BuildNHANESDataset.py                      # cycles 1999-2000 .. 2007-2008: full 10-year follow-up (default)
    python data/NHANES/BuildNHANESDataset.py --cycles 1999 2001   # some cycles, by begin year
    python data/NHANES/BuildNHANESDataset.py --cycles all         # all cycles 1999-2000 .. 2017-2018, e.g. for a survival model
    python data/NHANES/BuildNHANESDataset.py --mortality-year 2022  # use a newer public mortality linkage, once NCHS publishes one
    python data/NHANES/BuildNHANESDataset.py --offline            # rebuild from data/NHANES/raw/ without downloading
    python data/NHANES/BuildNHANESDataset.py --refresh            # download again even if the files are already in raw/

Everything stays in data/NHANES/:
    raw/                        downloaded NHANES .xpt files and the NCHS mortality .dat files (cached: downloaded once)
    NHANES_continuous_X.csv     features, one row per participant, same column names and codes as NHANESI_subset_X.csv
    NHANES_continuous_y.csv     column y: years from the exam; positive = died at that time, negative = alive at that time
    NHANES_continuous_meta.csv  SEQN, cycle, mortality status, months of follow-up and leading cause of death, per row of X / y
    coverage.csv                share of rows with a value, per column and cycle

Sources
- NHANES data files (one .xpt per component and 2-year cycle): https://wwwn.cdc.gov/nchs/nhanes/
- NCHS 2019 public-use Linked Mortality Files: death follow-up of NHANES 1999-2018 adults through December 31, 2019.
  https://www.cdc.gov/nchs/linked-data/mortality-files/index.html
  Fixed-width layout, as in NCHS's own R read-in program: SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, UCOD_LEADING 17-19,
  DIABETES 20, HYPERTEN 21, PERMTH_INT 43-45, PERMTH_EXM 46-48.
  For some records, NCHS replaced follow-up time or cause of death with synthetic values to protect privacy; vital status is not altered.
  A linkage through December 31, 2022 exists, but only as restricted-use data (NCHS Research Data Centers).
  --mortality-year: the year follow-up ends, as in the file names, NHANES_<cycle>_MORT_<year>_PUBLIC.dat (default 2019). When NCHS publishes
  a newer public linkage, check its file names in https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/ (older files
  move to its archived_files/ subfolder) and its data dictionary for layout changes. The year is part of the cached file name in raw/mortality/,
  so files of different linkages don't overwrite each other. ReadMortality() stops with an error if the layout doesn't look right.
- The 2017-March 2020 and August 2021-August 2023 cycles have no public mortality linkage, so they can't be used here.

Differences from NHANESI_subset_X.csv (NHANES I, 1971-75)
- Sedimentation rate and Serum Magnesium are not part of the continuous NHANES lab panels used here: those columns are left out.
  (TreeEnsembleEpidemiologyRiskModel uses whatever columns the CSV has.)
- Poverty index: INDFMPIR x 100, so 250 = 2.5x the poverty line, as in NHANES I. NHANES caps the ratio at 5 (500 here).
  Unknown income is left empty, not coded 999.
- Race: 1 = Non-Hispanic White, 2 = Non-Hispanic Black, 3 = any other (Mexican American, other Hispanic, other or multi-racial).
- Red blood cells: red blood cell count (million cells/uL, LBXRBCSI). The NHANES I column's values (median 48.9) are on a different scale.
- Blood pressure: the mean of the participant's readings (up to 4). Diastolic 0 (unmeasurable) is treated as missing.
- Only exam participants eligible for mortality follow-up (ELIGSTAT 1) with follow-up time are kept, aged --min-age to --max-age
  (default 25-74, the NHANES I age range).
- NHANES oversamples some groups on purpose. That's fine for training a model; population estimates would need the survey weights.
- Default cycles: those with full 10-year follow-up, 1999-2000 to 2007-2008 for the 2019 linkage (FullFollowUpCycles()).
  NOTE (Dec 2026): follow-up ends in December 2019, so everyone examined by 2008 has at
  least 11 years of it. TreeEnsembleEpidemiologyRiskModel labels "death within 10 years" and drops people alive with less than 10 years
  of follow-up. In later cycles that drops survivors but keeps deaths: 2009-2010 lost 45% of its rows and its death share doubled from
  ~13% to 26%, and 2011-2018 would contribute only deaths. Use --cycles all only for models that handle censoring (survival models).

What changes with the year:

Which death-record files are downloaded: NHANES_<cycle>_MORT_<year>_PUBLIC.dat. The default stays 2019, the latest public release.
Which cycles are built by default: the script now works them out, as every cycle with a full 10 years of follow-up before the end of that year:
2019 → 1999 to 2007, the same as before
2022 → 1999 to 2011, adding 2009–2010 and 2011–2012

--cycles still overrides this, and --cycles all builds everything.

It's about which survey cycles the script builds by default. Each cycle is a two-year survey, and the script refers to it by its first year: 2009 means the 2009–2010 cycle, 2011 means 2011–2012, and so on. That's the format --cycles uses.
The rule is that every participant in a cycle must have at least 10 years of follow-up. The last people in a cycle are examined near the end of its second year, so a cycle qualifies if 10 years after its second year is no later than the end of follow-up:

Cycle	                Last exams	    10 years later	2019 release (ends Dec 2019)	2022 release (ends Dec 2022)
1999–2000 … 2007–2008	by end of 2008	by end of 2018	✓	                            ✓
2009–2010	            end of 2010	    end of 2020	    ✗	                            ✓
2011–2012	            end of 2012	    end of 2022	    ✗	                            ✓, just
2013–2014	            end of 2014	    end of 2024	    ✗	                            ✗

So "2022 → 1999 to 2011" means that with a public release ending in 2022, the default would be the cycles starting in 1999 through 2011, i.e. 1999–2000 up to 2011–2012. 
Compared with today's 2019 release, that adds two cycles, 2009–2010 and 2011–2012. Roughly 10,000 more participants would get a full 10 years of follow-up, so the model could train on them without losing their survivors.
"""
import argparse, sys, urllib.request, urllib.error
from pathlib import Path
import numpy, pandas as pd

HERE = Path(__file__).resolve().parent # data/NHANES
DEFAULT_MORTALITY_YEAR = 2019 # the latest public-use NCHS linked mortality files follow participants up to December 31, 2019
CYCLES = {1999: "", 2001: "_B", 2003: "_C", 2005: "_D", 2007: "_E", 2009: "_F", 2011: "_G", 2013: "_H", 2015: "_I", 2017: "_J"} # begin year: file name suffix

def CandidateFiles(year: int):
    """
    Data files to download for a cycle, by component. Lab file names changed over the years, so a component may list several
    candidates: every one that exists is downloaded, and variables are taken from whichever file has them. A name that doesn't
    exist in a cycle is just skipped (the coverage report shows what was found).
    """
    s = CYCLES[year]
    files = {"demographics": [f"DEMO{s}"], "blood pressure": [f"BPX{s}"], "body measures": [f"BMX{s}"]}
    if year == 1999:
        files.update({"blood count": ["LAB25"], "biochemistry": ["LAB18"], "iron": ["LAB06", "LAB40"]})
    elif year == 2001:
        files.update({"blood count": ["L25_B"], "biochemistry": ["L40_B"], "iron": ["L06_B", "L40FE_B"]})
    elif year == 2003:
        files.update({"blood count": ["L25_C"], "biochemistry": ["L40_C"], "iron": ["L40FE_C", "L06TFR_C"]})
    else:
        files.update({"blood count": [f"CBC{s}"], "biochemistry": [f"BIOPRO{s}"], "iron": [f"FETIB{s}"]})
    return files

def DownloadUrls(year: int, name: str):
    """The NHANES site has used two URL patterns for data files: try the current one first."""
    return [f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt",
            f"https://wwwn.cdc.gov/Nchs/Nhanes/{year}-{year + 1}/{name}.XPT"]

def FullFollowUpCycles(mortality_year: int, years: int = 10):
    """
    Cycles whose participants all have at least `years` of mortality follow-up: a cycle beginning in year Y examines people up to the end
    of Y + 1, and follow-up ends on December 31 of mortality_year, so Y + 1 + years <= mortality_year.
    2019 linkage: 1999 .. 2007 (examined by 2008). A 2022 linkage would add 2009 and 2011.
    """
    return [c for c in CYCLES if c + 1 + years <= mortality_year]

def MortalityUrl(year: int, mortality_year: int = DEFAULT_MORTALITY_YEAR):
    return f"https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/NHANES_{year}_{year + 1}_MORT_{mortality_year}_PUBLIC.dat"

def Download(urls, path: Path, refresh: bool, offline: bool, check) -> bool:
    """
    Download the first URL that returns a valid file to path, unless path already exists (cache). check(bytes) -> bool rejects error pages,
    which some servers return with status 200. Returns whether path is available.
    """
    if path.exists() and not refresh:
        return True
    if offline:
        return False
    for url in urls:
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (pAIthon NHANES dataset builder)"})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
        except (urllib.error.URLError, TimeoutError) as e:
            continue
        if check(data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(f"  downloaded {url}")
            return True
    return False

def IsXpt(data: bytes) -> bool:
    return data[:80].startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD") # SAS transport file signature

def IsMortality(data: bytes) -> bool:
    """
    A mortality .dat file starts with a SEQN (positions 1-6) and an ELIGSTAT of 1, 2 or 3 (position 15).
    NOTE (Dec 2026): don't require full-length lines. A participant ineligible for follow-up (e.g. a child, ELIGSTAT 2) has blank
    follow-up fields, so their line ends after position 15. Requiring 48 characters rejected the valid files of 6 of the 10 cycles.
    """
    first = data.split(b"\n", 1)[0].rstrip(b"\r")
    return len(first) >= 15 and first[:6].strip().isdigit() and first[14:15] in (b"1", b"2", b"3")

def ReadMortality(path: Path) -> pd.DataFrame:
    """NCHS public-use Linked Mortality File for one NHANES cycle (fixed width, '.' = missing)."""
    columns = {"SEQN": (0, 6), "ELIGSTAT": (14, 15), "MORTSTAT": (15, 16), "UCOD_LEADING": (16, 19), "DIABETES": (19, 20),
               "HYPERTEN": (20, 21), "PERMTH_INT": (42, 45), "PERMTH_EXM": (45, 48)} # 0-based [start, end) of the 1-based positions in the docstring
    mortality = pd.read_fwf(path, colspecs=list(columns.values()), names=list(columns), na_values=["."], dtype=str)
    mortality = mortality.apply(pd.to_numeric, errors="coerce")
    # Fail loudly if the layout is wrong, instead of producing a silently broken dataset
    assert mortality["ELIGSTAT"].isin([1, 2, 3]).all(), f"{path.name}: unexpected ELIGSTAT values {sorted(mortality['ELIGSTAT'].unique())[:10]}: the file layout may have changed"
    assert mortality["MORTSTAT"].dropna().isin([0, 1]).all(), f"{path.name}: unexpected MORTSTAT values: the file layout may have changed"
    assert mortality["PERMTH_EXM"].dropna().between(0, 400).all(), f"{path.name}: unexpected PERMTH_EXM values: the file layout may have changed"
    return mortality

def MeanOf(frame: pd.DataFrame, names) -> pd.Series:
    present = [n for n in names if n in frame.columns]
    return frame[present].mean(axis=1) if present else pd.Series(numpy.nan, index=frame.index)

def Column(frame: pd.DataFrame, name: str) -> pd.Series:
    return frame[name] if name in frame.columns else pd.Series(numpy.nan, index=frame.index)

def BuildCycle(year: int, raw: Path, refresh: bool, offline: bool, mortality_year: int = DEFAULT_MORTALITY_YEAR):
    """One cycle's rows: features in the NHANES I layout, the y label and metadata. None if the essential files are unavailable."""
    print(f"\n=== {year}-{year + 1} ===")
    frames = []
    for component, names in CandidateFiles(year).items():
        found = False
        for name in names:
            path = raw / f"{year}-{year + 1}" / f"{name}.xpt"
            if Download(DownloadUrls(year, name), path, refresh, offline, IsXpt):
                frame = pd.read_sas(path, format="xport")
                # NOTE (Dec 2026): pandas reads a 0 stored in an XPT file as 5.4e-79, not exactly 0, so tests such as "diastolic 0 =
                # unmeasurable" never matched and 0 mmHg readings were averaged in. Turn these tiny values back into 0.
                numeric = frame.select_dtypes("number").columns
                frame[numeric] = frame[numeric].mask(frame[numeric].abs() < 1e-30, 0.0)
                frames.append(frame.set_index("SEQN"))
                found = True
        if not found:
            print(f"  no {component} file ({', '.join(names)})")
            if component == "demographics":
                return None
    url = MortalityUrl(year, mortality_year)
    mortality_path = raw / "mortality" / Path(url).name # the linkage year is in the name, so linkages are cached separately
    if not Download([url], mortality_path, refresh, offline, IsMortality):
        print("  no mortality file: skipping this cycle")
        return None
    # One row per participant, all components side by side. A variable in two files (rare) keeps the first file's values.
    data = frames[0]
    for frame in frames[1:]:
        data = data.join(frame[[c for c in frame.columns if c not in data.columns]], how="left")
    data = data.join(ReadMortality(mortality_path).set_index("SEQN"), how="inner")
    systolic = MeanOf(data, ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"])
    diastolic = MeanOf(data.replace({f"BPXDI{i}": {0: numpy.nan} for i in range(1, 5)}), ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"])
    race = Column(data, "RIDRETH1").map({3: 1, 4: 2, 1: 3, 2: 3, 5: 3})
    X = pd.DataFrame({
        "Age": Column(data, "RIDAGEYR"),
        "Diastolic BP": diastolic,
        "Poverty index": Column(data, "INDFMPIR") * 100,
        "Race": race,
        "Red blood cells": Column(data, "LBXRBCSI"),
        "Serum Albumin": Column(data, "LBXSAL"),
        "Serum Cholesterol": Column(data, "LBXSCH"),
        "Serum Iron": Column(data, "LBXSIR"),
        "Serum Protein": Column(data, "LBXSTP"),
        "Sex": Column(data, "RIAGENDR"),
        "Systolic BP": systolic,
        "TIBC": Column(data, "LBXTIB"),
        "TS": Column(data, "LBDPCT"),
        "White blood cells": Column(data, "LBXWBCSI"),
        "BMI": Column(data, "BMXBMI"),
        "Pulse pressure": systolic - diastolic,
    }, index=data.index)
    years = data["PERMTH_EXM"] / 12
    y = years.where(data["MORTSTAT"] == 1, -years) # positive: died at that time; negative: alive at that time (censored)
    meta = data[["MORTSTAT", "PERMTH_EXM", "UCOD_LEADING", "DIABETES", "HYPERTEN"]].assign(Cycle=f"{year}-{year + 1}")
    keep = (data["ELIGSTAT"] == 1) & data["PERMTH_EXM"].notna() & data["MORTSTAT"].notna() # exam participants with mortality follow-up
    print(f"  {len(data)} participants, {int(keep.sum())} adults with exam and mortality follow-up, {int((keep & (data['MORTSTAT'] == 1)).sum())} deaths")
    return X[keep], y[keep], meta[keep]

def main():
    parser = argparse.ArgumentParser(description="Build an NHANES 1999-2018 mortality dataset in the NHANESI_subset layout")
    parser.add_argument("--cycles", nargs="+", default=None, help="Begin years of the cycles to include, e.g. 1999 2001, or 'all'. Default: the cycles with full 10-year follow-up for --mortality-year")
    parser.add_argument("--mortality-year", type=int, default=DEFAULT_MORTALITY_YEAR, help=f"Year the mortality follow-up ends, as in the NCHS file names ..._MORT_<year>_PUBLIC.dat. Default {DEFAULT_MORTALITY_YEAR}")
    parser.add_argument("--min-age", type=int, default=25)
    parser.add_argument("--max-age", type=int, default=80)
    parser.add_argument("--min-coverage", type=float, default=0.5, help="Leave out columns with values in fewer than this share of rows")
    parser.add_argument("--offline", action="store_true", help="Use only the files already in raw/; don't download")
    parser.add_argument("--refresh", action="store_true", help="Download again even if the files are already in raw/")
    parser.add_argument("--outdir", type=Path, default=HERE)
    args = parser.parse_args()
    if args.cycles is None:
        args.cycles = FullFollowUpCycles(args.mortality_year)
        print(f"Cycles with full 10-year follow-up to December {args.mortality_year}: {args.cycles}")
    else:
        args.cycles = list(CYCLES) if args.cycles == ["all"] else [int(c) for c in args.cycles]
    unknown = [c for c in args.cycles if c not in CYCLES]
    if unknown:
        sys.exit(f"Unknown cycle begin year(s) {unknown}. Available: {list(CYCLES)}")
    parts = [p for p in (BuildCycle(year, args.outdir / "raw", args.refresh, args.offline, args.mortality_year) for year in args.cycles) if p is not None]
    if not parts:
        sys.exit("No cycle could be built: check the internet connection, or the files in raw/ when using --offline.")
    X = pd.concat([p[0] for p in parts]); y = pd.concat([p[1] for p in parts]); meta = pd.concat([p[2] for p in parts])
    in_age = X["Age"].between(args.min_age, args.max_age)
    X, y, meta = X[in_age], y[in_age], meta[in_age]
    coverage = X.notna().groupby(meta["Cycle"]).mean().T.round(3)
    coverage["all cycles"] = X.notna().mean().round(3)
    dropped = coverage.index[coverage["all cycles"] < args.min_coverage].tolist()
    X = X.drop(columns=dropped)
    # Same layout as NHANESI_subset_X.csv / _y.csv: a plain 0..n-1 index as the first (unnamed) column. SEQN is in the meta file.
    seqn = X.index.to_numpy()
    X, y, meta = X.reset_index(drop=True), y.reset_index(drop=True).rename("y"), meta.reset_index().rename(columns={"index": "SEQN"})
    args.outdir.mkdir(parents=True, exist_ok=True)
    X.to_csv(args.outdir / "NHANES_continuous_X.csv")
    y.to_frame().to_csv(args.outdir / "NHANES_continuous_y.csv")
    meta.assign(SEQN=seqn.astype(int)).to_csv(args.outdir / "NHANES_continuous_meta.csv", index=False)
    coverage.to_csv(args.outdir / "coverage.csv")
    print(f"\nShare of rows with a value, per column and cycle:\n{coverage.to_string()}")
    if dropped:
        print(f"\nLeft out (values in fewer than {args.min_coverage:.0%} of rows): {dropped}")
    died_10 = ((y > 0) & (y <= 10)).sum(); usable = ((y > 0) & (y <= 10) | (y.abs() > 10)).sum()
    print(f"\n{len(X)} participants aged {args.min_age}-{args.max_age} from {len(parts)} cycles, {int((y > 0).sum())} deaths."
          f"\nFor a 10-year label: {int(usable)} usable rows, {int(died_10)} died within 10 years."
          f"\nWrote NHANES_continuous_X.csv, NHANES_continuous_y.csv, NHANES_continuous_meta.csv and coverage.csv to {args.outdir}")

if __name__ == "__main__":
    main()
