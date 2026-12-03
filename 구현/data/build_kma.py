"""Parse raw KMA files (data/raw/kma) into processed tables.
asos.parquet  : hourly, columns {stn}_{WS,GST,TA,SI,SS,CA}  (KST, observation time stamp as given by KMA)
warnings.parquet : Jeju office (STN 184) warning records: TM_FC (issue), TM_EF (effective), REG_ID, WRN, LVL, CMD
commentary.parquet : TM_FC, SUB_TITLE_NAME, CAL (forecaster commentary text)"""
import glob, json, pathlib
import numpy as np, pandas as pd

R = pathlib.Path(__file__).resolve().parent / "raw" / "kma"
P = pathlib.Path(__file__).resolve().parent / "processed"
COLS = ("WS", "GST", "TA", "SI", "SS", "CA")


def asos():
    frames = []
    for stn in (184, 185, 188, 189):
        rows, hdr = [], None
        for f in sorted(glob.glob(str(R / f"asos_{stn}_*.txt"))):
            for l in open(f, encoding="utf-8", errors="replace"):
                if l.startswith("# YYMMDDHHMI"):
                    hdr = l[1:].split()
                elif l.strip() and not l.startswith("#"):
                    rows.append(l.split())
        df = pd.DataFrame([r[:len(hdr)] for r in rows], columns=hdr)
        # duplicate column names (GST x3, RN x4, ...): keep the first occurrence of each
        df = df.loc[:, ~df.columns.duplicated()]
        df["ts"] = pd.to_datetime(df["YYMMDDHHMI"], format="%Y%m%d%H%M")
        out = df.set_index("ts")[list(COLS)].apply(pd.to_numeric, errors="coerce")
        out = out.mask(out <= -9)                                   # KMA missing codes (-9, -99.9 ...)
        frames.append(out.add_prefix(f"{stn}_"))
    a = pd.concat(frames, axis=1).sort_index()
    a = a[~a.index.duplicated()]
    a.to_parquet(P / "asos.parquet")
    return a


def warnings():
    rows = []
    for f in sorted(glob.glob(str(R / "wrn_*.txt"))):
        hdr = None
        for l in open(f, encoding="utf-8", errors="replace"):
            if l.startswith("#") and "TM_FC" in l:
                hdr = [c.strip() for c in l[1:].replace("=", "").split(",")]
            elif l.strip() and not l.startswith("#"):
                c = [x.strip() for x in l.replace("=", "").split(",")]
                if len(c) > 9 and c[3] == "184":
                    rows.append(dict(zip(hdr[:11], c[:11])))
    w = pd.DataFrame(rows)
    for k in ("TM_FC", "TM_EF", "TM_IN"):
        w[k] = pd.to_datetime(w[k], format="%Y%m%d%H%M", errors="coerce")
    w = w.drop_duplicates().sort_values("TM_FC")
    w.to_parquet(P / "warnings.parquet")
    return w


def commentary():
    rows = []
    for f in sorted(glob.glob(str(R / "cmt_*.json"))):
        try:
            rows += json.load(open(f, encoding="utf-8"))
        except Exception:
            pass
    c = pd.DataFrame(rows)
    c["TM_FC"] = pd.to_datetime(c["TM_FC"], format="%Y%m%d%H%M", errors="coerce")
    c = c.drop_duplicates(subset=["TM_FC", "SUB_TITLE_CD"]).sort_values("TM_FC")
    c[["TM_FC", "TM_IN", "SUB_TITLE_CD", "SUB_TITLE_NAME", "CAL"]].to_parquet(P / "commentary.parquet")
    return c


if __name__ == "__main__":
    a = asos(); print("asos", a.shape, a.index.min(), a.index.max(), "\n", a.notna().mean().round(2).to_dict())
    w = warnings(); print("warnings", w.shape, w.WRN.value_counts().to_dict(), "CMD", w.CMD.value_counts().to_dict())
    c = commentary(); print("commentary", c.shape, "issue hours", c.TM_FC.dt.hour.value_counts().head(6).to_dict(),
                            "subcd", c.SUB_TITLE_CD.value_counts().to_dict())
