"""Filter MetObjects.csv to the painting set used by the project and build artist groups.

The same logic is reproduced inside the notebook (section 2), which asserts that it
obtains the same selection. This script exists so the slow image download can start
before the notebook is finished.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

# Generic labels that do not identify a hand: treated as "unknown artist".
UNKNOWN_RE = re.compile(
    r"(?i)^(|unknown( artist)?|anonymous|"
    r"[a-z ,()\-]*\bpainter\b[^|]*)$"
)


def select_paintings(df: pd.DataFrame) -> pd.DataFrame:
    begin, end = df["Object Begin Date"], df["Object End Date"]
    base = (
        df["Is Public Domain"]
        & (end >= begin)
        & ((end - begin) <= 50)
        & (begin >= 1400)
        & (end <= 1930)
    )
    is_paintings_class = df["Classification"].fillna("").str.split("|").apply(lambda l: "Paintings" in l)
    european = df["Department"].isin(["European Paintings", "Robert Lehman Collection"]) & is_paintings_class
    # The American Wing leaves Classification empty for paintings; Object Name carries the type.
    # Miniatures ("Painting, miniature") are excluded: watercolour on ivory, no varnish.
    american = (df["Department"] == "The American Wing") & (df["Object Name"] == "Painting")
    s = df[base & (european | american)].copy()
    s["year"] = (s["Object Begin Date"] + s["Object End Date"]) / 2.0
    s["span"] = s["Object End Date"] - s["Object Begin Date"]
    return s


def normalize_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s*\(.*?\)\s*", " ", name)  # "Rembrandt (Rembrandt van Rijn)" -> "Rembrandt"
    return re.sub(r"\s+", " ", name).strip().lower()


def build_groups(s: pd.DataFrame) -> pd.DataFrame:
    """Union-find over every named constituent and ULAN URL of each painting.

    Artist Display Name already holds the base name ("Workshop of" lives in Artist
    Prefix), so a workshop piece joins its master's group. Paintings sharing any
    named constituent or ULAN end up in the same connected component.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys_per_row = []
    for _, r in s.iterrows():
        names = str(r["Artist Display Name"]) if pd.notna(r["Artist Display Name"]) else ""
        ulans = str(r["Artist ULAN URL"]) if pd.notna(r["Artist ULAN URL"]) else ""
        keys = []
        for n in names.split("|"):
            if not UNKNOWN_RE.match(n.strip()):
                keys.append("name:" + normalize_name(n))
        for u in ulans.split("|"):
            u = u.strip()
            if u.startswith("http"):
                keys.append("ulan:" + u.rstrip("/").split("/")[-1])
        keys_per_row.append(keys)
        for k in keys[1:]:
            union(keys[0], k)
        for k in keys[:1]:
            find(k)

    groups, unknown = [], []
    for oid, keys in zip(s["Object ID"], keys_per_row):
        if keys:
            groups.append(find(keys[0]))
            unknown.append(False)
        else:
            groups.append(f"unknown:{oid}")
            unknown.append(True)
    s = s.copy()
    s["artist_group"] = groups
    s["artist_unknown"] = unknown
    return s


def main():
    df = pd.read_csv(ROOT / "data" / "MetObjects.csv", low_memory=False)
    s = build_groups(select_paintings(df))
    out = s.rename(columns={"Object ID": "object_id"})[
        ["object_id", "Department", "Title", "Artist Display Name", "Artist Prefix", "Artist ULAN URL",
         "Artist Nationality", "Artist Gender", "Culture", "Medium", "Object Date",
         "Object Begin Date", "Object End Date", "year", "span", "artist_group", "artist_unknown", "Tags"]
    ]
    out.to_csv(ROOT / "data" / "selected.csv", index=False)
    print(len(out), "paintings;", out["artist_group"].nunique(), "groups;",
          int(out["artist_unknown"].sum()), "unknown;", out["Department"].value_counts().to_dict())


if __name__ == "__main__":
    main()
