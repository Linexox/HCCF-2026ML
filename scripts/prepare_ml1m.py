"""ReChorus MovieLens-1M.ipynb, Top-K task. Full ranking needs no sampled negatives."""
from pathlib import Path
import hashlib
import urllib.request
import zipfile
import pandas as pd

base = Path(__file__).resolve().parents[1] / "data/MovieLens_1M"
raw = base / "raw/ml-1m.zip"
raw.parent.mkdir(exist_ok=True)
if not raw.exists():
    urllib.request.urlretrieve("https://files.grouplens.org/datasets/movielens/ml-1m.zip", raw)
if hashlib.sha256(raw.read_bytes()).hexdigest() != "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20":
    raise ValueError("Check ml-1m.zip against the GroupLens original")

with zipfile.ZipFile(raw) as z:
    df = pd.read_csv(z.open("ml-1m/ratings.dat"), sep=":", header=None, usecols=[0,2,4,6])
df.columns = ["user_id", "item_id", "rating", "time"]
positive = df[df.rating >= 4]
# Mirror the notebook's positive-count filtering, then retain only positive interactions.
for key in ("user_id", "item_id"):
    counts = positive[key].value_counts()
    df = df[df[key].isin(counts[counts >= 5].index)]
pos = df.loc[df.rating >= 4, ["user_id","item_id","time"]].copy()
assert all(pos[k].value_counts().min() >= 5 for k in ("user_id", "item_id"))
# Fixed UTC+8 day boundaries reproduce the counts in the bundled notebook.
day = (pos.time + 28800) // 86400 - (df.time.min() + 28800) // 86400
a, b = int(day.max() * .8), int(day.max() * .9)
train = pos[day <= a]
known = pos.user_id.isin(train.user_id) & pos.item_id.isin(train.item_id)
out = base / "ML_1MTOPK"
out.mkdir(exist_ok=True)
for key in ("user_id", "item_id"):
    ids = sorted(train[key].unique(), key=str)
    mapping = dict(zip(ids, range(1, len(ids)+1)))
    pos[key] = pos[key].map(mapping)
    pd.DataFrame({"raw_id": ids, key: range(1,len(ids)+1)}).to_csv(out / (key+".csv"), index=False)
for phase, mask in [("train",day<=a), ("dev",known & (day>a) & (day<=b)), ("test",known & (day>b))]:
    part = pos[mask].astype("int64").sort_values("time", kind="stable")
    print(phase,len(part),part.user_id.nunique(),part.item_id.nunique())
    part.to_csv(out / (phase+".csv"),sep="\t",index=False)

# Export item_text.tsv aligned to item_id.csv for semantic encoders.
with zipfile.ZipFile(raw) as z:
    movies = pd.read_csv(z.open("ml-1m/movies.dat"), sep="::", engine="python",
                         names=["raw_id", "title", "genres"], encoding="latin-1")
item_map = pd.read_csv(out / "item_id.csv").merge(movies, on="raw_id", how="left")
assert item_map["title"].notna().all(), "Missing MovieLens movie titles"
item_map["text"] = ("Title: " + item_map["title"].str.strip() + ". Genres: " +
                    item_map["genres"].str.replace("|", ", ", regex=False).str.strip())
item_map[["item_id", "text"]].sort_values("item_id").to_csv(out / "item_text.tsv", sep="\t", index=False)
