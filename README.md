# mmdb: a multimodal database engine for images and audio

mmdb is a CPSC 513 (Database Systems Implementation) final project: a small database engine that stores, indexes and queries **images and audio**. It answers structured metadata queries, exact and approximate similarity search, and hybrid queries that combine the two. A cost-based planner decides how each query runs, and every access path reports what it cost in pages read and vectors compared.

```sql
db> FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 LIMIT 12
-- planner: vector-first (HNSW), ~5.7 ms estimated vs ~20 ms for filter-first; 1 round, 12 Venice drone frames
```

**New to the project? Start with [`docs/OVERVIEW.md`](docs/OVERVIEW.md).** It explains how everything fits together, what to expect when you run it, and what's left to do.

## What's inside

| Component | What we built |
|---|---|
| **Storage** | Our own slotted 8 KB page file and LRU buffer pool. Large media stays on disk; tiny audio payloads are stored inline in the record. Embeddings live in separate matrix files. |
| **Traditional indexes** | Our own disk-based **B+ tree** for time and duration ranges, and a **hash index** that doubles as an inverted tag index for exact matches. |
| **Vector search** | Exact search, the baseline and ground truth, plus FAISS **HNSW** and **IVF-Flat** integrated with the catalog. Audio can be searched by whole clip or by 1-second segment. |
| **Query language** | `FIND … WHERE … SIMILAR TO … LIMIT k`, `GET id`, `EXPLAIN`, and `USING` hints that force a strategy. Hand-written parser. |
| **Planner** | Per-media-type statistics plus a cost model calibrated from our own benchmarks. Chooses among full scan, index lookup, index intersection, exact scan, ANN, filter-first and vector-first. |
| **Interfaces** | A `db>` shell, and **Sightline**, a browser viewer that shows what each query selected and how it ran. |
| **Evaluation** | Benchmarks for every comparison in the spec, figures, an 8-page report, 83 unit tests, and a script that checks every displayed number against the database (`scripts/check_numbers.py`). |

## Results at a glance

| Question | Answer |
|---|---|
| Point lookup with our hash index | 2 page reads (0.04 ms), against a 2,989-page scan (~260 ms) |
| When does an index beat a scan? | Below ~5% selectivity by 30–290×; at 100% the scan is ~10% faster |
| Exact vs HNSW on 17k images | HNSW: 0.12 ms at Recall@10 = 0.9995, comparing 421 vectors instead of 17,252 |
| At 400k vectors | Exact search takes 39 ms; HNSW stays near 1 ms (37× faster) but takes 19× longer than IVF to build |
| Hybrid queries | Filter-first wins below ~5% selectivity, vector-first above ~14%; the planner picked the faster one for 7 of 8 filters |
| Index buffer pool size | The `object_id` index (84 pages) thrashes a 64-page pool: ~423 disk reads per vector-first query; at 96+ pages each page is read once |
| Near-duplicate frames | 94% of an image's top 10 come from its own video; excluding it, same-scene precision drops from 0.96 to 0.37 (chance 0.16) |

The figures are in `results/figures/`, the tables in `results/summary.md`, and the analysis in `report/report.pdf` and [`DESIGN_NOTES.md`](DESIGN_NOTES.md).

## Datasets (not included in this repo)

| Dataset | What we use | Objects |
|---|---|---|
| [Scene Classification: Images and Audio](https://github.com/jordan-bird/Scene-Classification-Images-and-Audio) (Bird et al.) | 256×256 PNG frames (one per second of video) and the 104 MFCC audio features for that second; scene and indoor/outdoor labels | 17,252 images + 17,252 audio clips |
| [ESC-50](https://github.com/karolpiczak/ESC-50) (Piczak) | 5-second WAV clips of environmental sounds, 50 categories | 2,000 audio clips (9,167 non-silent one-second segments) |

The datasets (~5 GB) and the built database are kept out of git by `.gitignore`. Each person downloads and builds them locally (step 1 below). ESC-50 is licensed CC BY-NC 3.0; cite both datasets if you reuse them.

## 1. Setup

Requires Python 3.11 or 3.12 (3.10 works after `pip install tomli`), Git, and ~5 GB of free disk.

```bash
git clone <this repo> mmdb && cd mmdb
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

mkdir -p data && cd data
git clone https://github.com/jordan-bird/Scene-Classification-Images-and-Audio.git   # ~3.3 GB
git clone https://github.com/karolpiczak/ESC-50.git                                   # ~0.8 GB
cd ..
```

If you put the datasets somewhere else, edit `[media_roots]` in `config.toml`. Activate the virtual environment (`source .venv/bin/activate`) in every new terminal.

## 2. Build the database

```bash
python scripts/ingest.py --fresh       # load both datasets, compute embeddings (~1-4 min, cached afterwards)
python scripts/build_indexes.py        # B+ trees, hash/tag indexes and planner statistics (~1 s)
python scripts/build_ann.py            # HNSW + IVF-Flat for each vector collection (~5-10 s)
python scripts/stats.py                # should report 36,504 objects and a 2,989-page catalog
python -m pytest -q                    # should report 83 passed
```

## 3. Query it

### Sightline, the visual viewer

```bash
python -m mmdb.web                     # opens http://localhost:8513 on the beach similarity example
```

Type a query, click an example, or build one from the **filter sidebar on the right**. The sidebar has an Images/Audio switch and lists every value in the dataset with its count: scenes such as river, ESC-50 sounds such as dog, cameras, videos and tags. Search it ("dog", "river", "drone"), then click a value or press Enter to add it as a filter. Click a value again to remove it. The query box updates as you go, so you can see the query being built, and anything you type shows up as filters too.

Results come first, under a one-line summary (plan, time, pages read, vectors compared). **How it ran ↓** jumps to the details below them. Sightline shows:
- the selected images, numbered by similarity, with scores
- ESC-50 clips as a spectrogram (matched second outlined) with a play button
- scene audio as its video frame plus the audio features that were compared, with a **Play** button (see below)
- each plan step with its row count, the pages and vectors the query touched, and the plans the planner rejected
- **a page-access map:** all 2,989 catalog pages as a grid, lit where this query read them. A full scan fills the grid; an index lookup lights a few squares
- **a selectivity chart:** the planner's cost curves for this query's two competing strategies (index vs scan, or filter-first vs vector-first) with the benchmark measurements as dots. Drag the slider to see where the winner flips

**Why aren't all the dogs at the top?** Similarity search ranks by the audio embedding, not by label. Our audio vectors are averaged MFCCs, which describe timbre and loudness over time rather than "what made the sound", so a single bark sits close to clock ticks and sipping. Only 23% of a clip's 10 nearest neighbours share its category (chance is 2%). To get only dogs, add the filter: `FIND AUDIO WHERE category = 'dog' SIMILAR TO 'audio/1-100032-A-0.wav' LIMIT 8`. The object you searched with is marked **Your query** (score 1).

**Page counts.** "Catalog pages read" counts distinct pages. The engine also reports page *requests*: an index path that fetches 4,160 records stored on 350 pages makes 4,160 requests but reads 350 pages. When a query needs more pages than a buffer pool holds, disk reads can exceed distinct pages (the `object_id` index has 84 pages and a 64-page pool, so vector-first's random lookups re-read some).

**Scene audio playback.** The scene dataset has no recordings, only 104 MFCC numbers per second. **Play** rebuilds an approximate sound from those numbers (`mmdb/embed/sonify.py`, an inverse MFCC transform), using this second plus up to 2 s either side from the same video. You hear the overall tone (hiss, hum, crowd noise), not voices or pitch. ESC-50 clips play their real recordings.

Click an image to enlarge it, or **Find similar** to search from it. Stop it with Ctrl+C.

### The `db>` shell

```bash
python -m mmdb.cli                     # interactive prompt; \help lists commands
python -m mmdb.cli -f demo.mmql        # run every representative query
python -m mmdb.cli -c "GET 513"        # run one query
```

Shell commands: `\stats` (objects, vectors, pages), `\indexes` (every index and its size), `\cold` (empty the buffer pools for cold-cache timing), `\plan on|off`, `\open <id>` (where an object's file is), `\run <file>`, `\help`, `\q`.

### Representative queries

```sql
-- point lookup (hash index on object_id)
GET 513
FIND OBJECT WHERE object_id = 513

-- structured metadata: the planner picks full scan, index lookup or index intersection
FIND IMAGE WHERE camera = 'drone' AND capture_time >= '2026-01-01' LIMIT 20
FIND IMAGE WHERE capture_time BETWEEN '2025-06-03' AND '2025-06-04' LIMIT 20      -- B+ tree range
FIND IMAGE WHERE tags CONTAINS 'vehicle' AND scene = 'CITY' LIMIT 10               -- tag index
FIND IMAGE WHERE source_video = 'river3' USING SCAN                                -- force a full scan to compare

-- similarity: by media file, by stored object id, or by raw vector
FIND IMAGE SIMILAR TO 'images/beach/beach73.png' LIMIT 10                          -- HNSW
FIND IMAGE SIMILAR TO 'images/beach/beach73.png' USING EXACT LIMIT 10
FIND AUDIO SIMILAR TO 'audio/1-100032-A-0.wav' LIMIT 5
FIND AUDIO WHERE category = 'dog' SIMILAR TO 'audio/1-100032-A-0.wav' BY SEGMENT LIMIT 5
FIND AUDIO SIMILAR TO 513 LIMIT 5                                                  -- the audio paired with image 513

-- hybrid: the planner picks filter-first or vector-first; EXPLAIN shows why
FIND IMAGE WHERE source_video = 'river3' SIMILAR TO 513 LIMIT 10                   -- selective: filter-first
EXPLAIN FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 LIMIT 10                 -- broad: vector-first
FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 USING FILTER_FIRST LIMIT 10
FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 USING VECTOR_FIRST LIMIT 10
-- the planner's blind spot: 513's neighbours are its own (non-drone) beach frames, so vector-first needs 2 rounds
FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 USING VECTOR_FIRST LIMIT 10
```

**Query syntax.** The full grammar is in `mmdb/query/parser.py` and `DESIGN_NOTES.md` §22.
- Predicates are combined with `AND` and use `=`, `!=`, `<`, `<=`, `>`, `>=`, `CONTAINS` and `BETWEEN … AND …`.
- `SIMILAR TO` takes a file path (absolute, or relative to a dataset folder), a stored object id, or a vector `[0.1, …]`.
- `USING` forces a strategy: `SCAN`, `INDEX`, `EXACT`, `HNSW`, `IVF`, `FILTER_FIRST` or `VECTOR_FIRST`.
- `timestamp` is accepted as another name for `capture_time`.
- Label values ignore case: `scene = 'river'` and `category = 'Dog'` work.

**Searchable attributes:**
- every object: `object_id`, `media_type`, `size`, `capture_time`, `tags`
- scene frames and clips: `scene`, `environment`, `source_video`, `offset_sec`
- images only: `camera`, `width`, `height`
- audio: `duration`, `speaker`
- ESC-50 clips: `category`, `major_category`, `fold`

## 4. Reproduce the evaluation

```bash
python scripts/evaluate.py             # every benchmark, then the figures (~12-15 min)
python scripts/check_numbers.py        # checks every displayed and documented number (~1 min) -> results/number_check.md
```

| Step | Writes | Measures |
|---|---|---|
| `bench_index.py` | `results/index_bench.*` | index lookup vs full scan: pages, p50/p95, cold and warm cache |
| `bench_vector.py` | `results/vector_*.*` | exact vs HNSW/IVF (Recall@10, latency, vectors compared, size, build time), scaling to 400k, segment granularity |
| `bench_hybrid.py` | `results/hybrid_bench.*` | filter-first vs vector-first vs the planner across 8 selectivities |
| `bench_buffer.py` | `results/buffer_bench.*` | index buffer pool size (16–256 pages) vs disk reads and hit ratio |
| `bench_samevideo.py` | `results/samevideo_bench.*` | similarity quality and HNSW recall with and without the query's own video |
| `make_charts.py` | `results/figures/*.png`, `results/summary.md` | report figures and the results table |

All timings are single-threaded. The committed results came from a 2-core cloud VM, so your milliseconds will differ. Page counts, recall and vectors compared will match.

## 5. Report and demo

- `report/report.pdf` is the 8-page report. Its text is in `report/report.md`.
- To rebuild the PDF, for example to put the team's names on it:
  ```bash
  pip install markdown playwright && playwright install chromium     # once
  python report/build_pdf.py --author "Name One, Name Two"
  ```
- `DEMO_SCRIPT.md` has step-by-step directions for the 8–12 minute demo video: setup, recording, what to click and what to say. `demo.mmql` holds its queries.
- **Demo video:** _add the link here once it's uploaded._

## 6. Configuration

Everything tunable is in `config.toml`:
- dataset paths
- buffer pool size
- which attributes are indexed, and how
- HNSW and IVF parameters
- the planner's cost constants

When you change something, see the "When to rebuild what" table in [`docs/OVERVIEW.md`](docs/OVERVIEW.md#7-when-to-rebuild-what). For **better image embeddings**, run `pip install torch open_clip_torch`, set `image = "clip"` under `[embedding]`, then rerun `ingest.py --fresh`, `build_indexes.py` and `build_ann.py`.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `No module named …` | The virtual environment isn't active: `source .venv/bin/activate` |
| `already has a catalog` | Add `--fresh` to the ingest command |
| `faiss-cpu` won't install | Use Python 3.11 or 3.12, then recreate `.venv` |
| pytest errors inside `data/ESC-50` | Run `python -m pytest -q`; `pytest.ini` limits it to `tests/` |
| Sightline shows an old version | The old process is still running: `lsof -ti :8513 \| xargs kill`, or use `--port 8600` |
| Scene audio sounds like noise | Expected: it is rebuilt from 104 numbers per second, since the dataset has no recordings. ESC-50 clips are real recordings |
| `No module named tomllib` | You are on Python 3.10: `pip install tomli` |

## 8. Repository layout

```
README.md                 this file
docs/OVERVIEW.md          how it all works, what to expect, what's left
DESIGN_NOTES.md           every design decision: choice, alternative, tradeoff, measurement
DEMO_SCRIPT.md            outline for the demo video
demo.mmql                 representative queries, in demo order
config.toml               configuration (paths, indexes, ANN parameters, planner constants)
requirements.txt          Python dependencies
mmdb/storage/             pages + buffer pool, catalog, vector files, media references
mmdb/index/               our B+ tree and hash/tag index, index manager
mmdb/vector/              exact scan, FAISS HNSW / IVF-Flat integration, vector engine
mmdb/query/               parser, statistics, cost-based planner + executor
mmdb/embed/               image (handcrafted / CLIP) and audio (MFCC) features
mmdb/db.py                Database facade (get / insert / delete keep every structure consistent)
mmdb/cli.py               db> shell
mmdb/web.py               Sightline viewer
scripts/                  ingest, build, benchmarks, charts
tests/                    unit tests (83)
results/                  benchmark output, figures, summary table
report/                   report text, PDF builder, report.pdf
data/, db/                datasets and built database: local only, not in git
```

## Credits

CPSC 513 final project, Chapman University, Fall 2026. Datasets: Bird et al., *Scene Classification: Images and Audio*; Piczak, *ESC-50*. ANN structures from [FAISS](https://github.com/facebookresearch/faiss). AI coding tools were used during development, as the course policy permits; the design decisions and their justification are documented in `DESIGN_NOTES.md` and the report.
