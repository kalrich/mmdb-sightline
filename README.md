<h1 align="center">mmdb</h1>

<p align="center">
  <b>A multimodal database engine for images and audio</b><br>
  Page-based storage · our own B+ tree and hash index · exact and approximate vector search · a cost-based planner for hybrid queries
</p>

<p align="center">
  <img alt="Python 3.10 to 3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB">
  <img alt="Tests: 83 passing" src="https://img.shields.io/badge/tests-83%20passing-2ea44f">
  <img alt="Number audit: 62 of 62" src="https://img.shields.io/badge/number%20audit-62%2F62-2ea44f">
  <img alt="ANN: FAISS HNSW and IVF" src="https://img.shields.io/badge/ANN-FAISS%20HNSW%20%7C%20IVF-eb6834">
  <img alt="CPSC 513" src="https://img.shields.io/badge/CPSC%20513-Chapman%20University-a50034">
</p>

<p align="center">
  <a href="https://drive.google.com/drive/folders/1jL_Wn_MSc68rcO5tcr4JHGxL6psD6AWZ?usp=sharing"><b>Demo videos</b></a> ·
  <a href="report/report.md"><b>Report</b></a> ·
  <a href="docs/OVERVIEW.md"><b>Overview</b></a> ·
  <a href="DESIGN_NOTES.md"><b>Design notes</b></a> ·
  <a href="results/summary.md"><b>Results</b></a>
</p>

---

**mmdb** is our CPSC 513 (Database Systems Implementation) final project: a small database engine that stores, indexes and queries **36,504 images and audio clips**. It answers structured metadata queries, exact and approximate similarity search, and **hybrid queries** that combine the two. A cost-based planner decides how each query runs, and every access path reports what it cost in pages read and vectors compared.

```sql
db> FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 LIMIT 12
-- vector-first (HNSW): ~5.7 ms estimated vs ~20 ms for filter-first, 1 round
```

> **Demo video:** [watch the recorded walkthrough on Google Drive](https://drive.google.com/drive/folders/1jL_Wn_MSc68rcO5tcr4JHGxL6psD6AWZ?usp=sharing): Kalin Richardson and Vanessa Sullivan show the catalog, a point lookup, index vs full scan, exact vs approximate search, audio search, and filter-first vs vector-first hybrid queries in Sightline.

## Sightline: visual query explorer for the mmdb engine

**Sightline** runs queries against the engine in the browser and shows the results next to *how* the engine found them: the plan it chose, the pages it read, and the strategies it rejected.

<p align="center">
  <img src="docs/images/sightline.jpg" alt="Sightline showing a beach image similarity search: 12 beach frames ranked by score, with the filter sidebar on the right" width="100%">
</p>

| | |
|---|---|
| **Results first** | Images ranked by similarity with scores; ESC-50 clips as spectrograms with the best-matching second outlined; scene audio as its video frame with a **Play** button |
| **Filter sidebar** | Every value in the dataset with its count (scenes, sounds, cameras, videos, tags). Search it, click to filter, and watch the query build itself |
| **How it ran** | Each plan step with real row counts, pages read, vectors compared, and the cost of every plan the planner considered |
| **Page map** | All 2,989 catalog pages as a grid, lit where the query read them: a full scan fills it, an index lookup lights a few squares |
| **Selectivity chart** | The planner's cost curves for the query's two competing strategies, with measured benchmark points; drag the slider to see where the winner flips |

<p align="center">
  <img src="docs/images/sightline-how-it-ran.png" alt="Sightline's How this query ran panel: plan steps, pages and vectors touched, planner alternatives, the catalog page map and the selectivity chart" width="88%">
</p>

```bash
python -m mmdb.web          # opens http://localhost:8513
```

## What we built

| Component | Implementation |
|---|---|
| **Storage** | Our own slotted 8 KB page file and LRU buffer pool that counts every page read. Large media stays on disk; tiny audio payloads are stored inline; embeddings live in separate matrix files. |
| **Traditional indexes** | Our own disk-based **B+ tree** for time and duration ranges, and a **hash index** that doubles as an inverted tag index. |
| **Vector search** | **Exact search** (the baseline and ground truth) plus FAISS **HNSW** and **IVF-Flat**, integrated with the catalog. Audio is searchable by whole clip or by 1-second segment. |
| **Query language** | `FIND … WHERE … SIMILAR TO … LIMIT k`, `GET id`, `EXPLAIN`, and `USING` hints that force a strategy. Hand-written parser. |
| **Planner** | Per-media-type statistics and a cost model calibrated from our own benchmarks. Chooses among full scan, index lookup, index intersection, exact scan, ANN, **filter-first** and **vector-first**. |
| **Interfaces** | A `db>` shell and **Sightline**. |
| **Evaluation** | A benchmark for every comparison in the spec, figures, an 8-page report, 83 unit tests, and `scripts/check_numbers.py`, which re-derives every reported number from the database. |

<p align="center">
  <img src="results/figures/fig0_architecture.png" alt="mmdb architecture: parser, planner and executor over our B+ tree and hash index, exact scan and FAISS ANN, on top of the page-based storage layer" width="70%">
</p>

## Results at a glance

| Question | Answer |
|---|---|
| **Point lookup** | Our hash index answers in **2 page reads (0.04 ms)**, against a 2,989-page scan (~260 ms) |
| **When does an index beat a scan?** | Below ~5% selectivity, by **30–290×**; at 100% the scan is ~10% faster |
| **Exact vs HNSW, 17k images** | HNSW: **0.12 ms** at Recall@10 = **0.9995**, comparing 421 vectors instead of 17,252 |
| **At 400k vectors** | Exact search takes 39 ms; HNSW stays near 1 ms (**37× faster**) but takes 19× longer than IVF to build |
| **Hybrid queries** | Filter-first wins below ~5% selectivity, vector-first above ~14%; the planner picked the faster one for **7 of 8 filters** |
| **Index buffer pool** | The 84-page `object_id` index thrashes a 64-page pool (~423 disk reads per vector-first query); at 96+ pages each page is read once |
| **Near-duplicate frames** | 94% of an image's top 10 come from its own video; excluding it, same-scene precision drops from 0.96 to 0.37 (chance 0.16) |

<p align="center">
  <img src="results/figures/fig4_hybrid.png" alt="Hybrid query latency against filter selectivity: filter-first wins for selective filters, vector-first for broad ones" width="88%">
</p>

The full analysis is in the [report](report/report.md) and [`DESIGN_NOTES.md`](DESIGN_NOTES.md); all tables are in [`results/summary.md`](results/summary.md).

## Datasets

The datasets (~5 GB) and the built database are not in this repo; each copy is downloaded and built locally (below).

| Dataset | What we use | Objects |
|---|---|---|
| [**Scene Classification: Images and Audio**](https://github.com/jordan-bird/Scene-Classification-Images-and-Audio) (Bird et al.) | 256×256 frames, one per second of video, with the 104 MFCC audio features for that second; scene and indoor/outdoor labels | 17,252 images + 17,252 audio clips |
| [**ESC-50**](https://github.com/karolpiczak/ESC-50) (Piczak) | 5-second WAV clips of environmental sounds in 50 categories (CC BY-NC 3.0) | 2,000 clips (9,167 non-silent 1-second segments) |

## Getting started

Requires **Python 3.10–3.13**, Git, and about 5 GB of free disk. Tested from a fresh clone on macOS and Linux; the same steps work on Windows with the commands noted below.

**1. Install**

```bash
git clone https://github.com/kalrich/mmdb-sightline.git && cd mmdb-sightline
python3 -m venv .venv                  # Windows: py -3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

mkdir -p data && cd data
git clone https://github.com/jordan-bird/Scene-Classification-Images-and-Audio.git
git clone https://github.com/karolpiczak/ESC-50.git
cd ..
```

**2. Build the database** (about 5 minutes; embeddings are cached afterwards)

```bash
python scripts/ingest.py --fresh       # load both datasets and compute embeddings
python scripts/build_indexes.py        # B+ trees, hash and tag indexes, planner statistics
python scripts/build_ann.py            # HNSW and IVF-Flat for each vector collection
python scripts/stats.py                # 36,504 objects, 2,989-page catalog
python -m pytest -q                    # 83 passed
```

**3. Query it**

```bash
python -m mmdb.web                     # Sightline at http://localhost:8513
python -m mmdb.cli                     # db> shell
python -m mmdb.cli -f demo.mmql        # run every representative query
```

Shell commands: `\stats` · `\indexes` · `\cold` (empty the buffer pools for cold-cache timing) · `\plan on|off` · `\open <id>` · `\run <file>` · `\help` · `\q`

## Query language

```sql
-- point lookup (hash index on object_id)
GET 513

-- structured metadata: full scan, index lookup or index intersection
FIND IMAGE WHERE camera = 'drone' AND capture_time >= '2026-01-01' LIMIT 20
FIND IMAGE WHERE capture_time BETWEEN '2025-06-03' AND '2025-06-04' LIMIT 20   -- B+ tree range
FIND IMAGE WHERE tags CONTAINS 'vehicle' AND scene = 'CITY' LIMIT 10            -- tag index
FIND IMAGE WHERE source_video = 'river3' USING SCAN                             -- force a full scan

-- similarity: by media file, by stored object id, or by raw vector
FIND IMAGE SIMILAR TO 'images/beach/beach73.png' LIMIT 10                       -- HNSW
FIND IMAGE SIMILAR TO 'images/beach/beach73.png' USING EXACT LIMIT 10
FIND AUDIO WHERE category = 'dog' SIMILAR TO 'audio/1-100032-A-0.wav' BY SEGMENT LIMIT 5
FIND AUDIO SIMILAR TO 513 LIMIT 5                                               -- the audio paired with image 513

-- hybrid: the planner picks filter-first or vector-first
FIND IMAGE WHERE source_video = 'river3' SIMILAR TO 513 LIMIT 10                -- selective: filter-first
EXPLAIN FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 LIMIT 10              -- broad: vector-first
FIND IMAGE WHERE camera = 'drone' SIMILAR TO 8243 USING FILTER_FIRST LIMIT 10
FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 USING VECTOR_FIRST LIMIT 10    -- the planner's blind spot
```

<details>
<summary><b>Syntax and searchable attributes</b></summary>

<br>

- Predicates combine with `AND` and use `=`, `!=`, `<`, `<=`, `>`, `>=`, `CONTAINS` and `BETWEEN … AND …`.
- `SIMILAR TO` takes a file path (absolute, or relative to a dataset folder), a stored object id, or a vector `[0.1, …]`.
- `USING` forces a strategy: `SCAN`, `INDEX`, `EXACT`, `HNSW`, `IVF`, `FILTER_FIRST` or `VECTOR_FIRST`.
- `EXPLAIN` shows the plan and the rejected alternatives without running the query.
- `timestamp` is another name for `capture_time`, and label values ignore case (`scene = 'river'`, `category = 'Dog'`).
- The full grammar is in `mmdb/query/parser.py` and `DESIGN_NOTES.md` §22.

| Objects | Attributes |
|---|---|
| Every object | `object_id`, `media_type`, `size`, `capture_time`, `tags` |
| Scene frames and clips | `scene`, `environment`, `source_video`, `offset_sec` |
| Images | `camera`, `width`, `height` |
| Audio | `duration`, `speaker` |
| ESC-50 clips | `category`, `major_category`, `fold` |

</details>

<details>
<summary><b>How to read the numbers</b></summary>

<br>

- **Pages read** counts distinct pages. The engine also reports page *requests*: an index path that fetches 4,160 records stored on 350 pages makes 4,160 requests but reads 350 pages. When a query needs more pages than a buffer pool holds, disk reads can exceed distinct pages.
- **Similarity ranks by embedding, not by label.** Our audio vectors are averaged MFCCs, which capture timbre and loudness rather than what made the sound, so a bark can sit near a clock tick: 23% of a clip's 10 nearest neighbours share its category, against 2% by chance. Add a filter (`WHERE category = 'dog'`) to restrict the results. The object you searched with is marked **Your query**.
- **Scene audio playback.** The scene dataset has no recordings, only 104 MFCC values per second. Sightline's **Play** button rebuilds an approximate sound from them by inverting the MFCC pipeline (`mmdb/embed/sonify.py`), using that second and up to 2 s either side. ESC-50 clips play their original recordings.
- **Timings vary by machine.** Our results came from a single-threaded run on a 2-core cloud VM. Page counts, recall and vectors compared are the same everywhere.

</details>

## Reproducing the evaluation

```bash
python scripts/evaluate.py             # every benchmark, then the figures (12–15 min)
python scripts/check_numbers.py        # re-derive every reported number (~1 min) -> results/number_check.md
```

| Benchmark | Writes | Measures |
|---|---|---|
| `bench_index.py` | `results/index_bench.*` | Index lookup vs full scan: pages, p50/p95, cold and warm cache |
| `bench_vector.py` | `results/vector_*.*` | Exact vs HNSW and IVF (Recall@10, latency, vectors compared, size, build time), scaling to 400k, segment granularity |
| `bench_hybrid.py` | `results/hybrid_bench.*` | Filter-first vs vector-first vs the planner across 8 selectivities |
| `bench_buffer.py` | `results/buffer_bench.*` | Index buffer pool size (16–256 pages) vs disk reads and hit ratio |
| `bench_samevideo.py` | `results/samevideo_bench.*` | Similarity quality and HNSW recall with and without the query's own video |
| `make_charts.py` | `results/figures/`, `results/summary.md` | Report figures and the results tables |


<details>
<summary><b>Configuration</b></summary>

<br>

Everything tunable is in `config.toml`: dataset paths, buffer pool sizes, which attributes are indexed and how, HNSW and IVF parameters, and the planner's cost constants. See "When to rebuild what" in [`docs/OVERVIEW.md`](docs/OVERVIEW.md#7-when-to-rebuild-what) after a change.

For semantic image embeddings, run `pip install torch open_clip_torch`, set `image = "clip"` under `[embedding]`, then rerun `ingest.py --fresh`, `build_indexes.py` and `build_ann.py`.

</details>

<details>
<summary><b>Troubleshooting</b></summary>

<br>

| Problem | Fix |
|---|---|
| `No module named …` | The virtual environment isn't active: `source .venv/bin/activate` |
| `No module named tomllib` | Python 3.10 with an old install: `pip install -r requirements.txt` again |
| Windows: "running scripts is disabled" when activating | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell |
| `already has a catalog` | Add `--fresh` to the ingest command |
| `faiss-cpu` won't install | Use Python 3.11 or 3.12, then recreate `.venv` |
| pytest errors inside `data/ESC-50` | Run `python -m pytest -q`; `pytest.ini` limits it to `tests/` |
| Sightline shows an old version | An old server is still running: `lsof -ti :8513 \| xargs kill`, or start on another port with `--port 8600` |
| The first query with a WAV file is slow | The audio library loads once (about 1 s); later queries are fast |

</details>

<details>
<summary><b>Repository layout</b></summary>

<br>

```
mmdb/storage/        pages and buffer pool, catalog, vector files, media references
mmdb/index/          our B+ tree and hash/tag index, index manager
mmdb/vector/         exact scan, FAISS HNSW / IVF-Flat integration, vector engine
mmdb/query/          parser, statistics, cost-based planner and executor
mmdb/embed/          image (handcrafted / CLIP) and audio (MFCC) features, scene-audio rebuild
mmdb/db.py           database facade: get / insert / delete keep every structure consistent
mmdb/cli.py          db> shell
mmdb/web.py          Sightline
scripts/             ingest, build, benchmarks, charts, number audit
tests/               unit tests (83)
results/             benchmark output, figures, summary tables
report/              the technical report (report.md)
docs/                OVERVIEW.md and README images
config.toml          configuration
demo.mmql            representative queries
DESIGN_NOTES.md      every design decision: choice, alternative, tradeoff, measurement
```

</details>

## Credits

CPSC 513 final project, Chapman University, Fall 2026.
Datasets: Bird et al., "Look and Listen: A Multi-modality Late Fusion Approach to Scene Classification for Autonomous Machines" (IROS 2020); Piczak, "ESC: Dataset for Environmental Sound Classification" (ACM Multimedia 2015). Full references are in the [report](report/report.md#references).
Approximate nearest-neighbour structures from [FAISS](https://github.com/facebookresearch/faiss).
AI coding tools were used during development, as the course policy permits; the design decisions and their justification are documented in `DESIGN_NOTES.md` and the report.
