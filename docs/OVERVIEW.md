# Project overview: how mmdb works and what to expect

This is the guide for anyone joining the project. It explains what we built, how a query travels through the code, what you should see when you run it, and what is still left to do. For the reasoning behind each design decision, see [`DESIGN_NOTES.md`](../DESIGN_NOTES.md). For setup commands, see the [README](../README.md).

## 1. What this project is

The CPSC 513 final project asks for a small database engine for multimodal data. It has to store media and metadata, index both, answer metadata, similarity and hybrid queries, and show with measurements which physical design choices pay off. mmdb is that engine.

- **Data:** 17,252 video frames and 19,252 audio clips from two public datasets (36,504 objects in all), plus 45,671 embeddings.
- **Interfaces:** a query language (`FIND … WHERE … SIMILAR TO … LIMIT k`, `GET id`), a `db>` shell, and **Sightline**, a browser viewer.
- **Evaluation:** benchmarks for every comparison the spec asks for, the figures made from them, and a report.

| Spec deliverable | Where it is | Status |
|---|---|---|
| Working implementation | `mmdb/`, `scripts/` | Done, 83 tests passing; `scripts/check_numbers.py` passes 62 of 62 |
| Build/run instructions, dependencies, sample config | `README.md`, `requirements.txt`, `config.toml` | Done |
| README with representative queries | `README.md`, `demo.mmql` | Done |
| 6–8 page PDF report | `report/report.md` → `report/report.pdf` (8 pages) | Draft done; see §9 |
| Demo video (8–12 min) | `DEMO_SCRIPT.md` has the outline | **Not recorded yet** |

## 2. The big picture

```
 query text ──► Parser ──► Planner ──────────────► Executor ──► results + measurements
                (AST)      statistics + cost model     │
                           picks 1 of 7 strategies     │
                                                       ▼
           ┌────────────────── access methods ─────────────────────┐
           │ B+ tree (ours)   hash/tag index (ours)   exact scan   HNSW / IVF (FAISS) │
           └───────────────────────────────────────────────────────┘
                                                       ▼
           ┌────────────────────── storage ────────────────────────┐
           │ catalog: 8 KB slotted pages + LRU buffer pool (counts every page read)   │
           │ vectors: one float32 matrix per collection (image, audio, audio_seg)     │
           │ media: PNG / WAV files on disk, opened only when someone asks for them   │
           └───────────────────────────────────────────────────────┘
```

Three structures hold the data, each for one kind of access:

| What | Where it lives | Why |
|---|---|---|
| Metadata (one JSON record per object) | `db/catalog.heap`: our own page file | Lets us count page reads, so index and scan costs are comparable |
| Embeddings | `db/vectors/*.f32`: one matrix per collection | An exact search is one matrix product and never touches metadata |
| Images and WAV files | stay in `data/`; the record stores a path | Large files would bloat every scan |
| 1-second scene audio (104 numbers) | inline inside its catalog record | Smaller than the path that would point to it |

## 3. Follow one query through the code

Take `FIND IMAGE WHERE camera = 'drone' SIMILAR TO 513 LIMIT 10`.

1. **Parse** (`mmdb/query/parser.py`). The hand-written tokenizer and recursive-descent parser produce a `FindQuery`: media IMAGE, one predicate `camera = 'drone'`, similar to object 513, limit 10.
2. **Estimate** (`mmdb/query/stats.py`). The planner looks up `camera = 'drone'` in `db/stats.json`: 2,340 of 17,252 images, a selectivity of 13.6%.
3. **Plan** (`mmdb/query/engine.py`, `_plan_vector`). The planner costs both hybrid strategies with the constants in `config.toml [planner]`:
   - **Filter-first:** use the camera hash index to get 2,340 candidates, then compare the query with each. Estimate: about 20 ms.
   - **Vector-first:** ask HNSW for about 111 nearest neighbours (1.5 × 10 / 0.136), fetch their records, and keep the drones. Estimate: about 5 ms.

   Vector-first is cheaper on paper, so the planner picks it.
4. **Execute.**
   - Look up object 513's embedding: the `object_id` hash index (`mmdb/index/hashindex.py`) finds its record, and the record points to its row in `image.f32`.
   - Search HNSW (`mmdb/vector/ann.py`), fetch each candidate's record, and test `camera = 'drone'`.
   - If fewer than 10 pass, ask for 4× more neighbours and repeat. Here it takes 2 rounds, because 513's nearest neighbours are mostly from its own beach video, which wasn't filmed by a drone (only city and grocery-store videos were). The retries make it slightly *slower* than filter-first in practice (about 31 vs 27 ms): the planner's blind spot, which the demo shows on purpose. For image 8243, a Venice drone frame whose neighbours already pass the filter, vector-first finishes in one round in about 3 ms against about 20 ms.
5. **Report.** You get the rows plus measurements: latency, catalog and index pages read, vectors compared, rounds. `EXPLAIN` in front of any query shows the plan without running it.

The other strategies follow the same path:

- **Metadata-only queries** choose between a full scan, one index, or intersecting several indexes.
- **Similarity-only queries** choose between exact search and HNSW. Exact search is used below 5,000 vectors.
- **`GET id`** is always a hash-index lookup: 2 page reads.

## 4. Code map

| Area | Files | Our code or a library? |
|---|---|---|
| Pages, buffer pool, I/O counters | `mmdb/storage/pages.py` | Ours |
| Catalog (records, deletes) | `mmdb/storage/catalog.py` | Ours |
| Vector files | `mmdb/storage/vectors.py` | Ours (NumPy) |
| Media file references | `mmdb/storage/media.py` | Ours |
| B+ tree | `mmdb/index/btree.py` | Ours (required by spec §5) |
| Hash and tag index | `mmdb/index/hashindex.py` | Ours (required by spec §5) |
| Index build and maintenance | `mmdb/index/manager.py` | Ours |
| Exact vector search | `mmdb/vector/exact.py` | Ours |
| ANN indexes | `mmdb/vector/ann.py` | HNSW and IVF-Flat from FAISS; integration, deletes, parameters and measurement are ours |
| Query embedding, segment search | `mmdb/vector/engine.py` | Ours |
| Parser, statistics, planner, executor | `mmdb/query/` | Ours |
| Image and audio features | `mmdb/embed/` | Ours; uses Pillow and librosa for decoding |
| Shell / viewer | `mmdb/cli.py`, `mmdb/web.py` | Ours |
| Facade that keeps everything consistent | `mmdb/db.py` | Ours |

## 5. The data

| Object ids | What | Payload | Embedding |
|---|---|---|---|
| 1 – 17,252 | Scene video frames (IMAGE) | PNG in `data/Scene-Classification-…/images/` | 256-d colour + edge histogram |
| 17,253 – 34,504 | Scene audio, 1 second each (AUDIO) | **no sound file**: 104 MFCC numbers stored inline | the same 104 numbers, normalised |
| 34,505 – 36,504 | ESC-50 clips, 5 seconds each (AUDIO) | WAV in `data/ESC-50/audio/` | average of its non-silent 1-second segments, plus one vector per segment |

**Frames and their audio.** Each scene frame and its audio second share a `pair_id`. Image *i* pairs with audio *i + 17,252*. That pairing is what makes `FIND AUDIO SIMILAR TO 513` work.

**Real vs synthetic attributes.**
- Real: `scene`, `environment`, `source_video`, `offset_sec`, and ESC-50's `category`, `major_category` and `fold`.
- Synthetic, generated with a fixed seed so every rebuild matches (the spec allows this): `camera`, `capture_time` and extra `tags`.
- Cameras are assigned **per video**, drawn with uneven odds (from 30% for handheld down to 8% for drone) so filters vary in selectivity. Videos differ in length, so the actual image shares differ: phone 39%, handheld 24%, drone 13.6%, tripod 12%, bodycam 7%, dashcam 4%. Only city and grocery-store videos were filmed by a drone.

## 6. What to expect when you run it

| Step | Expect |
|---|---|
| `scripts/ingest.py --fresh` | About 1 minute on an Apple-silicon Mac, 3–4 minutes elsewhere. It ends with `done … -> …/db` |
| `scripts/build_indexes.py` | Under 1 s. Prints 8 indexes: `pk_object_id` is 84 buckets with no overflow; `bt_capture_time` has height 2 |
| `scripts/build_ann.py` | A few seconds. Prints HNSW and IVF for `image`, `audio` and `audio_seg` |
| `scripts/stats.py` | 36,504 objects, a catalog of 2,989 pages (24.5 MB), 2.65 GB in total |
| `python -m pytest -q` | 83 passed |
| `python -m mmdb.web` | Opens Sightline at `http://localhost:8513`, on the beach similarity example. The filter sidebar on the right lists every scene, sound, camera, video and tag value you can filter on |

**Gotchas:**

- **The datasets are not in this repo.** Clone them into `data/` (README step 1). `db/` is built locally and is not in git either.
- **Keep the virtual environment active.** A `No module named …` error almost always means it isn't. Run `source .venv/bin/activate`.
- **Scene audio has no recordings.** The dataset only ships 104 numbers per second. Sightline's **Play** button rebuilds an approximate sound from those numbers (inverse MFCC, `mmdb/embed/sonify.py`): it carries the overall tone, not voices or pitch. ESC-50 clips play their real recordings.
- **"Pages read" vs page requests.** Sightline and the shell show distinct pages read. Fetching 4,160 records that sit on 350 pages is 4,160 requests but 350 pages. The benchmarks report cold-cache disk reads, which equal distinct pages, so the report's page counts are already in these units.
- **Disk reads can exceed pages read.** The `object_id` index has 84 pages but a 64-page buffer pool. Vector-first does hundreds of random id lookups, so the pool evicts pages it needs again (166 disk reads for 84 pages). It's a real buffer-sizing effect worth mentioning in the demo; raising `buffer_pages` for indexes would remove it but means rerunning the benchmarks.
- **Scene frames and their audio are interleaved in the catalog.** Ingest wrote frame *i*, then audio *i*, video by video; ESC-50 clips fill the last pages (from page 2,875). The page-access map shows this.
- **Comparing scene audio with ESC-50 audio gives poor results.** The two sources were normalised separately. This is a documented limitation, not a bug.
- **The first query that uses a WAV file takes about 1 second** while librosa loads. Later ones are fast.
- **Sightline still showing an old version?** The old process is still running. Use `python -m mmdb.web --port 8600`, or stop it with `lsof -ti :8513 | xargs kill`.
- **Timings vary by machine.** Our numbers came from a 2-core cloud VM. Page counts, recall and vectors compared are the same everywhere; only milliseconds change.

## 7. When to rebuild what

| You changed… | Rerun |
|---|---|
| Nothing; you just want to query | nothing |
| `[indexes]` or `[planner]` in `config.toml` | `build_indexes.py` (planner constants need nothing) |
| `[ann]` parameters | `build_ann.py` |
| Embeddings (`image = "clip"`) or ingest code | `ingest.py --fresh`, then `build_indexes.py` and `build_ann.py` |
| Anything you want measured | `scripts/evaluate.py` (about 12–15 minutes), then rebuild the report PDF |

## 8. Headline results

From `results/summary.md`. The full tables are in the report and `DESIGN_NOTES.md`.

| Question | Answer |
|---|---|
| Is the hash index worth it for point lookups? | 2 page reads and 0.04 ms, against a 2,989-page scan at about 260 ms |
| When does an index beat a scan? | Below about 5% selectivity by 30–290×; at 100% the scan is about 10% faster |
| Exact vs approximate search, 17k images | HNSW: 0.12 ms at Recall@10 0.9995, comparing 421 vectors. Exact: 1.0 ms |
| As the collection grows to 400k vectors | Exact grows linearly to 39 ms; HNSW stays at about 1 ms (37× faster) but takes 133 s to build, against 7 s for IVF |
| Whole clips vs 1-second segments | Segments cost 4.6× the storage with no precision gain on ESC-50; they only tell you *which* second matched |
| Hybrid: filter-first or vector-first? | Filter-first below about 5% selectivity, vector-first above about 14%; the planner picked the faster one 7 times out of 8 |

## 9. What's left

- [ ] **Record the demo video** (8–12 minutes) using `DEMO_SCRIPT.md`. Sightline's page map and selectivity chart make the index and hybrid comparisons easy to show.
- [ ] Before submitting, run `python scripts/check_numbers.py` once more; it should report every check passing.
- [ ] **Put everyone's full names on the report:** `python report/build_pdf.py --author "Name One, Name Two"`.
- [ ] **Check the references** in `report/report.md`. They were written from memory; confirm the venue and year for Bird et al. in particular.
- [ ] **Review `DESIGN_NOTES.md` together.** Spec §14 says each of us must be able to explain and defend the design choices.
- [ ] Optional: switch to CLIP image embeddings and rerun the evaluation for more meaningful similarity results.

## 10. Where to read more

- [`README.md`](../README.md): setup, commands, query syntax
- [`DESIGN_NOTES.md`](../DESIGN_NOTES.md): every decision with the alternative considered, the tradeoff and the measurement (26 sections)
- [`report/report.md`](../report/report.md): the technical report
- [`DEMO_SCRIPT.md`](../DEMO_SCRIPT.md): demo outline
- [`results/summary.md`](../results/summary.md): the spec's results table and the workload table
