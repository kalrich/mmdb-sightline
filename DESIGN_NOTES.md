# Design notes: decisions, alternatives and measurements

These notes record every design decision behind mmdb (spec §3–§10, §13): what was chosen, the alternative considered, the tradeoff, and where measured, the result. The report summarises them. Numbers come from the full ingest (`scripts/stats.py`).

## Dataset (spec §10)

| | Count | Notes |
|---|---|---|
| IMAGE objects | 17,252 | Scene dataset frames, 256×256 PNG, from 45 source videos |
| AUDIO objects (scene) | 17,252 | 1-second clips, 104 MFCC values each, paired 1:1 with an image via `pair_id` |
| AUDIO objects (ESC-50) | 2,000 | 5-second 44.1 kHz WAV files (9,167 non-silent one-second segments) |
| **Total objects** | **36,504** | modalities: image, audio |
| Embeddings | 45,671 | image 17,252 × 256; audio 19,252 × 104; audio segments 9,167 × 104 |
| Metadata | 618,568 attribute values | 25 attribute names, ~17 per object; catalog is 2,989 pages = 24.5 MB |
| Storage | 2.65 GB | external media 2,594 MB, catalog 24.5 MB, vectors 30.3 MB |

**Real attributes:** scene (9 classes), environment (indoor/outdoor), source_video, offset_sec; ESC-50 category (50), major_category (5), fold.
**Synthetic, seeded attributes** (the spec allows these): camera (assigned per source video, drawn with deliberately uneven odds from handheld 30% down to drone 8% so filters vary in selectivity; because videos differ in length the image shares come out phone 39%, handheld 24%, drone 13.6%, tripod 12%, bodycam 7%, dashcam 4%); capture_time (a random start date per video plus offset_sec, so frames from one video are consecutive in time); tags (scene-derived plus random `vehicle` / `person` / `animal`); speaker.

## Decisions

### 1. Where media payloads live
- **Chosen:** large payloads (PNG, WAV) stay as files on disk. The catalog stores `location = "<root>:<relative path>"`. Small payloads (the 104 MFCC values of a scene audio clip, 416 bytes) are stored **inline** in the catalog record (`location = "inline"`).
- **Alternative:** put every payload in the database (as blobs), or keep everything external.
- **Tradeoff:** a 100 KB PNG inside an 8 KB-page heap would need overflow pages and would make every catalog scan drag image bytes through the buffer pool. Inline storage for tiny payloads avoids one file open per object, at the cost of larger catalog records (scene audio records are about 3× larger than image records). The root-name indirection lets the dataset move by editing `config.toml` alone.

### 2. How metadata is physically stored
- **Chosen:** our own heap file of slotted 8 KB pages (`pages.py`). Each record is compact JSON and is addressed by RID = (page, slot). All page fetches go through an LRU buffer pool that counts logical page accesses, buffer hits and disk reads.
- **Alternative:** SQLite or another embedded DB.
- **Tradeoff:** our own pages let us measure what the spec asks for (page accesses for a full scan vs. an index lookup). Measured: full scan = 2,989 page reads; read by RID = 1. JSON records are flexible (images and audio have different attributes) but larger and slower to decode than a fixed binary schema. That is a candidate to revisit if scan cost dominates.

### 3. Embeddings stored separately from metadata
- **Chosen:** one float32 matrix file per collection (`image`, `audio`, `audio_seg`), with rows L2-normalised so cosine similarity = dot product. Catalog records store only `emb = [collection, row]`. Side arrays map row → object_id and hold a `live` flag.
- **Alternative:** store the vector inside each catalog record.
- **Tradeoff:** an exact vector scan becomes one contiguous matrix-vector product (memory-mapped, about 17.8 MB for images) and never touches metadata pages. The cost is a second structure to keep consistent, for example on deletes.

### 4. Granularity of audio (spec §9)
- **Scene audio:** each 1-second clip is its own object. That is the granularity the dataset ships with, and it pairs 1:1 with an image frame.
- **ESC-50:** 1 catalog object per 5-second clip, with **1 global embedding** (mean of its segments) in `audio` plus **5 segment embeddings** (1 second each) in `audio_seg`. The record's `segments` field gives the first row and count.
- **Tradeoff:** segments allow "which second matches?" queries. The cost is 4.6× more vectors (9,167 vs 2,000 rows), and segment hits must be mapped back to parent objects and de-duplicated. §20 measures the effect. `audio_segment_sec` in the config lets the experiment vary this.

### 5. Audio embedding
- **Chosen:** the scene dataset's own 104-d layout (8 overlapping 0.25 s windows × 13 MFCCs), reproduced for ESC-50 with librosa so both sources share one 104-d collection. Each source is z-scored per dimension with its own statistics, then L2-normalised.
- **Limitation:** our MFCC computation does not exactly match the original authors', so cross-source similarity (scene clip vs ESC-50 clip) is only approximate. Within each source it works: P@10 for the same ESC-50 category is 0.23 (chance 0.02).

### 6. Image embedding
- **Chosen for development:** a 256-d handcrafted feature: a 128-bin HSV colour histogram plus a 4×4-grid × 8-orientation gradient histogram, square-rooted. It needs no model download and takes about 5 ms per image.
- **Option:** CLIP ViT-B/32 (512-d), switched in `config.toml`. The spec (§15) says you do not need your own embedding model.
- **Quality:** for the handcrafted feature, P@10 for the same scene label is 0.38 when results from the query's own source video are excluded (chance 0.16).

### 7. Deletes
- **Chosen:** tombstones. The slot length is set to 0 in the page, and the vector row's `live` flag is set to False. Space is reclaimed by a later compaction (not yet implemented).
- **Tradeoff:** delete is O(1) and RIDs held by indexes stay valid. Scans skip dead slots, and space is wasted until compaction.

### 8. What is read before the payload
A query is answered from the catalog record (and vectors) alone: id, type, scene, camera, time, tags, size and location. The PNG or WAV is opened only when the user asks for the media itself. Inline scene audio is the exception: its features come back with the record.

### 9. Thumbnails, keyframes and previews
- **Chosen:** none are materialised.
- **Why:** scene images are already 256×256 (about 100 KB each), so a thumbnail would save little and would double the number of files to manage. The scene dataset is itself a set of keyframes: one frame extracted per second of video. For audio, the embedding (MFCC summary) is the only "preview" we need for querying.
- **Alternative / when it would change:** with full-resolution photos or real video files we would store a small JPEG thumbnail (and, for video, keyframes) next to each payload and reference it from the record. Result listings could then show media without decoding the original.

### 10. Caching strategy
- **Chosen:** one LRU buffer pool per page file (catalog heap, each index). The default is 256 pages = 2 MB, set by `buffer_pages` in `config.toml`. Writes are deferred until a dirty page is evicted or flushed.
- **Alternative:** rely only on the operating system's file cache, or keep the whole catalog in memory (it is only 24.5 MB).
- **Tradeoff:** an explicit pool lets us count disk reads vs buffer hits and run cold-cache experiments (`pool.clear()`), which is how the index evaluation is measured. With 2 MB the catalog (24.5 MB) does not fit, so a full scan is always mostly disk reads, while index root pages stay hot. That is the realistic case the spec wants us to reason about. Vector files are memory-mapped and cached by the OS instead, because exhaustive scans read them sequentially, and a page pool would only add copying.

### 11. External libraries (spec §6, §15)
| Library | Used for | Our own code instead |
|---|---|---|
| NumPy | vector maths, memory-mapped vector files | — |
| pandas | reading the dataset CSV during ingest only | — |
| Pillow | decoding PNGs | handcrafted image embedding |
| librosa, soundfile | decoding WAVs, MFCC computation | 104-d window layout, segmentation |
| open_clip + torch (optional) | CLIP image embeddings | — |
| faiss-cpu | HNSW and IVF-Flat ANN structures | row mapping, persistence, delete handling, parameter choice, evaluation |

The storage layer, catalog, buffer pool, B+ tree, hash index, query language, planner and evaluation are our own code. No database library (SQLite etc.) is used.

## Traditional indexes (spec §5)

Both structures are our own code (`mmdb/index/`). Neither uses a library. Each index is its own file of 8 KB pages behind its own LRU buffer pool, so a query's cost is measured in the same units as a catalog scan.

### 12. Which attributes are indexed, and with what

| Index | Attribute | Structure | Entries | Distinct | Pages | Shape | Build |
|---|---|---|---|---|---|---|---|
| pk_object_id | object_id | hash | 36,504 | 36,504 | 84 | 84 buckets, no overflow | 0.07 s |
| bt_capture_time | capture_time | B+ tree | 36,504 | 19,251 | 71 | height 2 | 0.09 s |
| bt_duration | duration | B+ tree | 19,252 | 2 | 38 | height 2 | 0.04 s |
| hx_camera | camera | hash | 17,252 | 6 | 34 | 6 buckets + 28 overflow | 0.03 s |
| hx_scene | scene | hash | 34,504 | 9 | 65 | 9 buckets + 56 overflow | 0.05 s |
| hx_source_video | source_video | hash | 34,504 | 45 | 90 | 45 buckets + 45 overflow | 0.05 s |
| hx_category | category | hash | 2,000 | 50 | 5 | 5 buckets | 0.00 s |
| tag_tags | tags (each tag) | hash (inverted) | 118,928 | 73 | 264 | 73 buckets + 191 overflow | 0.18 s |

All indexes together are about 5 MB. One catalog scan (0.44 s) collects the keys for all of them. Rebuild with `python scripts/build_indexes.py`.

**Why a B+ tree for capture_time and duration:** these get range predicates (`>=`, `BETWEEN`, `< 30`). A hash index cannot answer a range without probing every key. **Alternative:** a sorted array with binary search would be simpler and as fast to read, but every insert would shift on average half the array. The B+ tree splits one leaf instead.

**Why hash for object_id, camera, scene, source_video, category and tags:** these only get equality or `CONTAINS`. A hash lookup reads one bucket chain, with no root-to-leaf descent. **Alternative:** B+ trees on these columns would also support ordering and prefix search, but we never query them that way.

### 13. Page and node organisation
- **B+ tree:** one node = one page. A leaf holds up to 584 entries of (key int64, RID); an internal node holds up to 454 separators and 455 children. With ~36k entries the tree is only 2 levels, so any lookup reads 2 index pages. Duplicate keys are handled by making the RID part of the key: (key, page, slot) is unique, so an image and its paired audio clip (same capture_time) need no overflow lists, and a delete finds its exact entry. Bulk load packs leaves at 90% so later inserts don't split immediately. Leaves are written to consecutive pages and chained left to right for range scans.
- **Keys are encoded as int64:** time becomes Unix seconds and floats become ×1000, so every node uses one fixed-size entry format.
- **Hash index:** entries are (64-bit BLAKE2b hash, RID), 14 bytes each, 584 per page. The number of buckets is B = min(distinct keys, entries ÷ (584 × 0.75)). For object_id that gives about 75%-full buckets and a 1-page lookup. For low-cardinality attributes like camera it gives one bucket per value, whose overflow chain acts as that value's posting list.
- **Static vs dynamic hashing:** we chose static hashing with overflow chains over extendible or linear hashing. Data is bulk-loaded and rarely changes, so a fixed table is simpler. Heavy insert traffic would lengthen chains until a rebuild.
- **Deletes:** B+ tree deletes are lazy (the entry is removed from the leaf, with no merging), and hash deletes remove the entry in place. Underfull pages are tolerated, as many real systems do when deletes are rare.
- **Correctness:** randomised tests compare both structures against brute force across thousands of mixed inserts, deletes and range queries, including tiny node sizes that force many splits and a 7-level tree (`tests/test_indexes.py`).

### 14. Measured: index lookup vs full catalog scan (`scripts/bench_index.py`)
Setup: catalog of 36,504 objects in 2,989 pages, cold buffer pool, 5 runs per query, p50 latency. "Pages read" is distinct pages read from disk (catalog + index). Both paths re-check the predicate and return identical results.

| Query | Rows | Selectivity | Scan: pages / p50 | Index: pages / p50 | Speed-up |
|---|---|---|---|---|---|
| object_id = x (avg of 20) | 1 | 0.003% | 2,989 / 261 ms | 2 / 0.04 ms | ~6,569× |
| source_video = 'river3' | 108 | 0.3% | 2,989 / 248 ms | 11 / 0.8 ms | 292× |
| capture_time, 1-day window | 417 | 1.1% | 2,989 / 246 ms | 38 / 3.2 ms | 77× |
| tags CONTAINS 'animal' | 838 | 2.3% | 2,989 / 280 ms | 363 / 8.0 ms | 35× |
| capture_time, 30 days | 1,132 | 3.1% | 2,989 / 271 ms | 150 / 9.0 ms | 30× |
| camera = 'drone' | 2,340 | 6.4% | 2,989 / 249 ms | 410 / 23.4 ms | 11× |
| scene = 'CLASSROOM' | 5,506 | 15% | 2,989 / 262 ms | 487 / 43.8 ms | 6.0× |
| capture_time, 6 months | 7,725 | 21% | 2,989 / 247 ms | 744 / 60.0 ms | 4.1× |
| tags CONTAINS 'outdoor' | 21,922 | 60% | 2,989 / 324 ms | 1,874 / 230.8 ms | 1.4× |
| capture_time, everything | 36,504 | 100% | 2,989 / 268 ms | 3,060 / 292.7 ms | **0.9×** |

**What this shows (for the Results section):**
1. **Point lookups:** the hash index turns a 2,989-page scan into 2 page reads.
2. **Selectivity decides the winner.** The index wins by one to two orders of magnitude below ~5% selectivity, and the advantage shrinks steadily. At 100% the index path is **about 10% slower** than the scan (293 vs 268 ms), because it reads all the same catalog pages plus the index and makes one call per record. The planner should therefore use the index only when the estimated selectivity is low. The crossover is between 60% and 100% here.
3. **Clustering matters as much as selectivity.** Records were inserted video by video, so rows with the same scene, video or time are physically close. A 1-day window (417 rows) touches only 38 pages. Tag `animal` (838 rows, randomly assigned) touches 363 pages, about 2.3 rows per page instead of 11. Same index type, very different cost: this is the clustered vs unclustered index effect.
4. **Latency is dominated by record decoding,** not I/O, because the OS file cache is warm. A full scan spends most of its ~250–270 ms decoding 36k JSON records. That is why the page counts, not milliseconds, are the hardware-independent comparison, and why a binary record format is a possible future improvement.

## Vector search (spec §6, §9)

Code: `mmdb/vector/` (exact.py, ann.py, engine.py). Benchmarks: `scripts/bench_vector.py`, results in `results/vector_*.csv`. All timings are single-threaded, one query at a time, k = 10, 200 queries (100 for scaling). The query object is excluded from both the ground truth and the results.

### 15. Similarity metric
- **Chosen:** cosine similarity. Every vector is L2-normalised once at ingest, so cosine = inner product. Exact search is then one matrix-vector product, and FAISS can use its inner-product indexes directly.
- **Alternative:** Euclidean distance. On unit vectors it gives exactly the same ranking (‖a−b‖² = 2 − 2·a·b), so choosing between them is only a matter of convenience.
- **Why not raw dot product:** without normalisation, loud or high-contrast items with large norms would dominate every result regardless of content.

### 16. Exact search (baseline and ground truth)
`exact_search` compares the query against every live row, or against a candidate subset of rows (used by filter-first hybrid plans), and takes the top k with a partial sort. Deleted rows are masked out. Its cost is linear in the number of candidates. It is also the reference for every Recall@k number.

### 17. ANN structures and parameters
We use FAISS for the two ANN data structures (allowed by §6) and own the integration:
- which rows are indexed (live rows only)
- the FAISS-id → collection-row → object_id mapping
- persistence in `db/ann/`
- filtering of rows deleted after the build (we ask FAISS for k + #deleted results)
- parameter choice and measurement

| | HNSW (graph) | IVF-Flat (clustered lists) |
|---|---|---|
| Build parameters | M = 16 links/node, efConstruction = 200 | nlist = √N k-means cells (131 for images) |
| Query knob | efSearch (beam width) | nprobe (cells scanned) |
| Extra memory over raw vectors | +14% (graph links) | +1.5% (centroids) |
| Build time, 17k images | 2.7 s | 0.2 s |
| Updates | inserts are cheap; deletes need tombstones | inserts go to the nearest cell; centroids go stale |

- **Why both:** they sit at opposite ends of the build-cost vs query-cost tradeoff, which is the comparison §6 asks us to explain.
- **Why nlist = √N:** FAISS needs roughly ≥ 39 training points per centroid. 4√N triggered warnings at our size, and √N keeps each cell at about 130 vectors.
- **Default parameters** (config.toml): efSearch = 64 and nprobe = 8. Both give Recall@10 ≥ 0.99 on images.

### 18. Measured: exact vs ANN on the real collections (Experiment A)

| Collection | Method | p50 / p95 ms | Recall@10 | Candidates | Index MB | Build s |
|---|---|---|---|---|---|---|
| image (17,252 × 256) | exact scan | 1.03 / 1.16 | 1.0 | 17,252 | 17.7 | – |
|  | HNSW ef=16 | 0.08 / 0.13 | 0.992 | 190 | 20.1 | 2.7 |
|  | HNSW ef=64 | 0.12 / 0.19 | 0.9995 | 421 | 20.1 | 2.7 |
|  | IVF nprobe=1 | 0.07 / 0.11 | 0.851 | 181 | 17.9 | 0.2 |
|  | IVF nprobe=8 | 0.15 / 0.29 | 0.9945 | 1,353 | 17.9 | 0.2 |
| audio (19,252 × 104) | exact scan | 0.35 / 0.49 | 1.0 | 19,252 | 8.0 | – |
|  | HNSW ef=64 | 0.15 / 0.24 | 0.991 | 859 | 10.8 | 3.1 |
|  | IVF nprobe=1 | 0.06 / 0.11 | 0.521 | 173 | 8.2 | 0.1 |
|  | IVF nprobe=8 | 0.09 / 0.14 | 0.937 | 1,268 | 8.2 | 0.1 |
|  | IVF nprobe=32 | 0.17 / 0.25 | 0.988 | 4,675 | 8.2 | 0.1 |

(The full sweep has efSearch 10–256 and nprobe 1–32.)

**Findings:**
- **Fewer comparisons, high recall.** At equal recall (~0.99), HNSW compares the query against 2–3% of the collection, and IVF against 7–25%.
- **The data affects ANN accuracy.** Audio vectors are harder for IVF than image vectors: at nprobe=8, recall is 0.94 vs 0.995. The MFCC space is less clustered, so a query's true neighbours fall in more cells. Same index, different data, different accuracy.
- **At 17k vectors exact search already takes only about 1 ms,** so ANN saves little absolute time at this size. That is why we scale up (Experiment B).

### 19. Measured: scaling with N (Experiment B)
Real image vectors plus synthetic copies (each a real vector + Gaussian noise, σ = 0.15, re-normalised). The spec (§10) allows synthetic embeddings for scaling.

| N | Exact p50 | HNSW ef=64 p50 / recall / candidates | IVF nprobe=8 p50 / recall | HNSW build | IVF build |
|---|---|---|---|---|---|
| 17,252 | 0.85 ms | 0.12 ms / 1.000 / 432 | 0.15 ms / 0.996 | 2.7 s | 0.2 s |
| 50,000 | 4.98 ms | 0.20 ms / 0.999 / 461 | 0.30 ms / 0.995 | 11.4 s | 0.8 s |
| 100,000 | 9.46 ms | 0.30 ms / 1.000 / 454 | 0.47 ms / 0.999 | 28.3 s | 1.9 s |
| 200,000 | 18.48 ms | 0.44 ms / 0.989 / 533 | 0.76 ms / 1.000 | 58.0 s | 3.9 s |
| 400,000 | 38.83 ms | 1.06 ms / 0.992 / 559 | 1.24 ms / 1.000 | 132.6 s | 7.1 s |

**Findings:**
- **Exact search scales linearly:** 23× more vectors cost 46× more time, since the matrix stops fitting in CPU cache.
- **HNSW stays nearly flat:** the vectors it compares grow only from 432 to 559 (≈ log N), and latency grows 9×. At 400k it is **37× faster** than exact search with 0.99 recall.
- **IVF scans a fixed fraction:** nprobe/nlist of the data, which grows with √N (1,364 → 6,420 candidates).
- **HNSW buys query speed with build time:** its build grows superlinearly (133 s at 400k vs 7.1 s for IVF). For a frequently rebuilt index, IVF is the cheaper choice.
- **Caveat:** synthetic copies sit close to their originals, which makes neighbours unusually easy for IVF to find. Treat IVF recall at large N as optimistic.

### 20. Segment granularity, measured (Experiment C, spec §9)
ESC-50 indexed as 2,000 whole-clip vectors vs 9,167 one-second segment vectors (5 per clip, minus 833 silent seconds). We used exact search and 300 query clips, and measured precision@10 = the fraction of returned clips with the same category (chance 0.02) or major category (chance 0.20).

| Query | Index | Vectors | Vector MB | p50 ms | P@10 category | P@10 major |
|---|---|---|---|---|---|---|
| whole clip | whole-clip vectors | 2,000 | 0.83 | 0.17 | **0.203** | **0.399** |
| whole clip | segment vectors | 9,167 | 3.81 | 0.20 | 0.179 | 0.367 |
| 1-s sound | whole-clip vectors | 2,000 | 0.83 | 0.17 | 0.169 | 0.371 |
| 1-s sound | segment vectors | 9,167 | 3.81 | 0.28 | 0.17 | 0.366 |

**Findings:**
- **Segments cost more and didn't help here.** They need 4.6× the vectors and storage and add 20–65% latency, but category precision does not improve, even for 1-second query sounds.
- **Why:** ESC-50 clips are short and usually contain a single sound, so the clip average already represents the content well.
- **The real benefit is localisation:** a segment hit reports which second matched (`best_segment_start`), which a whole-clip vector cannot.
- **Extra cost:** results must be collapsed from segments back to clips (we fetch 5× k segment hits and de-duplicate).
- **When segments would win:** long recordings containing several different sounds, where averaging blurs them together.

### 21. Silent segments (found during testing)
About 9% of ESC-50 seconds are digital silence (padding). Every silent second has the same MFCC vector, so before the fix a dog-bark query returned silent seconds of sneezing and glass-breaking clips. We drop segments with RMS < 1e-4 (833 of 10,000), and exclude them from each clip's averaged vector, keeping at least one segment per clip. The record keeps `segments.silent_dropped`.

## Query language, planner and execution (spec §7, §8)

Code: `mmdb/query/parser.py`, `stats.py`, `engine.py`; shell: `mmdb/cli.py`; tests: `tests/test_query.py`.

### 22. Query language
A hand-written tokenizer and recursive-descent parser. The full EBNF is in the parser's docstring:

```
statement := [EXPLAIN] (find | get) [";"]
get       := GET INT
find      := FIND (IMAGE | AUDIO | OBJECT)
             [WHERE pred {AND pred}]
             [SIMILAR TO (STRING | INT | "[" NUMBER {"," NUMBER} "]") [BY (SEGMENT | CLIP)]]
             [USING hint {"," hint}]
             [LIMIT INT]
pred      := IDENT ("=" | "!=" | "<" | "<=" | ">" | ">=") literal
           | IDENT CONTAINS literal
           | IDENT BETWEEN literal AND literal
hint      := SCAN | INDEX | EXACT | HNSW | IVF | FILTER_FIRST | VECTOR_FIRST
```

**Additions beyond the spec's syntax, and why:**
- **SIMILAR TO takes an object id or a raw vector, not only a file.** That allows "more like this stored object" queries and testing without media files.
- **`BY SEGMENT`** exposes the segment granularity of §9.
- **`USING` hints** let experiments and the demo force each physical strategy on the same query.
- **`EXPLAIN`** prints the chosen plan with its cost estimates and the rejected alternatives.
- **Aliases:** `timestamp` is accepted for `capture_time`, so the spec's examples run unchanged.

**Semantics:**
- AND only, no OR (the spec requires only AND).
- A predicate on an attribute the object lacks is false, as with NULL in SQL.
- `=` on a list attribute means membership.
- Time literals are normalised, so '2026-01-01' means 2026-01-01T00:00:00.
- When SIMILAR TO names a stored object, that object is excluded from its own results. An object of the other media type is replaced by its paired object, which gives cross-modal search.

**Error handling:** errors point at the offending character with a caret, and conflicting hints are rejected at parse time.

### 23. Statistics (ANALYZE)
`build_indexes.py` also scans the catalog once and writes `db/stats.json`, with statistics kept **per media type**:
- For every attribute: non-null count and distinct count.
- **Most-common-value counts** (all values when there are ≤ 200 distinct), which covers camera, scene, source_video, category and tags.
- A **64-bucket equi-depth histogram** for numeric and time attributes.

**Why per media type:** camera exists only on images, so a whole-catalog estimate multiplied by the image fraction would be off by about 2×.

**Estimation rules:**
- `=`: MCV count, else (non-null − MCV total) / remaining distinct values.
- Ranges: histogram interpolation.
- `AND`: product of the individual selectivities (**independence assumption**; see §25).

### 24. Cost model and plan choice
Every candidate plan is costed in milliseconds as **estimated rows × per-operation constants**. The constants are calibrated from our own benchmarks and live in `config.toml [planner]`:

| Constant | Value | Source |
|---|---|---|
| full scan, per record | 0.0073 ms | 268 ms / 36,504 records (index_bench) |
| fetch by RID, per record | 0.0080 ms | 293 ms / 36,504 records, index path at 100% |
| one RID from an index | 0.0005 ms | index-only portion of index_bench |
| point lookup via pk | 0.04 ms | index_bench point lookups |
| one 256-d similarity | 0.00005 ms | 0.85–1.0 ms / 17,252 vectors (vector_configs), scaled by dim |
| one ANN search | 0.10 ms + 0.002 ms per requested neighbour | vector_configs, HNSW |

**Plans considered:**
- **Metadata-only queries:** full scan, single-index lookup (most selective indexable predicate), or index intersection (RID-set AND of every indexable predicate with < 25% selectivity). With a LIMIT, costs are scaled by the expected fraction read before stopping.
- **Vector-only queries:** exact scan below `ann_min_rows` = 5,000 vectors, otherwise HNSW. `USING EXACT` restores exactness.
- **Hybrid queries:**
  - filter-first cost = cheapest metadata access + candidates × similarity cost
  - vector-first cost = ANN(k′) + k′ × point-lookup cost, where k′ = 1.5 × k / selectivity
  - the cheaper plan wins

**Execution details:**
- **Index fetches:** index paths fetch records in page order, so each page is read once, and stop early at LIMIT.
- **Vector-first retries:** if fewer than k results pass the filter, k′ is multiplied by 4 and the search repeats. It stops once k pass or k′ covers the whole collection, so a filter that matches anything always returns results.

### 25. Measured: hybrid strategies (`scripts/bench_hybrid.py`, Figure 4)
Setup: 40 random query images per filter, k = 10, warm caches, single thread. Recall is measured against brute force over the objects that pass the filter.

| Filter | Selectivity | Filter-first p50 | Vector-first p50 | VF Recall@10 | VF rounds | Planner |
|---|---|---|---|---|---|---|
| source_video = 'river3' | 0.31% | 1.4 ms | 578 ms | 1.000 | 1.9 | filter-first ✓ |
| tags CONTAINS 'animal' | 2.4% | 10.3 ms | 69.4 ms | 1.000 | 1.6 | filter-first ✓ |
| capture_time in Q1 2025 | 3.8% | 14.9 ms | 56.1 ms | 1.000 | 2.3 | filter-first ✓ |
| source_video = 'beach4' | 4.9% | 15.7 ms | 153 ms | 1.000 | 3.0 | vector-first ✗ |
| camera = 'drone' | 13.6% | 26.5 ms | 12.0 ms | 1.000 | 2.1 | vector-first ✓ |
| scene = 'CLASSROOM' | 16.0% | 55.0 ms | 43.5 ms | 0.990 | 2.7 | vector-first ✓ |
| environment = 'indoor' (no index) | 36.5% | 298 ms | 5.4 ms | 0.995 | 2.3 | vector-first ✓ |
| tags CONTAINS 'outdoor' | 63.5% | 314 ms | 1.5 ms | 0.998 | 1.9 | vector-first ✓ |

**Findings:**
1. **The crossover sits between 5% and 14% selectivity.** Filter-first cost grows with the number of matching objects. Vector-first cost grows with 1/selectivity, since k′ ≈ k/selectivity neighbours must be fetched and tested. Far from the crossover, the wrong choice is 200–400× slower (river3: 578 vs 1.4 ms; outdoor tags: 314 vs 1.5 ms).
2. **Filter-first is always exact; vector-first is approximate.** Its recall stays ≥ 0.99, because growing k′ until k objects pass also covers most of the true answer.
3. **The planner chose the faster strategy for 7 of 8 filters.** The one miss (beach4) is caused by **correlation**, which the independence assumption ignores. A query image's nearest neighbours are mostly frames of its *own* video, which share its camera, scene and tags. So a filter that excludes the query's video passes far fewer neighbours than its global selectivity predicts. Vector-first then needs 2–3 rounds instead of 1 (mean rounds 1.6–3.0 in the table), and its latency has a long tail (camera = 'drone': p50 12 ms, p95 220 ms).
4. **Possible fixes:** estimate selectivity *within the query's neighbourhood* (sample the first ANN page before committing), or switch to filter-first after one failed round. Both are noted as future work.
5. **When there is no index, the scan dominates filter-first cost** (environment = 'indoor': 298 ms). Vector-first is then far better even at moderate selectivity. This is a direct argument for indexing the attributes used in hybrid filters.

### 26. Command-line shell
`python -m mmdb.cli` opens a `db>` prompt. Each query prints:
- a result table
- the plan, with estimated vs rejected costs
- one line of instrumentation: latency, catalog/index pages read (distinct) and page requests, disk reads, vectors compared, records examined, vector-first rounds, and time spent embedding a query file

Shell commands: `\cold` empties every buffer pool for cold-cache timing, `\indexes`, `\stats`, `\open <id>`, `\run <file>`. `demo.mmql` holds the representative queries, in demo order.

### 27. Measuring pages: requests, distinct pages, disk reads (found while auditing the viewer)
Every buffer-pool fetch is a page *request*. An index path fetches records in RID order, so a page holding several matches is requested once per record: `scene = 'BEACH' AND tags CONTAINS 'water'` makes 4,160 catalog requests but touches 350 distinct pages. The I/O counters now also record the set of pages touched (`IOStats.distinct_pages`), and the shell and Sightline report *pages read* = distinct pages. The benchmarks already reported cold-cache disk reads, which equal distinct pages (checked by `scripts/check_numbers.py`), so no published number changed.

Disk reads can exceed distinct pages when a buffer pool is smaller than the working set. The `object_id` hash index has 84 bucket pages and a 64-page pool; vector-first's hundreds of random id lookups evict pages that are needed again (166 disk reads for 84 pages cold, 128 warm). Alternative: give each index a pool sized to the index (84 pages = 0.7 MB). Tradeoff: more memory per index; we kept 64 pages so the published timings stay comparable, and report the effect instead.

Measured (`scripts/bench_buffer.py`, 40 vector-first drone queries, 75 distinct index pages each): index disk reads per query are 1,309 / 1,010 / 423 / 75 with 16 / 32 / 64 / 96+ pages cold, and 1,307 / 1,003 / 387 / 0 warm. 1,000 random `GET`s hit the pool 17% / 37% / 76% / 100% of the time (76% ≈ 64/84, as expected for uniform access). p50 latency moved only 10–12 ms because the OS file cache serves the re-reads; page counts are the portable measure.

### 28. Listening to scene audio without recordings
The scene dataset stores 13 MFCCs × 8 windows per second, not audio. Sightline rebuilds an approximate sound by inverting that pipeline (`mmdb/embed/sonify.py`): undo the cepstral lifter, inverse DCT to a log mel envelope, spread it over linear frequency, shape random-phase noise with it, and set each window's loudness from the stored log energy. Run back through the feature extractor, the rebuilt sound reproduces the stored spectral shape with 0.88–0.95 correlation. Pitch and phase were never stored, so voices and tones cannot come back. It is labelled as a reconstruction everywhere it appears. Alternative: show features only (the earlier design). Tradeoff: a clearly labelled approximation gives a listener the scene's texture, at the risk of being mistaken for the original, which the labels address.

## Near-duplicate frames (measured, report §5.5)
Consecutive frames of one video are near-duplicates: 94% of an image's exact top-10 neighbours come from its own video. `scripts/bench_samevideo.py` reports results both ways over 200 queries. All images: same-scene P@10 0.96, HNSW Recall@10 1.000, 426 vectors compared. Excluding the query's video (~600 frames): same-scene P@10 0.37 (chance 0.16), HNSW Recall@10 0.998 with 2,045 vectors compared, because the search must ask for k + the excluded frames.
