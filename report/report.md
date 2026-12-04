# mmdb: A Multimodal Database Engine for Images and Audio

Kalin Richardson and Vanessa Sullivan · CPSC-513 Database Systems Implementation · December 2026

mmdb stores 36,504 images and audio clips with their metadata and 45,671 embeddings, and answers metadata, similarity and hybrid queries through a cost-based planner. Its own hash index answers a point lookup in 2 page reads instead of a 2,989-page scan. HNSW search stays near 1 ms at 400,000 vectors, where exact search takes 39 ms. For hybrid queries, filter-first wins below about 5% selectivity and vector-first above about 14%, and the planner picked the faster strategy for 7 of 8 filters.

## 1. Introduction

Applications that collect images and audio need two kinds of question answered together: structured ones ("frames from the drone camera taken after January 1") and similarity ones ("sounds like this clip"). A relational system answers the first well and the second not at all. A vector index answers the second but cannot use a selective predicate to avoid work. This project builds a small database engine that does both and, more importantly, measures where each physical design choice pays off.

**System overview.** mmdb manages 17,252 images and 19,252 audio clips drawn from two public datasets, Scene Classification: Images and Audio [1] and ESC-50 [2]. Each object has a catalog record (identifier, media type, location, size, capture time, at least three further attributes) and one or more embeddings. A small textual language (`FIND … WHERE … SIMILAR TO … LIMIT k`, `GET id`) is parsed, planned against catalog statistics with a calibrated cost model, and executed by one of seven physical strategies.

**Design goals.**

1. Every access path is measurable in hardware-independent units (pages read, vectors compared), not only milliseconds.
2. The traditional index structures are our own code, and they live on the same 8 KB pages as the catalog so their cost is comparable to a scan.
3. The planner chooses between strategies with a cost model whose constants come from our own measurements, and explains its choice.
4. Large media stays out of the database. Queries are answered from metadata and vectors, and the payload is opened only on request.

**Contributions.**

- A page-based storage layer: slotted heap file, LRU buffer pool with I/O counters, inline storage for small payloads, external references for large ones.
- A disk-resident B+ tree (range predicates) and a static hash index that doubles as an inverted tag index, both verified against brute force.
- Exact vector search plus FAISS [4] HNSW [3] and IVF-Flat [5] integrated with the catalog, deletes and segment-level audio search.
- A cost-based planner with per-media-type statistics that chooses among full scan, index lookup, index intersection, exact scan, ANN, and the two hybrid strategies filter-first and vector-first.
- An evaluation of four questions: index vs scan across selectivity, exact vs approximate retrieval as N grows to 400,000, whole-clip vs segment indexing, and filter-first vs vector-first for hybrid queries.

## 2. System Design

mmdb is a layered engine: a query is parsed, planned, and executed through two families of access methods over one storage layer (Figure 0).

![Figure 0. mmdb architecture.](../results/figures/fig0_architecture.png)

**Figure 0.** Architecture. Our own code: everything except the two ANN structures (FAISS), media decoding and MFCC computation.

### 2.1 Storage model

The central decision is where each kind of data lives, chosen by size and access pattern.

| Data | Where it lives | Why | Alternative rejected |
|---|---|---|---|
| PNG images (~100 KB), WAV clips (~440 KB) | Files on disk; the record stores `"<root>:<relative path>"` | A 100 KB object in an 8 KB-page heap needs overflow pages and drags payload bytes through every scan | BLOBs inside the catalog |
| 1-s scene audio (104 MFCC floats, 416 B) | Inline in the catalog record, base64 | Smaller than the path that would reference it; saves one file open per object | An external file per clip |
| Metadata | Our heap file: slotted 8 KB pages, compact JSON records, RID = (page, slot) | Lets us count page reads for scans vs index lookups | SQLite, whose own planner and indexes would hide the effects we measure |
| Embeddings | One float32 matrix per collection, rows L2-normalised; the record stores `[collection, row]` | An exact search is one contiguous matrix-vector product that never touches metadata pages | Vectors inside each record |

Indirection through a named root means the datasets can move by editing one line of `config.toml`. Deletes are tombstones: the slot length is set to 0 and the vector row's `live` flag to false, so RIDs held by indexes stay valid until a later compaction. No thumbnails are materialised: frames are already 256×256, and the scene dataset is itself one keyframe per second. Every page fetch goes through an LRU buffer pool (256 pages = 2 MB for the catalog), which counts logical accesses, buffer hits and disk reads, and can be emptied for cold-cache measurements.

### 2.2 Catalog and media representation

The catalog holds 36,504 records in 2,989 pages (24.5 MB), about 17 attributes per object. Required fields are `object_id`, `media_type`, `location`, `size`, `capture_time` and the embedding reference.

- **Real attributes:** scene (9 classes) and environment (indoor/outdoor), source video (45), and offset within it for the scene data. ESC-50 category (50), major category (5) and fold.
- **Synthetic, seeded attributes** (the spec allows them): camera, assigned per source video with deliberately uneven odds (handheld 30% down to drone 8%), so filters vary in selectivity; as videos differ in length, drone frames make up 13.6% of images; capture time = a random start per video + the frame offset; tags derived from the scene plus rare random tags (`vehicle`, `person`, `animal`).
- Each scene image and its audio second share a `pair_id`, which enables cross-modal queries ("sounds like the soundtrack of image 513").

### 2.3 Embedding representation and granularity

Images use a 256-d handcrafted vector: a 128-bin HSV colour histogram plus a 4×4-grid × 8-orientation gradient histogram, square-rooted. It needs no model download (~5 ms per image). CLIP (512-d) is a configuration switch. Audio uses the scene dataset's own 104-d layout (8 overlapping 0.25 s windows × 13 MFCCs), which we reproduce for ESC-50 with librosa [8] so both sources share one collection, z-scored per source.

For audio granularity, each scene clip is already one second. Each 5-second ESC-50 clip is **one catalog object with one global vector** (the mean of its segments) **plus one vector per non-silent second** in a separate `audio_seg` collection, which is 9,167 segment vectors in all. During testing we found that 9% of ESC-50 seconds are digital silence, all with an identical vector, so a dog-bark query returned silent seconds of unrelated clips. Silent segments (RMS < 10⁻⁴) are therefore dropped at ingest. Section 5.3 measures what segments cost and buy.

## 3. Indexing and Query Execution

### 3.1 Traditional indexes

Both structures are our own code. Each lives in its own file of 8 KB pages behind its own buffer pool, so an index probe and a catalog scan are measured in the same units.

**B+ tree** [6] (`capture_time`, `duration`): range predicates need ordered access, which a hash index cannot give.

- **Node layout:** one node = one page. A leaf holds up to 584 entries of (int64 key, RID); an internal node holds up to 454 separators.
- **Keys:** encoded to int64, with time as Unix seconds and floats ×1000.
- **Duplicate keys:** the RID is part of the key, which makes every entry unique. An image and its paired audio clip share a capture time but need no overflow list, and a delete finds its exact entry.
- **Bulk load:** packs leaves at 90% into consecutive pages, chained for range scans. With 36,504 entries the tree is 2 levels deep.
- **Inserts and deletes:** inserts split and propagate. Deletes are lazy (no merge), which suits a workload where deletes are rare.
- *Alternative considered:* a sorted array with binary search. It reads as fast, but an insert shifts half the array.

**Static hash index** (`object_id`, `camera`, `scene`, `source_video`, `category`, and `tags` as a multi-valued inverted index): equality and `CONTAINS` read one bucket chain with no descent.

- **Entries:** fixed 14-byte entries (64-bit BLAKE2b hash, RID), 584 per page.
- **Bucket count:** B = min(distinct keys, entries ÷ (584 × 0.75)).
    - For `object_id` that gives 84 buckets with no overflow, so a lookup reads 1 page.
    - For a 6-valued attribute like `camera` it gives one bucket per value. Its overflow chain is that value's posting list.
- *Alternative considered:* extendible or linear hashing. Our data is bulk-loaded and rarely changes, so a table sized at build time is simpler, at the cost of longer chains under heavy inserts.

All eight indexes build from one catalog scan in under a second and total about 5 MB. Randomised tests compare both structures with brute force over thousands of mixed inserts, deletes and range queries, including node sizes small enough to force a 7-level tree.

### 3.2 Vector search

- **Metric:** cosine similarity. Vectors are normalised once at ingest, so cosine equals the inner product, and Euclidean distance would give the same ranking.
- **Exact search** compares the query with every live row, or with a candidate subset for filter-first plans, using one matrix-vector product and a partial sort. It is the baseline and the ground truth for every recall number.
- **ANN structures.** Both come from FAISS.
    - **HNSW** (M = 16, efConstruction = 200, query knob efSearch) is a layered proximity graph.
    - **IVF-Flat** (nlist = √N, query knob nprobe) is k-means cells plus inverted lists. √N keeps about 130 training points per centroid; 4√N triggered FAISS's too-few-points warning.
- **What we own around FAISS:** which rows are indexed, the FAISS id → row → object id mapping, persistence, and deletes. Rows deleted after a build are filtered out, and FAISS is asked for k + #deleted neighbours to make up for them. We also choose the parameters and do all measurement.
- **Segment search** fetches 5×k segment hits and collapses them to their parent clips by maximum score, reporting the best-matching second.

### 3.3 Query language

A hand-written tokenizer and recursive-descent parser implement this grammar (keywords case-insensitive):

```text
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
literal   := STRING | NUMBER | TRUE | FALSE
hint      := SCAN | INDEX | EXACT | HNSW | IVF | FILTER_FIRST | VECTOR_FIRST
```

**Beyond the spec's syntax:**

- `SIMILAR TO` also takes a stored object id or a raw vector, not only a file path.
- `BY SEGMENT` exposes segment search.
- `USING` hints force a physical strategy so experiments compare strategies on identical queries.
- `EXPLAIN` prints the plan, its estimates and the rejected alternatives.

**Semantics:**

- A predicate on a missing attribute is false.
- `=` on a list means membership.
- `timestamp` is accepted as another name for `capture_time`, so the spec's examples run unchanged.
- Errors point at the offending character.

### 3.4 Planner and execution strategies

**Statistics.** An ANALYZE pass keeps, per media type and attribute:

- the non-null and distinct counts
- most-common-value counts (every value when there are 200 or fewer)
- a 64-bucket equi-depth histogram for numeric and time attributes

Statistics are per media type because `camera` exists only on images; a whole-catalog estimate would be off by about 2×. Selectivities of ANDed predicates are multiplied (the independence assumption).

**Cost model.** As in System R's access-path selection [7], each alternative is costed as estimated rows × per-operation constants, calibrated from our own benchmarks:

| Constant | Value |
|---|---|
| full scan, per record | 0.0073 ms |
| fetch by RID, per record | 0.0080 ms |
| one RID out of an index | 0.0005 ms |
| point lookup through the primary-key index | 0.04 ms |
| one 256-d similarity | 0.00005 ms |
| one HNSW search | 0.1 ms + 0.002 ms per neighbour requested |

The cheapest plan runs unless a hint overrides it.

| Query shape | Strategies considered |
|---|---|
| Metadata only | **Full scan**; **index lookup** on the most selective indexable predicate; **index intersection** (RID-set AND) of predicates under 25% selectivity. Index paths fetch records in page order and stop at LIMIT. |
| Similarity only | **Exact scan** below 5,000 vectors, otherwise **ANN** (HNSW). |
| Hybrid | **Filter-first:** metadata access path → candidate rows → exact scan over them. Cost = access cost + candidates × similarity cost. |
| | **Vector-first:** ANN for k′ = 1.5 × k / selectivity neighbours → fetch records → filter, multiplying k′ by 4 until k pass or k′ covers the collection. Cost = ANN(k′) + k′ point lookups. |

Filter-first is exact by construction. Vector-first is approximate, and fast when the filter passes most objects.

### 3.5 Interfaces

Queries run from a `db>` shell (`python -m mmdb.cli`) or from Sightline, a small browser viewer (`python -m mmdb.web`) served by the standard library. Both report latency, distinct catalog and index pages read, page requests, disk reads, vectors compared and vector-first rounds. Sightline also shows the plan steps with their actual row counts, the alternatives the planner costed, a map of the catalog pages the query read, and the planner's cost curves for the query's competing strategies against selectivity, with the benchmark measurements overlaid. A filter sidebar lists every value in the dataset with its count. ESC-50 results play their recordings. Scene audio has no recording, so Sightline plays an approximate sound rebuilt from the 104 stored features by inverting the MFCC pipeline, and labels it as such.

## 4. Experimental Methodology

**Environment.**

- **Hardware:** a cloud VM with 2 vCPUs (Intel Xeon, 2.8 GHz), 7 GB RAM and an SSD.
- **Software:** Linux 6.18, Python 3.13, NumPy 2.5, FAISS 1.15 (CPU), librosa 1.0, Pillow 12.
- **Threads:** every search runs single-threaded (`OMP_NUM_THREADS=1`, one FAISS thread) and one query at a time, so latencies compare algorithms rather than parallelism.
- **Caching:** "cold" means our buffer pools are emptied before each query. The OS file cache stays warm, so cold latency understates real disk cost. Page counts are therefore reported as the hardware-independent measure.

**Dataset.**

| | Count | Size |
|---|---|---|
| Objects | 36,504 (17,252 images, 17,252 scene audio clips, 2,000 ESC-50 clips) | |
| Modalities | image, audio | |
| Embeddings | 45,671: image 17,252 × 256, audio 19,252 × 104, audio segments 9,167 × 104 | 30 MB |
| Metadata | 618,568 attribute values, 25 attribute names, about 17 per object | 24.5 MB catalog (2,989 pages) |
| Media payload | 17,252 PNG + 2,000 WAV files; 17,252 inline MFCC vectors | 2,594 MB external + 7 MB inline |
| Total storage | | 2.65 GB |

For the scaling experiment, the image collection is extended to 50k–400k vectors with synthetic copies of real vectors: each copy is the original plus Gaussian noise (σ = 0.15), re-normalised. This keeps the real cluster structure, as §10 allows.

**Workloads** (spec §11).

| # | Workload | Queries |
|---|---|---|
| 1 | Point lookup by `object_id` | 20 random ids |
| 2 | Structured predicates: equality on camera, scene and source video; tag membership; capture-time ranges from 1 hour to all rows | 16 queries, 0.003%–100% selectivity |
| 3 | Exact similarity search, k = 10 | 200 database objects per collection, query object excluded |
| 4 | ANN search on the same queries: HNSW efSearch 10–256, IVF nprobe 1–32; scaling to 400k | 200 per configuration (100 for scaling) |
| 5 | Hybrid `WHERE <filter> SIMILAR TO <image> LIMIT 10` with filter-first, vector-first and the planner's choice | 8 filters at 0.3%–64% selectivity × 40 random query images |
| – | Granularity: ESC-50 by whole clip vs 1-second segment | 300 query clips |

**Metrics.**

- p50 and p95 latency
- pages accessed and disk reads (catalog and index)
- vectors compared (FAISS distance-computation counters for ANN)
- index build time and size; memory is approximated by index size, since every structure is loaded whole
- Recall@10 against exact search: for hybrid queries, against brute force over every object that passes the filter
- precision@10 by category for the granularity test

**Checks.** For workload 2, both paths check every predicate and must return the same answer; the benchmark asserts it. Every script is in `scripts/`, and `python scripts/evaluate.py` reruns all of them and regenerates the figures.

## 5. Results

Table 1 summarises the main access methods on the image collection. The figures below break each comparison down.

**Table 1.** Results on the image collection (17,252 × 256), k = 10, single thread. Hybrid rows use 40 query images; index size and build time are those of the structure the strategy relies on.

| Method | p50 (ms) | p95 (ms) | Recall@10 | Index size | Build time |
|---|---|---|---|---|---|
| Exact scan | 1.03 | 1.17 | 1.000 | 17.7 MB (vectors) | – |
| ANN config 1: HNSW, M = 16, efSearch = 64 | 0.12 | 0.19 | 0.9995 | 20.2 MB | 2.7 s |
| ANN config 2: IVF-Flat, nlist = 131, nprobe = 8 | 0.15 | 0.29 | 0.9945 | 17.9 MB | 0.19 s |
| Filter-first, camera = 'drone' (13.6%) | 26.5 | 29.1 | 1.000 | 0.28 MB hash | 0.03 s |
| Vector-first, camera = 'drone' (13.6%) | 12.0 | 219.5 | 1.000 | 20.2 MB HNSW | 2.7 s |
| Filter-first, source_video = 'river3' (0.3%) | 1.41 | 2.21 | 1.000 | 0.74 MB hash | 0.05 s |
| Vector-first, source_video = 'river3' (0.3%) | 578 | 674 | 1.000 | 20.2 MB HNSW | 2.7 s |

### 5.1 Traditional index vs full scan

![Figure 1. Latency of index lookup vs full catalog scan against selectivity.](../results/figures/fig1_index_vs_scan.png)

**Figure 1.** p50 latency with a cold buffer pool, 5 runs per query; both paths return identical rows.

The hash index turns a point lookup from a 2,989-page scan (261 ms) into 2 page reads (0.04 ms). For predicates, **selectivity sets the winner**. Below 5% the index is 30–290× faster (a 1-day capture-time window: 38 pages and 3.2 ms vs 246 ms). Its advantage then shrinks steadily: 4× at 21%, 1.4× at 60%. At 100% the index path is about 10% slower than the scan (293 vs 268 ms), because it reads every catalog page plus the index and makes one call per record.

**Physical clustering matters as much as selectivity.** Records were loaded video by video, so a time window or one video's rows sit on adjacent pages, about 11 rows per page read. The randomly assigned `animal` tag returns twice as many rows from 363 pages, about 2.3 per page: the clustered vs unclustered index effect. Latency is dominated by decoding JSON records rather than I/O, because the OS cache is warm; page counts are the portable measure.

### 5.2 Exact vs approximate vector search

![Figure 2. Recall@10 against latency for HNSW and IVF-Flat sweeps on image and audio vectors.](../results/figures/fig2_recall_latency.png)

**Figure 2.** HNSW efSearch 10–256 and IVF nprobe 1–32; 200 queries per point; recall measured against exact search.

At Recall@10 of about 0.99, HNSW compares a query with 2–5% of the collection (421 of 17,252 image vectors) and IVF with 7–25%. The data matters as much as the index. Audio vectors are harder for IVF than image vectors (Recall@10 of 0.94 vs 0.995 at nprobe = 8), because the MFCC space is less clustered and a query's true neighbours fall in more cells. At 17k vectors, exact search already takes only about 1 ms, so ANN saves little absolute time at this size.

![Figure 3. Query latency and build time as the collection grows from 17k to 400k vectors.](../results/figures/fig3_scaling.png)

**Figure 3.** Real image vectors plus synthetic jittered copies; 100 queries per point; HNSW efSearch = 64, IVF nprobe = 8.

Scaling separates the methods.

- **Exact search grows linearly:** 0.85 to 38.8 ms, or 46× for 23× more vectors once the matrix leaves the CPU cache.
- **HNSW stays nearly flat:** the vectors it compares grow only from 432 to 559 (about log N). At 400k it answers in 1.06 ms, **37× faster** than exact search, at Recall@10 of 0.99.
- **HNSW pays for this at build time.** It takes 133 s to build at 400k, against 7.1 s for IVF, whose cost per query instead grows with √N (1,364 to 6,420 vectors compared).

For an index rebuilt often, IVF is the cheaper choice. For a read-heavy collection, HNSW is. One caveat: synthetic copies lie close to their originals, so IVF recall at large N is optimistic.

### 5.3 Segment granularity

| Query | Index | Vectors | p50 (ms) | P@10, category | P@10, major category |
|---|---|---|---|---|---|
| whole clip | whole-clip vectors | 2,000 | 0.17 | **0.203** | **0.399** |
| whole clip | segment vectors | 9,167 | 0.20 | 0.179 | 0.367 |
| 1-s sound | whole-clip vectors | 2,000 | 0.17 | 0.169 | 0.371 |
| 1-s sound | segment vectors | 9,167 | 0.28 | 0.170 | 0.366 |

**Table 2.** ESC-50, exact search, 300 queries. Chance precision is 0.02 for the 50 categories and 0.20 for the 5 major categories.

Segment indexing costs 4.6× the vectors and storage (3.8 vs 0.8 MB) and 20–65% more latency, and **does not improve precision**, even for 1-second query sounds. ESC-50 clips are short and usually hold one sound, so a clip's average vector already represents it. What segments do buy is localisation: a hit reports the second that matched. On long recordings with several different sounds, where averaging blurs them together, we would expect segments to win.

### 5.4 Hybrid queries: filter-first vs vector-first

![Figure 4. Hybrid query latency against filter selectivity.](../results/figures/fig4_hybrid.png)

**Figure 4.** 8 filters × 40 random query images, LIMIT 10. Circles mark the planner's choice; bar labels give vector-first Recall@10.

The crossover lies between 5% and 14% selectivity. Filter-first cost grows with the number of matching objects, from 1.4 ms at 0.3% to 314 ms at 64%. Vector-first cost grows with 1/selectivity, because about k / selectivity neighbours must be fetched and tested: from 578 ms at 0.3% down to 1.5 ms at 64%. Far from the crossover, the wrong choice is 200–400× slower. Without an index on the filter attribute (`environment = 'indoor'`), filter-first must scan the catalog (298 ms), and vector-first wins easily (5.4 ms). Filter-first is always exact. Vector-first kept Recall@10 at 0.99 or above in every case, because growing k′ until 10 objects pass also covers most of the true answer.

The planner chose the faster strategy for **7 of 8 filters**. The miss (`source_video = 'beach4'`, 4.9%) shows the limit of the independence assumption. A query image's nearest neighbours are mostly frames of its *own* video, which share its camera, scene and tags. So a filter that excludes the query's video passes far fewer neighbours than its global selectivity predicts. Vector-first then needs 2–3 rounds instead of 1, and its tail grows long: for camera = 'drone', p50 is 12 ms but p95 is 220 ms.

### 5.5 Follow-up measurements: buffer size and near-duplicates

**Index buffer size.** Auditing the instrumentation showed that vector-first, which fetches a few hundred candidates by id in random order, read more `object_id` index pages from disk than it touched: that hash index has 84 pages and a 64-page pool. Sweeping the index pool size (`scripts/bench_buffer.py`, 40 drone queries and 1,000 random `GET`s) shows a sharp threshold:

| Index pool | VF index disk reads, cold | Warm | GET hit ratio |
|---|---|---|---|
| 16 pages | 1,309 | 1,307 | 17% |
| 32 pages | 1,010 | 1,003 | 37% |
| 64 pages (default) | 423 | 387 | 76% |
| 96+ pages | 75 | 0 | 100% |

Each query touches 75 distinct index pages; once the pool holds the whole index (0.7 MB) every page is read once and then stays cached. Latency barely moved (10–12 ms), because the OS file cache absorbed the re-reads; on a real disk each would cost a seek, which is why we report pages.

**Near-duplicate frames.** Consecutive frames of a video are near-duplicates, so 94% of an image's exact top-10 comes from its own video and same-scene precision@10 is 0.96. Excluding the query's video (`scripts/bench_samevideo.py`, 200 queries) drops same-scene precision to 0.37, against 0.16 by chance: the honest measure of what the embedding finds beyond its own clip. HNSW stays accurate (Recall@10 0.998) but must ask for k plus the ~600 excluded frames, comparing 2,045 vectors instead of 426.

## 6. Discussion and Conclusions

**What worked.**

- **Keeping payloads, metadata and vectors in separate structures.** Each access method touches only what it needs: a vector scan never decodes a record, and a metadata query never opens a PNG.
- **Putting indexes and catalog on the same instrumented pages.** Index and scan cost became directly comparable. That exposed effects a latency number alone would hide, such as clustering.
- **Calibrating the cost model from our own measurements.** This was enough for the planner to choose the right metadata path and, 7 times in 8, the right hybrid strategy.
- **Brute-force ground truth and a number audit.** Benchmarks compare against exact search, and `scripts/check_numbers.py` re-derives every displayed number. This surfaced real problems: the silent-segment collisions, the vector-first retry cost caused by correlated neighbourhoods, and an undersized index buffer pool.

**Tradeoffs we accepted.**

| Choice | Bought | Cost |
|---|---|---|
| JSON records | Flexible per-modality schema | Decoding dominates scan time |
| Static hashing | Simplicity | Overflow chains grow under heavy inserts until a rebuild |
| Lazy B+ tree deletes | Simple, cheap deletes | Underfull leaves |
| HNSW as the default ANN | 37× faster queries than exact at 400k | 19× IVF's build time |
| Vector-first in hybrid plans | Huge wins for broad filters | Approximate answers and a long latency tail |

**Limitations.**

- **Weak embeddings.** The handcrafted image vectors and MFCC audio vectors capture colour, layout and spectral shape, not semantics. Same-scene precision@10 is 0.37 for images once the query's own video is excluded, against 0.16 by chance.
- **Two audio scales.** The two audio sources were z-scored separately, so cross-source similarity is approximate.
- **The independence assumption.** The planner treats filters as independent of the query vector, which fails for exactly the correlated data that makes similarity search useful.
- **Single-node and single-threaded,** with no transactions or concurrency control (out of scope per §15).
- **Optimistic scaling recall.** The scaling experiment uses synthetic vectors, so its recall figures are optimistic.

**What we would change in a production system.**

1. **A binary record format** with fixed offsets, to cut scan and fetch cost. Decoding, not I/O, dominated every catalog path.
2. **Neighbourhood-aware hybrid planning.** Sample the first ANN page to estimate the filter's selectivity *among the query's neighbours*, or fall back to filter-first after one failed round. Better still, push the filter into graph traversal with FAISS's ID selectors.
3. **A semantic embedding model** (CLIP for images, an audio model such as CLAP) behind the existing configuration switch.
4. **Background compaction** of tombstoned records and vectors, and incremental ANN maintenance instead of rebuilds.
5. **Clustering the catalog** on the most common filter attribute, given how strongly physical clustering affected index cost.

The central result is that no single access path wins. The right one depends on selectivity, on how data is laid out, and on how query vectors relate to filters. A multimodal database earns its keep by measuring those properties and choosing between them.

## References

1. J. J. Bird, D. R. Faria, C. Premebida, A. Ekárt, G. Vogiatzis. "Look and Listen: A Multi-modality Late Fusion Approach to Scene Classification for Autonomous Machines." *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2020, pp. 10380–10385. doi:10.1109/IROS45743.2020.9341557. Dataset: [Scene Classification: Images and Audio](https://github.com/jordan-bird/Scene-Classification-Images-and-Audio).
2. K. J. Piczak. "ESC: Dataset for Environmental Sound Classification." *Proceedings of the 23rd ACM International Conference on Multimedia*, 2015, pp. 1015–1018. doi:10.1145/2733373.2806390. Dataset: [ESC-50](https://github.com/karolpiczak/ESC-50).
3. Y. A. Malkov, D. A. Yashunin. "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs." *IEEE Transactions on Pattern Analysis and Machine Intelligence* 42(4), 2020, pp. 824–836. doi:10.1109/TPAMI.2018.2889473.
4. J. Johnson, M. Douze, H. Jégou. "Billion-Scale Similarity Search with GPUs." *IEEE Transactions on Big Data* 7(3), 2021, pp. 535–547. doi:10.1109/TBDATA.2019.2921572. Library: [FAISS](https://github.com/facebookresearch/faiss).
5. H. Jégou, M. Douze, C. Schmid. "Product Quantization for Nearest Neighbor Search." *IEEE Transactions on Pattern Analysis and Machine Intelligence* 33(1), 2011, pp. 117–128. doi:10.1109/TPAMI.2010.57.
6. D. Comer. "The Ubiquitous B-Tree." *ACM Computing Surveys* 11(2), 1979, pp. 121–137. doi:10.1145/356770.356776.
7. P. G. Selinger, M. M. Astrahan, D. D. Chamberlin, R. A. Lorie, T. G. Price. "Access Path Selection in a Relational Database Management System." *Proceedings of the 1979 ACM SIGMOD International Conference on Management of Data*, 1979, pp. 23–34.
8. B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, O. Nieto. "librosa: Audio and Music Signal Analysis in Python." *Proceedings of the 14th Python in Science Conference (SciPy 2015)*, pp. 18–24. doi:10.25080/Majora-7b98e3ed-003.
