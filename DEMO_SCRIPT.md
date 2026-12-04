# Demo video: step-by-step directions (8–12 minutes)

Spec §18 asks for a recorded video that **shows the working system, not slides**, and demonstrates:

| Required (spec §18) | Where in this script |
|---|---|
| Data ingestion or an already populated catalog | Part 1 |
| A point lookup | Part 2 |
| A structured metadata query | Part 3 |
| Exact similarity search | Part 4 |
| ANN similarity search | Part 4 |
| A hybrid metadata/vector query | Part 6 |
| At least one meaningful comparison between two execution strategies | Part 3 (index vs scan) **and** Part 6 (filter-first vs vector-first) |
| Performance output or instrumentation | Every part, and Part 7 |
| Explain at least one architectural choice and connect it to observed behaviour | Parts 3, 6 and 7 (marked ★) |

The rubric gives the demo 5%, under "Demo and demonstrated understanding". Understanding is scored by *why* things happen, so every ★ talking point matters more than any click.

---

## A. The day before: rehearse once

1. **Split the parts between you.** A natural split: Presenter A does Parts 1–4 (storage, indexes, vector search) and Presenter B does Parts 5–7 (audio, hybrid planning, instrumentation). Each of you should be able to explain the other's part too: graders may ask either of you anything.
2. **Do one full run-through with a timer.** Aim for about 10 minutes. If you run long, shorten Part 5 first.
3. **Don't read a script word for word.** Learn the ★ points; say them in your own words.

## B. Setup, 15 minutes before recording

In a terminal, from the project folder:

```bash
cd /Users/kalrichardson/Documents/CPSC513/finalproject/mmdb
source .venv/bin/activate
python -m pytest -q                 # expect: 83 passed
python scripts/check_numbers.py     # expect: 62 of 62 checks pass   (optional, ~1 min)
```

Open a **second terminal tab** (Cmd+T) and start the viewer. Leave it running for the whole recording:

```bash
cd /Users/kalrichardson/Documents/CPSC513/finalproject/mmdb && source .venv/bin/activate
python -m mmdb.web                  # opens http://localhost:8513
```

**Warm everything up.** The first query that reads a WAV file spends about 1 second loading the audio library, and spectrogram pictures are drawn the first time they are shown.
- In Sightline, click **every example button once**, top to bottom.
- Play one ESC-50 clip and one scene clip for a second each, so you know the volume.

**Make it readable on video:**
- **Terminal:** make the font big with Cmd + `+` about 3 times (around 18 pt). Use a light or dark theme with good contrast.
- **Browser:** zoom 100%, a single tab, bookmarks bar hidden (Cmd+Shift+B), full screen (Ctrl+Cmd+F).
- **Notifications:** turn on Do Not Disturb from Control Centre, then Focus.
- **Other apps:** close Slack, Mail and Messages.
- **Window switching:** you'll switch between Terminal and the browser with Cmd+Tab. Put them side by side only if your screen is wider than 1,600 px.

In the terminal tab you'll use for the shell, run `python -m mmdb.cli`. Leave it at the `db>` prompt.

## C. How to record

**Option 1, one person at one Mac (simplest):**
1. Press **Cmd+Shift+5**.
2. Choose **Record Entire Screen**.
3. Open **Options**, set **Microphone** to *MacBook Microphone*, and set **Save to** your Desktop.
4. Click **Record**.
5. To stop, click the ■ in the menu bar. You get a `.mov` file.

**Option 2, two presenters (recommended if you're not in the same room):**
1. Start a Zoom (or Google Meet) call with both of you.
2. Whoever has the database running shares their screen ("Share screen" → the whole desktop).
3. Click **Record** (Record to this computer).
4. Each person talks during their parts. The other can ask a question on camera; it shows understanding.
5. After the call, Zoom converts the recording to an `.mp4` in `~/Documents/Zoom`.

**Tips:**
- Use a headset or earbuds mic if you have one.
- Pause for a second before and after each click, so viewers can see what changed.
- If you make a mistake, keep going. Small slips are fine; re-recording the whole thing usually isn't worth it.

---

## D. The script

Times are targets. In every part: **do** = what to click or type, **show** = where to point, **say** = talking points. ★ = an architecture → behaviour point the spec asks for.

### Part 0 · 0:00–0:40 · What it is (Presenter A, Sightline home page)
- **Do:** start on Sightline as it opens: the beach similarity search ("Similar image, HNSW"), 12 beach frames with the query image marked *Your query*.
- **Say:** "This is mmdb, our multimodal database engine for images and audio, built for CPSC 513. It stores 36,504 objects from two public datasets and answers metadata, similarity and hybrid queries. Underneath is our own page-based storage, our own B+ tree and hash index, FAISS for approximate vector search, and a cost-based planner. This viewer is Sightline: it runs queries through the same engine as the shell and shows what each query read."
- Optional (≤15 s): open `results/figures/fig0_architecture.png` and trace query → planner → access methods → storage.

### Part 1 · 0:40–1:40 · An already populated catalog (Presenter A, terminal)
- **Do:** at `db>` type `\stats`, then `\indexes`.
- **Show:**
  - **\stats:** 36,504 objects (17,252 images and 19,252 audio clips), three vector collections (image 17,252 × 256, audio 19,252 × 104, audio segments 9,167 × 104), and a catalog of 2,989 pages of 8 KB.
  - **\indexes:** 8 indexes with their page counts: `pk_object_id` hash with 84 pages, `bt_capture_time` B+ tree with 71 pages, and so on. HNSW and IVF exist for each vector collection.
- ★ **Say:** "Each kind of data has its own structure. Metadata lives in our own slotted 8 KB pages behind an LRU buffer pool that counts every page read. Embeddings live in separate float32 matrices, so a vector scan never decodes a metadata record. PNG and WAV files stay on disk and the record stores their path. Scene audio is only 104 numbers per second, smaller than a path, so it's stored inline."

### Part 2 · 1:40–2:30 · Point lookup (Presenter A)
- **Do (terminal):** `GET 513`
- **Show** the last line: `POINT LOOKUP`, 1 catalog page + 1 index page, about 0.4 ms.
- **Do (Sightline):** click **Lookups → Point lookup**. Click **How it ran ↓**.
- **Show:** in the page map, a single lit square out of 2,989.
- **Say:** "A hash index on object_id: one bucket page, then one catalog page. A full scan would read all 2,989 pages, about 250 ms."

### Part 3 · 2:30–4:00 · Metadata query, and index vs full scan (Presenter A) — comparison #1
1. **Do:** in the right sidebar, under **What's in the dataset**, type `river` in the search box and click **river3** under *Video*. The query box fills in `FIND IMAGE WHERE source_video = 'river3' LIMIT 24`.
   - **Show:** *Index lookup*, **5 of 2,989** catalog pages read, ~2 ms. In the page map, a few squares lit together.
2. **Do:** click **Lookups → Same, forced full scan**.
   - **Show:** *Full scan*, **980 pages**, ~70 ms. The page map lights the first third, because the scan stops once LIMIT 24 is satisfied. The plans panel says *Forced*: on its own the planner picks the index.
3. **Do:** in **How it ran**, drag the **selectivity slider** right.
   - **Show:** the blue index line rises until it crosses the full scan near 100%. The dots are measured benchmark results.
4. **Optional (terminal, no LIMIT):** `FIND IMAGE WHERE source_video = 'river3' USING SCAN` → 2,989 pages, ~250 ms. Then `... USING INDEX` → 10 catalog pages + 1 index page, ~2 ms. Same 54 rows.

★ **Say:** "Two physical-design effects show up here. First, selectivity: the index wins by 30–290× below about 5%, but at 100% the scan is faster, because the index path does one fetch per record. Second, clustering: we loaded the data video by video, so river3's frames sit on neighbouring pages. Ten pages hold all 54 rows. A randomly scattered tag needs far more pages for the same number of rows."

### Part 4 · 4:00–5:15 · Exact vs ANN similarity search (Presenter A)
1. **Do:** click **Similarity → Same, exact scan** (`USING EXACT`).
   - **Show:** **17,252 of 17,252** vectors compared.
2. **Do:** click **Similarity → Similar image, HNSW**.
   - **Show:** **about 260** vectors compared, and the same top results.
3. **Say:** "Exact search compares the query with every vector, which is our ground truth. HNSW walks a proximity graph and compares about 1.5% of them. Over 200 queries it found 99.95% of the true top 10."
4. ★ **Say (the scaling tradeoff):** "We scaled to 400,000 vectors. Exact search grows linearly to 39 ms, while HNSW stays near 1 ms, 37× faster. The price is building time: HNSW takes 19× longer to build than IVF."
5. **Honest point (shows understanding):** "Consecutive video frames are near-duplicates. 94% of the exact top 10 comes from the query's own video. When we exclude that video, same-scene precision drops from 0.96 to 0.37, which is what the embedding really finds. HNSW stays accurate, but has to compare 5× more vectors."

### Part 5 · 5:15–6:15 · Audio (Presenter B)
1. **Do:** click **Audio → Sounds like a dog**. Press ▶ on the *Your query* card for 2 seconds.
   - **Say:** "We searched with a WAV file. The engine embeds it at query time, so the summary shows the time spent reading the file separately. The card marked *Your query* is the file itself, score 1."
   - ★ **Say (if a grader would wonder why cats and clock ticks appear):** "Our audio embedding is averaged MFCCs. They describe timbre and loudness, not what made the sound, so a short bark sits near clock ticks. Only 23% of neighbours share the category, though that's 10× chance. The index finds the right nearest vectors; the embedding decides what 'near' means."
2. **Do:** click **Audio → Dog, by segment**.
   - **Show:** the orange box on each spectrogram, marking the best-matching second.
   - **Say:** "Each clip is also stored as 1-second segment vectors. Segments cost 4.6× the vector storage and didn't improve category precision on these short clips. Their benefit is telling you *which second* matched."
3. **Do:** click **Similarity → Audio of image 513**. Press **Play** on one card.
   - **Say:** "The scene dataset has no recordings, only 104 numbers per second. Sightline rebuilds an approximate sound from those numbers, so you hear the scene's texture, not voices."

### Part 6 · 6:15–8:45 · Hybrid queries: filter-first vs vector-first (Presenter B) — comparison #2, the key one
1. **Do:** click **Hybrid → Selective filter** (`source_video = 'river3' SIMILAR TO 513`).
   - **Show:** *Hybrid, filter-first*: **54** vectors compared, ~2 ms.
   - **Say:** "Only 0.3% of images pass this filter, so the planner uses the index to get those 54 and compares only them. That's exact, and fast."
2. **Do:** click **Hybrid → Broad filter** (`camera = 'drone' SIMILAR TO 8243`).
   - **Show:** *Hybrid, vector-first (HNSW)*, **1 round**. In *Plans the planner compared*, about 5.7 ms estimated vs about 20 ms for filter-first.
   - **Say:** "13.6% of images are drone shots, too many to compare one by one. So the planner asks HNSW for about 1.5 × k ÷ selectivity neighbours, here 133, and keeps the drone frames." Image 8243 is a drone shot of Venice, so all 12 results are drone frames of Venice: its neighbours already pass the filter, which is the case vector-first is built for.
3. **Do:** click **Broad, forced filter-first**, then **Broad, forced vector-first**.
   - **Show:** filter-first compares **2,340** vectors in ~25–35 ms; vector-first is several times faster. Point at the vectors-compared chip in the summary.
4. **Do:** in **How it ran**, drag the **selectivity slider** from left to right.
   - **Show:** the blue (filter-first) and orange (vector-first) lines cross between about 5% and 14%. The dots are the 8 measured filters.
   - **Say:** "Filter-first cost grows with the number of matching objects; vector-first cost grows with 1 ÷ selectivity. Far from the crossover, the wrong choice is 200–400× slower. Across 8 filters the planner picked the faster strategy 7 times."
5. ★ **Do:** click **Hybrid → Planner's blind spot** (`SIMILAR TO 513 USING VECTOR_FIRST`).
   - **Show:** **2 rounds**, k′ grows to 532, and it's now *slower* than filter-first.
   - **Say:** "Here's the main architectural lesson. The cost model assumes the filter is independent of the query vector. But image 513 is a beach frame, and its nearest neighbours are other frames from the same beach video, which wasn't filmed by a drone. So far fewer neighbours pass than the 13.6% predicts, and vector-first has to retry. At this selectivity vector-first wins for only 33 of 60 query images. A production planner would sample the neighbourhood first, or push the filter into the graph search."

### Part 7 · 8:45–9:45 · Instrumentation, and a finding it exposed (Presenter B)
- **Do:** on the blind-spot query, scroll to **What this query touched**.
- **Show:** catalog pages read; and the note *"disk reads for … distinct pages: a buffer pool was too small …"*
- ★ **Say:** "Every access path reports pages read, page requests, disk reads, vectors compared and records examined, so we can compare strategies in hardware-independent units. Auditing those numbers exposed a buffer-sizing effect. The object_id index has 84 pages but a 64-page buffer pool, and vector-first's random lookups evict pages they need again. We swept the pool size: at 64 pages vector-first does about 420 disk reads for 75 distinct pages; at 96 pages or more every page is read exactly once."
- Optional: in the terminal, type `\cold`, then re-run `GET 513`, and point at "from disk 2".

### Part 8 · 9:45–10:30 · Wrap-up (either presenter)
- **Say:** "Our central result is that no single access path wins. The right one depends on selectivity, on physical layout, and on how query vectors relate to filters. Our biggest limitations are the simple embeddings and the planner's independence assumption, and our report says what we'd change. Thanks for watching."

---

## E. Be ready to explain (likely grader questions)

| Question | Short answer |
|---|---|
| Why a hash index for object_id and a B+ tree for time? | Equality lookups need one bucket page. Ranges need sorted, linked leaves. |
| Why are B+ tree keys (key, page, slot)? | Duplicate keys stay unique and sorted, so deletes find the exact entry. |
| Why keep media files out of the catalog? | A 100 KB PNG would overflow 8 KB pages and drag payload bytes through every scan. |
| Why HNSW as the default instead of IVF? | Faster queries with higher recall at our sizes. IVF builds 19× faster, which matters if you rebuild often. |
| How do you know ANN results are right? | Recall@10 against exact brute-force search, measured over 200 queries. |
| Why did vector-first need several rounds? | Neighbours are correlated with the filter (same video), which breaks the independence assumption. |
| Why does the index lose at 100% selectivity? | It reads every page anyway, plus index pages, and makes one fetch call per record. |
| What would you change in production? | A binary record format, neighbourhood-aware hybrid planning, semantic embeddings (CLIP/CLAP), compaction, and clustering the catalog on a common filter. |

## F. If something goes wrong while recording

| Problem | Fix |
|---|---|
| Sightline page is blank or old | Cmd+Shift+R. If that doesn't help, the old server is still running: start a new one with `python -m mmdb.web --port 8600`. |
| First audio query takes ~1 s | Expected (library load). Say "first query loads the audio library" and move on. |
| A timing differs from this script | Timings vary run to run; pages read and vectors compared don't. Point at those. |
| No sound when playing audio | Check the Mac's output device. Zoom records system audio only with "Share sound" ticked in the share dialog. |
| `\stats` says unknown command | You have an old `mmdb/cli.py`; the fix is in the current version. |

## G. After recording

1. **Watch it once at 1.5× speed.** Check that it runs 8–12 minutes, that the audio is clear, and that the text on screen is readable.
2. **Optional:** trim the start and end in QuickTime (Edit → Trim, Cmd+T).
3. **Upload:**
   - **YouTube:** set visibility to **Unlisted**.
   - **Google Drive:** Share → *Anyone with the link* → Viewer.
4. **Open the link in a private/incognito window** to confirm someone outside your account can watch it.
5. **Put the link in the submission,** and in `README.md` under "Report and demo".
