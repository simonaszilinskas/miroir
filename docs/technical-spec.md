# MIROIR: technical specification

Status: PoC, updated 2026-11-18. This file holds what the code cannot say: decisions and why, measured numbers, contracts with outside services, privacy and cost rules, known limits. Sections 5, 6 and 10 now hold only short pointers, kept so links to them still work. What runs today: [prototype.md](prototype.md). Read [functional-spec.md](functional-spec.md) first.

## 1. Overview

GPU machines on Scaleway (on Modal until 2026-11-03) embed every image with EmbeddingGemma 2 (A7) and MegaLoc (A3); the vectors come back as NumPy files (§7.1, §7.3). `miroir web build-index` packs them, the records and the routing weights into a bundle in the index bucket. The site runs on one Scaleway CPU machine, powered on for demos (POP2-HM-8C-64G, no GPU, €0.42 an hour), and serves `pop-full-crops-cpu`: 4.8 million image rows, in 25 to 27.6 GB of memory. A photo search embeds the photo, takes shortlists from FAISS IVF-PQ indexes, scans EmbeddingGemma 2 in int8, rescores MegaLoc from disk (`miroir.web.vector_index`, `miroir.web.engine`) and mixes in a BM25 word score; it takes about 7 s. A photo routed to A7 at weight 1.0 skips MegaLoc. There is no OpenSearch, no tile index and no caption of collection images. Grounding DINO tiny draws the outlines. On the CPU site Mistral Large 4, through Mistral's API, reads an archive print's caption from its card with the print painted over (`miroir.web.hosted_caption`, §9); a GPU site uses Qwen3-VL 4B. Each result card shows a level instead of a "not found" flag. Closed models, reached through OpenRouter, take part in the experiments as reference points ([experiments.md](experiments.md)).

## 2. Stack

- **Python 3.12 and FastAPI** (`miroir.web.app`) for pipeline, site and evaluation.
- **PyTorch with Hugging Face `transformers`**, only on Scaleway machines (`src/miroir/remote/`): the GPU machines that run jobs, and the CPU demo machine. Never on the Mac.
- **No OpenSearch.** FAISS shortlists on the CPU, ranking and BM25 in NumPy (`miroir.web.engine`, `miroir.eval.bm25`), over one bundle of files (§5).
- **One React page** with the State design system (`@codegouvfr/react-dsfr`, since 2026-11-03; before, plain JavaScript), built from `web-ui/`, served by FastAPI. Not SvelteKit.
- **No captions of collection images** (option B3 never ran). Only an archive print's caption is read, at search time.
- **No Docker Compose.** Jobs run on Scaleway GPU machines that live for one command; the site runs on one Scaleway machine powered on for demos, by `miroir demo up` or by a visitor through a Serverless Function that keeps the journal and budget in Object Storage (prototype.md, section Hosting). Until 2026-11-03 both ran on Modal.

## 3. Data

### 3.1 Input

Each POP export is a folder holding `<base>.jsonl` (one record per line, POP field codes), `metadata.json` (the query and count) and `field-docs.json` (field labels). The PoC starts from three exports:

| Export | Records | Kept | Images | Notes |
|---|---|---|---|---|
| `memoire` | 66,000 | 65,989 | 65,989 | One image per record (`IMG`). `VIDEO` lists size variants of the same file, not extra views |
| `joconde` | 33,000 | 32,997 | 54,825 | 12,000 records have 2 or more views |
| `rose-valand` (base `rose-valland`, Mongo collection `mnr`) | 2,400 | 2,400 | 16,961 | Median 4 images per record, max 52 |

"Kept" counts records left with at least one image after the skips in 3.3: 101,386 records and 137,775 images in all. `miroir records build` warns when a count differs from this table. A failed build keeps the last good table, and a reader refuses a table of another schema version: rebuild it (`miroir.records.store`).

The full export of every POP record with an image (3.4) uses the same format and adds Mérimée, Palissy and Muséofile, mapped into separate tables (11.1); each new mapper keeps only the fields of 3.2.

### 3.2 Common record model

Every mapper turns a POP record into this shape:

| Field | Type | Source examples |
|---|---|---|
| `ref` | keyword | `REF` |
| `collection` | keyword | `base`: `joconde`, `memoire` or `rose-valland` |
| `entity_id` | keyword | Mémoire: first `LBASE` value starting with `PM` (object), else the first starting with `PA` (building), else `REF`. When both are present the photo shows the object (1,414 records), so `PM` wins. Other bases: `REF` |
| `title` | text | Joconde/Rose Valland `TITR`; Mémoire `EDIF`, then `LEG`. Empty for 11,760 Joconde records: show `denomination` instead |
| `description` | text | Joconde/Rose Valland `DESC` then `HIST`; Mémoire `LEG`. Joined, first 2,000 characters |
| `denomination` | keyword[] | `DENO`, `MCL` |
| `domain` | keyword[] | `DOMN`, `DOM` |
| `authors` | keyword[] + text | `AUTR`, `AUTP` |
| `period` | keyword[] | `EPOQ`, `PERI`, `MILL`, decade of `DATPV` ("années 1940") |
| `region`, `departement`, `commune` | keyword | `REGION`/`REG`, `DPT`/`DPT_LETTRE`, `VILLE_M`/`COM` (first value; `departement` is the name, not the number) |
| `publishable` | boolean | `false` when Joconde `DIFFU` is "non" or Mémoire `DIFF` asks for permission, or when the field is missing |
| `pop_url` | keyword | `https://pop.culture.gouv.fr/notice/<mongo collection>/<REF>` |
| `linked_refs` | keyword[] | Rose Valland `RENV`: refs of related records in the same base. A Jeu de Paume room photo lists the artworks it shows; each artwork lists its room photo(s). Empty elsewhere |
| `photographers`, `photo_date` | keyword[], keyword | Mémoire `AUTP` and `DATPV` as written (`DATPV` is a year in 92% of records). Together they mark a photo shoot, which T1 keeps apart from its answers (§7). Empty elsewhere |
| `images[]` | object | see 3.3 |

### 3.3 Images

- **Source.** Fetch from the POP asset bucket: Joconde and Mémoire `IMG`, Rose Valland `VIDEO`, all relative to the `imageUrl` host. For Mémoire, `IMG` is already the largest variant. `images.parquet` stores the percent-encoded URL. Some files are missing from the bucket (for example some names with accents return 404); the IIIF manifest (`iiif_manifest`, IIIF v3, level-2 image service) serves as fallback and for larger sizes.
- **Image id.** First 16 hex characters of SHA-1 over `ref` and the file's bucket key (`records.images.bucket_key`: the export path without host, not percent-encoded, Unicode NFC), so it never depends on row order, the asset host or how the URL is spelt. The same file listed in two Unicode forms is one image. *Changed 2026-11-04, before the full re-index (§3.4):* ids used to hash the full percent-encoded URL. Every id made before (the July tables, vectors under `MIROIR_DATA_DIR/vectors/`, test sets, galleries, web bundles, and the image ids inside committed `eval/results/`) belongs to the old scheme and matches no table built since. Nothing is migrated: the full re-index rebuilds them all. Until then, do not rebuild the July tables over a data dir whose vectors and sets you still use; tables of the old scheme carry no schema version (§3.1). `tests/test_images.py` pins a few ids.
- **Skip:**
  - the shared 1×1 placeholder GIF, which `imageUrl` holds when a record lists no image (3 Joconde, 1 Mémoire)
  - `sur_demande.jpg` ("image on request", 10 Mémoire records)
  - the same path listed twice in one record (1 Joconde, 8 Rose Valland)
  - records left with no image are dropped (14). An earlier draft counted 939 Mémoire records carrying "a note instead of a file"; the July 2026 export has none. 60 Mémoire records hold a note ("NUMÉRISÉ : …") in `VIDEO`, but their `IMG` file exists
- **Image type.** Taken from file-name keywords, case and accents ignored. The first rule that matches wins:

  | Type | Keywords | Count in Rose Valland |
  |---|---|---|
  | `label` | `etiquette`, `cachet`, `marque` | 1,518 |
  | `inscription` | `inscription`, `signature` | 1,457 |
  | `back` | `revers`, `verso`, `dos` (not inside a word like "calvados"), Louvre `R-ENS` / `R-DET` | 2,038 |
  | `detail` | `detail`, Louvre `F-DET` | 1,351 |
  | `main` | anything else | 10,597 |

  The order puts what the image shows (a label, an inscription) before where it is (the back) and how it is framed (a detail): "detail-etiquette-au-revers" is a `label`. Joconde has 2 `back` images; Mémoire has none. The first `main` image of a record is its cover; a record with no `main` image uses its first image.
- **Storage.** No local image store. Model work runs remotely (OpenRouter where it has the model, else a Scaleway GPU machine; Modal before 2026-11-03), and those jobs read images from their URLs in `images.parquet`, resized to 512 px on the longest side. Vectors come back to `MIROIR_DATA_DIR/vectors/`, keyed by `image_id`.

### 3.4 Full export

`scripts/pop_full_export.py` builds the full export from public sources, with no account. It writes `$MIROIR_DATA_DIR/exports-full/<base>/<base>.jsonl` (`MIROIR_DATA_DIR` from the environment or `.env`, as `config.py` reads it) and a `metadata.json` per base (sources, licence, date, filter, counts, and a fingerprint of what the build read). Records only: it downloads no image.

**Sources.**

- Records for Joconde, Mérimée, Palissy, Mémoire, Autor and Muséofile: the ministry's open-data CSV files listed on data.gouv.fr (bucket `ministere-culture.s3.sbg.io.cloud.ovh.net/POP/`, about 3.1 GB, refreshed daily). Licence Ouverte 2.0, except Mémoire's Mérimée/Palissy photos (ODbL).
- Image paths: the CSV files only carry them for Mémoire. For the other bases the script lists the file names in the public POP image bucket (`popcorn-prd-perf-assets`), one folder per REF. Mérimée and Palissy also get the Mémoire photos that point to them.
- Rose-Valland and Enluminures have no open-data file (the MNR files in the ministry bucket refuse access). The script reads the record that each POP notice page carries (`pop.culture.gouv.fr/notice/<base>/<REF>`), at one page a second, for each REF that has images in the bucket.
- `api.pop.culture.gouv.fr` is never called: its robots.txt forbids all robots.

**Shape.** Keys are POP field codes where the script could match a CSV column to one: it compares values with 40 notice pages per file, then falls back to the labels in the July `field-docs.json` (`--field-docs`, default `MIROIR_EXPORTS_DIR`). Both `fieldmap` and `build` stop when a Mémoire file maps no column to `DIFF`: rights would be unknown (§11.1). Unmatched columns keep their CSV name; `_raw/fieldmap/<file>.json` lists every match. Each record gains `IMG`, `imageUrl`, `imageUrls`, `iiif_manifest` (with the base name the API accepts, `rose-valland` not `mnr`), `sourceCollection` and `sourceFile`. Records from notice pages keep every POP field. CSV records lack the internal POP fields (`POP_IMPORT`, `PRODUCTEUR` and so on), and their lists come from splitting on `;`.

**Counts (October 2026).**

| Base | Source rows | Rows with an image | Note |
|---|---|---|---|
| `joconde` | 1,059,942 | 838,602 (`Presence_image`) | Image names come from the bucket; first image by name, not by POP order |
| `memoire` | 1,326,250 | 1,269,150 | The bucket holds images for 3,422,423 Mémoire REFs: about 2.15 million are in no open-data file |
| `palissy`, `merimee` | 296,132 and 48,585 | see `metadata.json` | No image column; images from the bucket and linked Mémoire photos |
| `autor` | 13,899 | 8,281 (`notice_illustree`) | Images through linked Mémoire records |
| `enluminures` | 76,373 REFs in the bucket | all | One notice page each: about 22 hours |
| `rose-valland`, `museo` | from the bucket | see `metadata.json` | |

**Rerun.** A rerun resumes where it stopped and rebuilds only a base whose sources changed; see `--help`. Lookups go through SQLite files, so memory stays small.

## 4. Models

> **Chosen (2026-10-19).** Image search: EmbeddingGemma 2 (A7) and MegaLoc (A3), weighted per photo (G5). Words: A7's text vector with BM25. Outlines: Grounding DINO tiny. Archive print captions: Qwen3-VL 4B where a GPU serves the site; on the CPU site, Mistral Large 4 through Mistral's API (§9). The agentic search: Mistral Large 4 (§8.1). Every run is in [results.md](results.md).

The models below are the starting point only. [experiments.md](experiments.md) compares them with every serious alternative: Qwen3-VL-Embedding, EmbeddingGemma 2, DINOv3, MegaLoc, SAM 3, geometric re-ranking and others. The winners replace them. Open models are preferred. A closed model enters the stack only if it wins by more than the error bar.

| Job | Starting point | Also try | Why |
|---|---|---|---|
| Same-object matching (F1, F4, F5) | DINOv2 ViT-L/14 | DINOv3 ViT-L | Self-supervised features match the *same* object across views better than text-aligned models do |
| Words ↔ image (F2) and a second signal for F1 | SigLIP 2 so400m | SigLIP 2 base | Multilingual text encoder, so French queries work |
| Finding objects in a photo (F4) | OWLv2 with prompts ("painting", "sculpture", "building", "vase", "furniture"…) | Grounding DINO | Open-vocabulary boxes. Score on the 14 Jeu de Paume room photos (T3) |
| Captions | A vision model through OpenRouter | | Mémoire captions (`LEG`) have a median of 51 characters. A French visual description makes them searchable by words |

Vectors are L2-normalised, so we score with inner product. Their size depends on the model chosen: 1,024 for DINOv2 ViT-L and 1,152 for SigLIP 2 so400m.

**OpenRouter.** Images go as 512 px JPEG, from their bucket URL or, when that answers 404, from the IIIF image service (`miroir.images.fetch`). Vectors made before 2026-11-04 came from recipe v1 images, which skipped the EXIF turn and shrank palette images with NEAREST. The embedder refuses image ids from records that are not `publishable`. The Batch API halves the price but, tested on 2026-10-12, it takes images only in chat calls: an image sent to `google/gemini-embedding-2:batch` comes back "Multimodal embedding inputs are not supported", while `google/gemini-3.5-flash-lite:batch` described an image given by URL. So image embeddings pay the standard price; text embeddings (T6, T7 queries, captions) and captions go through `:batch`. `google/gemini-embedding-2:batch` works for text although OpenRouter's model lists leave it out. Chat batches take an image only as a public http(s) URL, never a data URL; Google timed out fetching IIIF URLs, which resize on demand, so step H1 sends the asset bucket URL. A batch just created can answer 404 for a minute or two: the client waits that out. Unfinished batch ids are kept in a `.pending` file beside the answers, so a stopped run collects them instead of paying twice; a batch leaves `.pending` only once its cost is logged and its answers saved. Commons query photos go through the standard endpoint only.

**GPU machine.** Open models run on a Scaleway GPU machine (`miroir.jobs.scw_run`, `gpu_run`; options in `miroir.jobs.remote_spec`); until 2026-11-03 they ran on [Modal](https://modal.com). The machine fetches each image itself, embeds it and sends the vectors back; the Mac writes the run (§7.1). The machine is an L4 (24 GB): the cheapest GPU that holds every model, with bf16 and more compute per dollar than a T4. Never float16: EmbeddingGemma 2 returns NaN in it. Only `publishable` images go to the machine (§9), except for the full-sample index (§7.3).

**Commons photos.** Both routes embed Commons query photos (T2, T2b, T8c). The Mac fetches each one's 960 px thumbnail through the same polite client that built the sets (one request at a time, at most 4 a second, a User-Agent naming the GitHub repository), shrinks it to 512 px and keeps it in `MIROIR_DATA_DIR/cache/commons/thumbs/`, so a second model sends no request. OpenRouter gets the JPEG as for POP images; the GPU machine gets the bytes in the call, since it never fetches from Wikimedia. Commons photos are openly licensed, so the privacy check lets them through.

**Growing a gallery.** `miroir eval merge-vectors` joins a run and its delta into a bigger gallery's run, with nothing embedded twice; `screening-v2-publishable-fetched` keeps the images every run holds (a few cannot be fetched), so all models are scored on one gallery.

Cost is counted on the Mac: each call's wall time times the machine's price, written to the project ledger as `scaleway` (as `modal` before 2026-11-03). The machine's whole life also goes to the Scaleway ledger, in euros, under its own cap. While a call runs, its worst case (its 20-minute timeout at full price) is held against the usable budget (below). A full run needs a 100-image probe of the same model and size, and stops at 1.5 times its projection plus $0.25, or sooner if the budget has less left. Each answer must hold only ids that were sent, once each, or it is refused before it is saved; a run writes only the ids it asked for. Every call that sends an image, or names one for the machine to read, runs the privacy check itself (`ImageGate` in `ScalewayCalls`), whichever command makes it: steps C and E1 and the archive runs too. A cut or a copy made on the Mac is named `<image id>#<key>` so the image it comes from is checked. Model code lives only in `src/miroir/remote/`, imported only on the machine; `tests/test_no_models_on_the_mac.py` imports the CLI and every other module with model imports refused.

**Money and crashes, every route.** Paid calls go through one controller (`miroir.jobs.spend`). Under a lock file every process on the Mac shares, a call writes its worst case to the ledger as a hold, is refused if spend plus every open hold plus it would pass the usable budget, and is settled by its real cost when it returns, fails or is interrupted (a failure after it may have been billed, such as an answer without a cost or a timeout, is settled at its expected cost, marked `estimated`). So two runs started side by side cannot both spend the last dollars. Scaleway machines hold their longest life in their own ledger the same way. A paid POST is never sent again once it may have run: only a refused connection or a 408, 425 or 429 answer is retried. Paid work is kept in files that only grow (`miroir.jobs.durable`): each append is on disk before the next call, a last line cut short by a crash is skipped and asked again, and rewrites go through a temporary file. When a run stops, the answers of calls already in flight are still saved.

Captions are written only for records where `publishable` is true. During experiments, test queries come from the collections and Commons, so they can go to closed models. Testers' photos go to a closed model only if one wins a place in the stack and the testers agreed in writing.

## 5. Indexes

No OpenSearch index was built; the bundle replaced it. Bundle files: `miroir.web.bundle`, `miroir.web.vector_index`. The site refuses a bundle whose files are out of step (`miroir.web.engine.check_bundle`). Tiles: step D never ran. The planned fixed weights became G5's weights per bucket.

## 6. Search API

The routes are in `miroir.web.app`. The planned single "not found" flag became card levels (§8).

### 6.3 "Not found" cut-off

The lowest cut-off that keeps confident-but-wrong answers under 5% on T8 (`miroir.web.calibrate`, card levels in `miroir.web.levels`).

## 7. Evaluation

This section defines the test sets. [experiments.md](experiments.md) says how we use them to compare options: halves, measures, error bars and rounds.

Reading Commons the first time sends about 3,400 requests to Wikidata, the Commons API and Commons thumbnails (one at a time, at most 4 a second, with `maxlag`, a User-Agent naming the project) and takes about an hour; every answer is cached, so a rerun takes 20 seconds and sends nothing. Every draw is seeded with `config.SEED`, so the same records always give the same sets. A new export, or a fresh read of Commons, gives new sets: rebuild only between rounds, never between runs you compare. Result files in `eval/results/` are committed.

**Query format.** Each half is a JSONL file, one query per line: `query_id`, `set_id`, `entity_id` (what the query image shows), `query_image_id`, `expected_entity_ids` (empty for T8), `exclude_image_ids` and, for T3 only, `scene_image_ids`. For T2, T2b and T8c, `query_image_id` is a Commons photo: `commons-` and 16 hex characters of SHA-1 over the file title. `commons.parquet` gives its URLs, licence and author. No set has boxes: the export holds none (see T3).

**What a query may not find.** Before searching, take the query's `exclude_image_ids` out of the gallery. For T1 that is every photo of the building from the query's *shoot* (rule below), and every copy of those files the building holds in another base (a Mérimée record lists Mémoire photos under image ids of its own; copies are matched by folder and file name, `build_sets.file_key`), so a query must find the building from another visit. For T3 it is the query image alone, since the record's other images are the answer. For T5 it is the query image and its copies in its own record: about 5% of multi-image Joconde records list one picture twice under bucket copy names, a free hit otherwise; `build_sets` also takes perceptual hashes to hide near-copies, but no table of POP image hashes exists yet. T7 hides the same way. For T8 it is every image of the entity, and the search hides every image the entity holds by then (§7.2). For T2, T2b and T8c it is nothing: the query is a Commons photo, which is never in a gallery, and a T8c entity has no image in our table.

**T1 shoot rule (October 2026).** Two Mémoire photos of one building are one shoot when they share a photographer (`AUTP`) and date (`DATPV`, a year in 92% of records), or when their refs differ only in the last number, by 50 or less. Among photos of one building, 95% of ref pairs within 50 share photographer and date (85% within 100, 68% within 200); the ref test also covers the 194 building photos (0.5%) that lack one of the two fields. A drawn building left with no photo outside the query's shoot is dropped after the halves are split, so the remaining queries keep their half and the galleries stay as drawn (dropped buildings' photos remain as distractors). The rule came after Gemini Embedding 2 (A9) scored 90.8% hit@1 on the old T1 tune half: 443 of its 453 top-1 hits were a photo from the query's own shoot, 298 the very next ref, and 357 of 499 queries had no answer outside that shoot. A perceptual hash (64-bit DCT on the 512 px images) does not separate these: the median distance between query and hit is 24 bits, so they are other frames of one visit, not copies, and the rule uses the record fields instead. T5 and T8 were checked the same way and keep their rules: T5's closest pairs are the two faces of one medal or coin, shot on the same stand, and T8's same-shoot top hits are other buildings, mostly in other towns, never one that names the query building.

**Halves.** Each set is split 50/50 by `entity_id` (`tune` takes the odd one). T2, T2b and T8c entities already in a half of another set keep it; the others fill the halves so each set stays 50/50. T8 queries keep the half of the T1 or T5 query they come from, so no entity sits in a tune half of one set and the sealed half of another; the build fails if one does. Tune halves are `MIROIR_DATA_DIR/testsets/<set>.tune.jsonl`. Sealed halves sit apart, in `MIROIR_DATA_DIR/testsets-sealed/<set>.sealed.jsonl`, so a glob over one folder misses them. Read either only with `miroir.eval.sets.load_queries`; the sealed half needs `allow_sealed=True`, and only R4 code may pass it. Sets live in the data dir, not in git.

**Galleries.** We compare models on a 20,000-image sample first, then run the winners on every image. Each gallery is a list of `image_id`s, one per line, in `MIROIR_DATA_DIR/testsets/galleries/`:

| File | Holds | Images (July 2026 exports) |
|---|---|---|
| `full.txt` | every image | 137,775 |
| `screening-20k.txt` | every image a query needs (the query, every image of its answers, T3 room photos), then seeded random distractors up to 20,000 | 20,000: 15,765 needed, 4,235 distractors |
| `screening-20k-publishable.txt` | the images of `screening-20k` whose record is `publishable`. Closed models get only these (§4, §9) | 19,212 |
| `screening-v2.txt` | `screening-20k` plus every image of every T2 and T2b answer, tune and sealed. Use it to score T2 and T2b | 23,348 |
| `screening-v2-publishable.txt` | its publishable images | 21,894 |
| `screening-v2-delta.txt`, `screening-v2-publishable-delta.txt` | what each v2 gallery adds to the first one: a run on `screening-20k` only needs these embedded on top | 3,348 and 2,682 |

No Commons query photo is in any gallery. Step F2 (`miroir testsets commons-gallery --gallery <list>`) adds other Commons photos, up to 5 per Mérimée building, as images of their building, in `<list>+F2`; it leaves out every T2, T2b and T8c photo, tune and sealed, their near-copies (12 bits) and other frames of their visits (same author and day).

T1's answers fill most of the screening gallery: its 1,000 buildings hold about 12,000 photos, and a few hold hundreds. If screening scores run well above full-gallery scores, cap the answer photos kept per building.

A closed model may run a query only when the query image is publishable and one answer image is in `screening-20k-publishable`. That holds for T1 273 of 273, T3 198 of 198, T5 900 of 1,000 and T8 472 of 500. Commons photos are openly licensed, so they may go to any service; a T2 or T2b query needs only a publishable answer in `screening-v2-publishable`: T2 1,000 of 1,000, T2b 229 of 573 (344 of its Joconde answers are not publishable), T8c 300 of 300. When comparing a closed model with open ones, score all of them on those same queries. The share is high enough for a fair test.

| Set | Halves (tune / sealed) |
|---|---|
| T1 | 139 / 134 (1,000 drawn, 727 dropped by the shoot rule) |
| T3 | 99 / 99 |
| T5 | 500 / 500 |
| T8 | 250 / 250 |
| T2 | 516 / 484 |
| T2b | 291 / 282 |
| T8c | 150 / 150 |
| T7 | 500 / 500 |
| T7en | 105 / 95 |

| Set | Built from | Size | Metric | Target |
|---|---|---|---|---|
| T1 Archive building | Mémoire buildings (`PA`) with 2+ photos (3,163 buildings; 3,262 before photos that name both a building and an object went to the object, §3.2). One photo per building is the query; the building's photos from other shoots are the answer (shoot rule above). At most 1 query per building. Only 957 buildings have photos from 2+ shoots | 273 queries (1,000 drawn) | Right building in top 10 | ≥ 80% |
| T2 Phone building | Wikimedia Commons photos of Mérimée buildings (`PA`) that have a photo in Mémoire, found through Wikidata's Mérimée ID (P380). See "Commons sets" below | 1,000 queries, 385 buildings | Right building in top 10 | ≥ 60% |
| T2b Museum work | Commons photos of Joconde works that have an image in our table, found through Wikidata's Joconde ID (P347), with the museum's own reproduction removed. See "Commons sets" below | 573 queries, 325 works | Right record in top 10 | Report |
| T3 Room photos | Rose Valland `JDP-*`: 14 Jeu de Paume room photos (plus a floor plan, which makes the 15 records with no domain) and the 231 artworks that link to them through `RENV` (`linked_refs`). The export holds no boxes, and every artwork image is a crop of a room photo: the work as it hangs, a version with the perspective corrected, sometimes a closer detail. So one crop is the query, standing in for a perfect hand-drawn box, and the artwork's other crops are the answer. The 33 artworks with a single crop are left out. Each query lists its room photo(s) in `scene_image_ids`, so detectors (step C) are scored end to end: detect on the room photo, search each box, hit if the artwork is in the top 5. Query and answers come from the same negative, so this measures matching a crop to its record, not finding the work in another photo | 198 queries (231 planned) | Right record in top 5 | ≥ 70% |
| T4 Details | Rose Valland `detail` images, with the record's other images left in the index | up to 1,000 queries | Right record in top 10 | Report |
| T5 Objects, other view | Joconde records with 2+ images (11,964): one view is the query; the record's other views are the answer | 1,000 queries | Right record in top 10 | Report |
| T6 Words, by hand | 50 French descriptions written by hand, judged by hand | 50 queries | Relevant record in top 10 | Report |
| T7 Words, generated | For a hidden image, a vision model writes the short French description a member of the public might type. The answer is that image's record. The writer must come from a different model family than the option being scored. Built (2026-10-13, `miroir words ask`, `miroir words sets`): 400 Mémoire buildings, 400 Joconde objects, 200 Rose Valland works, publishable `main` images in the site's index; Qwen3-VL 30B-A3B writes; lengths (a few words, one or two sentences) and register (plain, expert) drawn per image; the image leaves the index, and for a building every photo of its shoot (T1 rule). T7en: the same search in English for 200 of them | 1,000 queries (500 / 500); T7en 200 (105 / 95) | Right record in top 10 | Report |
| T8 Not found | Queries from T1 and T5 with their whole entity taken out of the gallery: 125 from each half of each | 500 queries | Wrong-but-confident rate at the chosen cut-off | < 5% |
| T8c Not found, Commons | 300 Commons photos (200 buildings, 100 works, one each) whose Mérimée or Joconde id has no image in our table at all. A set of its own, not part of T8: its queries need their own vectors, while T8's are gallery images | 300 queries | Wrong-but-confident rate at the chosen cut-off | < 5% |
| T9 Public benchmark | AmsterTime only: 1,231 places in Amsterdam, each with one archive photo and one street-view photo (CC0). Met was dropped: see experiments.md §5 | 2,462 queries, in three directions (archive → street view, street view → archive, both) | mAP, as the official code computes it (cosine, top 128) | DINOv2 ViT-g/14 within 2 points of 48.9 (DINOv3 paper, Tables 9 and 23), as a harness check |

**Commons sets (T2, T2b, T8c; October 2026).** Queries that look like what visitors upload: recent colour photos from Wikimedia Commons, with the answer taken from an official id on Wikidata. For each Wikidata item with a Mérimée id (P380) or a Joconde id (P347) we read its image (P18) and the 50 newest files of its Commons category (P373); for T2 buildings also up to two subcategories named for the interior or details. Items are left out when their id sits on two items or one item holds two ids (which building a photo shows is then unclear): 3,096 T2 buildings and 1,235 T2b works remain. A file is kept when it looks like a camera photo of today:

- its page names a licence;
- a JPEG, at least 480 px on its short side;
- EXIF make and model present, and not a scanner or a copy-stand back (Phase One, Leaf, Sinar);
- taken in 2000 or later (EXIF date, else the file page's date);
- title and categories say nothing of a plan, map, drawing, engraving, postcard, scan or old photo (for buildings, nor of a painting); not an archive upload (Médiathèque du patrimoine, Paris Musées, Gallica) nor credited to an author whose dates all fall before 2000;
- if its page links to POP records (the Mérimée and Joconde templates do), one of them is the answer. The API sends a long list of links in several answers (`continue`); all are read, so no file loses its links. Files are matched to Wikidata's P18 titles through the API's `normalized` list.

Files whose page names the answer, and P18, come first; then files whose title holds a distinctive word of the category name; the rest in seeded order. Up to 3 per entity: one exterior, one interior, one detail where the words allow, then other visits (another author or day) before more of the same. T2 draws buildings at random until it has 1,000 photos. T2b looks at every work and drops files whose 64-bit perceptual hash, on the 512 px copies, is within 12 bits of an image of the Joconde record (`miroir.images.phash`): the museum's own reproduction. The distances bunch at 0–2 bits (copies) and above 16 (other photos); at 12–14 bits we found both kinds, so a few same-photo copies (a background swapped) remain. A file chosen for two entities shows both, so it is dropped (11 files). Each photo's licence, author, credit, camera, date, and EXIF GPS where present (106 of T2, 6 of T2b, 45 of T8c) are in `commons.parquet`. T2 views: 688 exterior, 129 interior, 183 detail, guessed from file words.

Known label noise, to measure with a hand check of 100 tune queries (done 2026-10-12: results.md, "Commons label check"):

- A Commons category also holds photos of what stands nearby or inside: a town hall in a church's category, a tomb in a château's. A PA id can cover a whole estate while the photo shows one part, or an object inside (a Palissy `PM` record in our table).
- T2b is one museum: 529 of 573 queries are works of the Musée Saint-Raymond in Toulouse (Joconde refs `05630…`), mostly Roman sculpture, lamps and coins, many shot on museum stands by a few Commons regulars. Only 229 have a publishable answer.
- A coin or medal photo may show the other face than the Joconde image.
- T8c entities have no image under their id, but a record of another id may still show them (a `PM` object record, an ensemble listed under another `PA`).

Their query vectors come from a run of their own (§4).

### 7.1 Vector contract

Contract: `miroir.eval.vectors`. Every embedding run, wherever it ran (OpenRouter, another hosted service, a remote job), hands the harness one folder of unit vectors with their ids. Never computed on the Mac; a finished run is never overwritten.

### 7.2 Scoring and result files

`miroir.eval.scoring` searches exactly: every query against every gallery image, cosine on the stored vectors, no approximate index. Before a query searches, its own image and its `exclude_image_ids` leave the gallery. An entity scores the best of its images, and the ranking is a ranking of entities. A right entity tied with a wrong one ranks after it (records that share an image both score 1.0), so row order never changes a score and a tie never counts as a hit; the site still shows tied cards in entity id order. The scorer logs how many queries had such a tie.

For each query we keep the rank of the first right entity and its average precision (over the right entities in the gallery). From those: hit rate at 1, 5 and 10, and mAP, each with a 95% bootstrap interval (1,000 resamples, seed `config.SEED`). A resample draws clusters, not queries (`sets.cluster_of`): a building or object, or for T3 its room photo; each per-query score keeps its `cluster` in the result file, and a score without one counts as its own cluster (files written before 2026-11). Two runs on the same queries are compared with a paired bootstrap of their difference over the same clusters.

Only `miroir eval r4` reads a sealed half (`miroir.eval.r4`); its `freeze` writes `eval/r4.json`, a hash of every file that sets a bundle's ranking, and is committed before the sealed halves are scored. `freeze` and `run` each read the whole bundle, up to 190 GB. `run` refuses a bundle that differs from the freeze or one already scored. Commands: `miroir eval --help`.

**Not found (T8, T8c).** A query's confidence is its top entity's score (after fusion, the models' own weighted cosines for the entity fusion put first). Two numbers: the share of T8 queries at or above the cut-off that lets 50% of in-index queries (T1 and T5 tune; T2 and T2b tune for T8c) match, and the share of in-index queries that match at the lowest cut-off keeping T8 matches under 5% (§6.3). Both with 95% bootstrap intervals. A T8 or T8c query hides every gallery image of its entity at search time, also the Commons photos step F2 added under it after the set was built, so it never finds its own building.

**The site's own ranking.** Everything measured on a website bundle (its build report and cut-offs, the card levels, the sure margin, round R4) goes through `miroir.web.measure.site_search`, which ranks stored query vectors as `Engine.search` ranks a photo: the same routing (`routing.route`: the type guess, then the first bucket that fits the photo's chroma spread; a bucket that routes on black and white refuses a photo whose chroma is unknown) and the same fusion (`ranking.rank_photo`), on the bundle's MegaLoc store as the server holds it (whole, reduced by PCA, or shortlisted), with its crops when it has them (`engine.final_a3`, shared with the site). Query vectors stay whole; only the search projects them. Crops are picked on the CPU here, so a bundle with crops takes seconds per query over all of POP.

Each option's result file, `eval/results/<round>/<step>-<option>.json`, holds the vector run's `meta.json` info and one entry per (set, half, gallery): sizes, skipped queries, the four measures with intervals, and every query's rank and AP. Files are checked on write and on read; a stored mean that does not match its per-query values is refused.

### 7.3 Full-sample index

The prototype website searches every image of the working sample (`full.txt`, 137,775 images) with the two R2 models, routed per photo by G4 (results.md). Built 2026-10-12. From 2026-10-13 the site served `full-f2` instead: the same images plus 10,221 Commons photos (F2), routed by G5 (prototype.md). The Mac's eval steps still read it (`WEB_INDEX`); the demo machine now serves `pop-full-crops-cpu` (§1).

| What | Where | Size |
|---|---|---|
| Images, 512 px JPEG | Modal volume `miroir-images`, `/<id[:2]>/<id>.jpg` (the images bucket now keeps them under `512-v2/`, `images.fetch.cache_key`) | 136,731 of 137,775 |
| EmbeddingGemma 2 (A7), 512 px, bf16 | Modal volume `miroir-index` (July 2026, gone with Modal), `/vectors/A7-embeddinggemma-2-512-full/`, and `~/miroir-data/vectors/` | 136,731 x 768, 203 MB |
| MegaLoc (A3), 322 px, float32 | Modal volume `miroir-index`, `/vectors/A3-megaloc-322-full/`, and `~/miroir-data/vectors/` | 136,731 x 8,448, 2.2 GB |
| G4 building-or-object guess | Modal volume `miroir-index`, `/guess-A7-embeddinggemma-2-512-full.npz`, and `~/miroir-data/index/` | 16 KB |
| Images that failed | `~/miroir-data/index/failed-full.txt` | 1,044 ids |

Both runs follow the vector contract (§7.1): float16, unit rows, `ids.txt`, `meta.json`; both hold the same ids. Settings match R1 exactly, so the 21,785 vectors of `screening-v2-publishable` were reused, not paid for again.

**Failures.** 1,044 images (0.8%) have no vector: 663 missing from both the bucket and IIIF, 378 unreadable (truncated files, one scan over Pillow's 179-megapixel limit), 3 refused with HTTP 403.

**The guess.** `guess-*.npz` holds `mean`, `scale`, `coef` (768 each), `bias` and the R2 weights. For a query's A7 vector `x`: `p = sigmoid(((x - mean) / scale) @ coef + bias)`, A7 weight `p * w_building + (1 - p) * w_object` (1.0 and 0.2; `switch_building` 0.9 and `switch_object` 0.2 for the hard switch at p > 0.5), MegaLoc gets the rest, and the two models' min-max scaled cosines are summed with those weights (G1). Trained as in R2 (gallery images whose record gives the type; tune-query entities left out) on 114,876 labelled images; held-out balanced accuracy 98.6%, tune queries T1 98.6%, T3 100%, T5 100%, T8 99.6%. That file was trained with the sealed queries' images in; it must be trained again (`miroir index guess`) before R4, now leaving out every entity of every test set, tune and sealed, from the lists `testsets build` writes in `testsets/entities/` (no sealed file is read).

**No PCA.** MegaLoc stays at 8,448 dims. PCA fitted on the screening gallery's vectors only loses too much (hit@10, R2 step A result files):

| Set | 8,448 | 1,024 | 512 |
|---|---|---|---|
| T1 | 29.7 | 31.2 | 30.4 |
| T3 | 85.9 | 85.9 | 80.8 |
| T5 | 62.5 | 57.3 | 54.4 |
| T2 | 31.0 | 13.2 | 7.9 |

Phone photos (T2) suffer most: the axes fitted on archive and museum images do not hold what tells two phone photos apart.

**Cost.** $7.53 on Modal: image fill $0.24, EmbeddingGemma 2 $5.08, MegaLoc $2.14, probes $0.08. Wall time about 40 minutes per model, eight L4s for EmbeddingGemma 2 and three for MegaLoc.

**Rebuild.** Scaleway runs one call at a time, so it is slower than July's 8 GPUs on Modal. `--reuse` takes vectors of an earlier run only when model, size, pooling and number type match (runs made on Modal count).

### 7.4 Steps H4 and H5 offline: the deployed agent on the test sets

H1 asks a vision model what a photo shows and searches its words. H4 let the model run the search: it saw the photo, called tools, looked at what came back and decided the top 10. Since 2026-11-04 the evaluation runs the very agent the site serves (§8.1): `ChatService`, its method (`chat_method`), tools (`chat_tools`), brief and strings (`chat_prompts`) and model (`chat_model.OpenRouterModel`, Mistral Large 4 through OpenRouter, reasoning low). There is one agent core; the evaluation swaps only `ToolBackend` (`miroir.eval.offline`: the site's own engine over `config.WEB_INDEX`, with each query photo's stored vectors standing in for the models) and `ChatModel` (`miroir.jobs.agent_calls.CachedModel`). Answers are cached, so reruns are free and take the same path; paid calls go through the spend ledger, the run stops at `--max-usd` and refuses to start past the usable budget, and the conversation keeps the site's caps. A query's hidden images (its own; for T1 its whole shoot) never score and never reach the model. What needs a model cannot run offline, and the model is told so: an image search of a changed photo or of a framed part, the `describe` word search, the detector and the caption reader.

**The simulated visitor** (`miroir.eval.h4_visitor`) writes the goal ("Je cherche ce monument ou cette œuvre précise : qu'est-ce que c'est ?") with the photo and no words, then answers each `ask_visitor` question: a separate model call with no photo, given only what a visitor before the answer knows (`visitor_facts`, the one place that decides it): the commune and département of the answer's record, the kind of thing in plain words from a fixed list, a Joconde object's museum, and the photo's position when the query carries one (shared only when the question offers "Utiliser ma position"). Never a title, author, date or any name POP gives. It answers "je ne sais pas" to anything else and declines `ask_region` (offline, a framed part could not be searched).

**Privacy.** One check, `miroir.web.publishable.Publishable`, filled with the ids `PublishableImages` lets out (the rule the bundle's file is written with): every query photo before it is fetched, every thumbnail before its bytes are read and again before it leaves (`ThumbSource`, `render`). Queries whose photo may not go out are left out.

**Scoring** (`miroir.eval.h4`). Tune halves of T1, T2, T3 and T5 (T2 with the Commons query runs of the bundle's spec). A query's ranking is the cards the agent showed, then its best-so-far, then the site's photo ranking (`Engine.photo_scores`, the first look before a caption or a position); a conversation that ends without results keeps the fallback and counts as a failure. The baseline row "site" is that photo ranking alone, on the same queries; hit@1 and hit@10 with 95% bootstrap intervals and a paired bootstrap against it. `MIROIR_DATA_DIR/vlm/h4/<label>/` keeps `traces.jsonl` (each conversation's log as the site writes it, plus the visitor's answers), `traces-short.txt`, `report.json` (scores, tokens, cost, the projection to every tune query, tools used, refusals, questions by `about`, what `found` said) and, for the 10-photo test, `photos.json`. `--all` writes `eval/results/R3/H-H5-offline-mistral-large-4.json`.

**H4 before 2026-11-04.** The committed files `H-H4-S1-mistral-large-4.json` (S2, S3 alike), `H-H1-mistral-large-4.json` and `H-H3-A7+H1-mistral-large-4.json`, and the 10-photo table in results.md, come from H4's own agent (deleted): its tools over the `screening-v2-publishable-fetched+F2` gallery, its own brief and schemas, lenient filters, 10 thumbnails a look, 8 tool calls, and none of the site's method (why, best-so-far, look first, the search and stale stops, `found`, the ask rules, `more_like`). Four ways: S1 one JSON plan carried out by code, S2 the plan then a review of its top 20 as thumbnails, S3 a free loop, S4 up to 3 questions then S3, against G5 and H1 redone with the model. They describe a looser agent than the deployed one, which has never been scored on the test sets: that needs a fresh paid run.

## 8. Website

> **Built (2026-11-03).** A React app in `web-ui/` with the DSFR (`@codegouvfr/react-dsfr`), not SvelteKit, built by `make ui` into `src/miroir/web/ui/`. The home page (`#/`) is the search: one card for a photo, words or both, filters, and a **Rapide / Approfondi** switch (Approfondi is §8.1); photos of POP works float around the title. Login is one shared password set by `miroir web secret`, not accounts. What the visitor sees: [prototype.md](prototype.md). What follows is the plan, with what changed marked.

- **Photo view.** After upload, the site calls `/detect` and draws the boxes. Tapping a box, or drawing a new one, calls `/search` with that box.
- **Results.** One card per group, listed by closeness: its best-matching POP image (a Commons photo of the entity helps the search but is never shown; the card then shows its best POP image), title, place, collection, a link to POP, and a confidence level: "Très proche", "Proche" or "Ressemblance" (`miroir.web.levels`, thresholds per route in the bundle's `levels.json`, set by `miroir web levels` on the tune halves: "Très proche" right at least 80% of the time, on at most 10% of T8 and T8c searches; prototype.md). A "matched on: back of canvas" tag appears when the shown image isn't `main`. Record pages list POP images only.
- **Login.** *Changed:* one shared password and a session cookie that lasts a week, not accounts made by an admin.

### 8.1 The conversation page (step H5)

An experiment beside the usual search: the **Approfondi** side of the home page's switch, or "Aller plus loin" under a Rapide search's results (`/chat` leads to the home). Same login as the rest of the site. An open vision model leads the search, on a visitor's new photo and the live index; the same agent, unchanged, runs offline on the test sets (§7.4).

**Flow.**

1. The visitor gives a photo, words, or both (`POST /api/chat/open`). With a photo, the site's usual search (G5, with the photo's GPS position when it has one) starts at once, while the visitor writes what they want.
2. The page sends the goal: find the POP record of what the photo shows, or of the description (`DEEP_GOAL` in `web-ui/src/content.ts`); a visitor who writes again refines it. The goal is the first thing the model reads, with the photo, the visitor's words and the first look (the usual search's top 10, with their levels). The brief tells the model how a goal changes the search: one record and 1 to 5 picks for "what is it", where the records place it for "where is it", up to 10 look-alikes for "more like this", the records' author and date for "who made it".
3. The model calls tools until it shows results or asks the visitor something. Questions fit the subject (a building, a painting, an object and an archive print need different ones); the model gives 2 to 4 suggested answers, and the page always adds a free-text box (the main way to answer) and "Je ne sais pas". It may offer "Utiliser ma position". `ask_region` opens the site's framing step on the visitor's photo; the framed part comes back as an image the model can search.
4. `show_results` ends the turn: the page shows the model's summary, then the site's result cards, each with the model's short reason, under a line that says what was found. Ids the model never saw in a result are dropped. The visitor can write again ("pas celle-ci, l'église est plus ancienne"), and the model searches again.

Words alone work too: the model then has text search, thumbnails and questions, no image search and no framing.

**Tools.** Names, descriptions, schemas and handlers are in one table in `miroir.web.chat_tools`, so they could be served as an MCP server unchanged. The searches run where the engine runs: on the machine's CPU (`miroir.web.toolsearch`, `SearchService.tool_search`); `more_like` runs no model and reads stored rows. `text_search` is BM25 over record text and lists only records holding a word; its `describe` mode uses the site's own word search (A7's text vector with a little BM25), which lists records by meaning when none holds a word: T7 hit@10 17.6% against 4.8% for BM25 alone. A record with no image of its own lends its words to its entity's images, so a Palissy record whose photos Mémoire holds is found by its own words. `read_record` lets the model check a pick against the photo before it shows it, and take exact words from it for `text_search`.

Filters (base, département, commune, domain, period, `near`) favour by default, and `near` adds H2's soft prior. They cut only with `mode: "hard"` (H4's 10-photo test: a hard museum filter took the right plate from 2nd to 21st). An unknown key or value is an error naming the valid ones (for a commune, département, domain or period no record has, the closest ones records use); nothing is searched. A commune matches whichever side POP writes its article on ("Ferté-Bernard (La)" = "La Ferté-Bernard"). A search that repeats an earlier one (the same image search, or a text search with the same filters and most of the same words) is not run, and the model is told to change approach; a search that failed is not a repeat. Each visitor message allows a fixed number of searches and looks at thumbnails; past them the model must show results or ask. A tool that fails (the search engine down, a photo it cannot read) answers with an error the model reads: every tool call gets its reply, and a reply's calls join the conversation only once all are answered. A reply with no tool call gets one reminder per message (Mistral sometimes says what it will do and stops).

**Method.** The first hosted test showed the model drifting: a photo of a gold Roman dish whose rim is set with coins (held by the BnF, not in POP). The first look found gold coins, the closest things we hold. The model never looked at them; it ran five long text searches built on names it guessed, each one further off, and never asked or said the dish was not there. The code now enforces six rules, and the brief explains them. The caps they name are in `miroir.web.chat_method` and `miroir.web.chat_tools`.

1. Look before you move. When the first look lists results, no search runs until the model has called `view_results` on one of its first results. A search before that is refused with the ids to look at.
2. Say why. Each search and look needs a `why`: one French sentence on what the last result showed and what this call tests. Without it the call is refused with an error the model can fix. The page shows it above the step ("Pourquoi : …").
3. Pivot from evidence. `more_like` follows a record the model has seen. A text query outside `describe` has a word cap; longer ones are refused. The brief says the words come from the visitor, a caption read in the photo, or results already seen, never from a guessed name.
4. Keep a best-so-far and stop. The model names its closest ids in `best`; each search or look result repeats them, with the searches used. The best-so-far starts as the first look's best results. A search counts as stale when the model's next search names nothing from it as new in `best`. Past the search cap in one message without a sure match (a first-look card rated "Très proche"), or past the cap of stale searches in a row, only `ask_visitor`, `show_results`, `ask_region` and `read_record` run, and only they are offered; the model is told why and must call one. Two replies in a row whose every call is refused end the turn. The method is a state machine with no I/O (`miroir.web.chat_method`). `more_like` counts as a search. The count starts again with each visitor message.
5. Ask when unsure. The brief makes asking a first-class move (when the visitor knows what the model cannot see). The opening tells the model to ask where the photo was taken first when the site guesses a building, no position is known, no caption names the commune and nothing is rated "Très proche" (`early_question`). After a few searches in one message without a sure match, or a search whose top two scores are nearly equal, that search's result tells it to ask rather than search on blind (once a message, not after a question). A question past the cap is refused.
6. Honest end. `show_results` needs `found`. `exact` needs a first pick the model has looked at, or one the site rated "Très proche". `close` and `none` need a summary for the visitor; `none` always starts "Je ne trouve pas cet objet précis dans les collections." and may show no cards. The page heads the cards by `found` ("Les plus proches dans les collections :"), and does not repeat the model's words when a summary says the same thing.

**Logs.** Each conversation is written as JSON lines (`miroir.web.chatlog`), one file per conversation under `<day>/<id>.jsonl`: the visitor's words, each model reply (words, its thinking on Mistral's API, tool calls, cost, tokens, time), each tool call (arguments, `why`, ids listed, refusals, time), the first look's ids, and each turn's end (searches, lock, best-so-far, spending). No photo, framed part or thumbnail, no key, no position (a `near` point is written "(position)"). On the Mac they go to `~/miroir-data/chat-logs/`; on the demo machine to its state folder. `miroir demo chat-logs` copies the hosted ones to `~/miroir-data/chat-logs/hosted/`.

**Streaming.** Streams end after 110 s so no request stays open; the page resumes from the last event.

**Privacy.** The visitor's own photo, and the part they frame, go to the model: through OpenRouter, or on Mistral's own API when only its key is set (see Model). The page says so in one line and names OpenRouter. Record thumbnails go only for publishable images and Commons photos: `miroir web publishable` runs the `PublishableImages` rule on the Mac and writes the allowed ids into the bundle (`publishable.txt.gz`); every thumbnail id is checked against it before its bytes are read, and again before each request leaves. A bundle without the file sends no record image. Positions are used, never logged, and never sent: the model reads only that the visitor shared one (`near: "visitor"` is resolved on the server).

**Money.** Each conversation stops at `MIROIR_CHAT_CONVERSATION_USD` (default $0.10) and all conversations of a UTC day at `MIROIR_CHAT_DAY_USD` (default $2). A call is refused when it could pass a cap, guessing its cost from the last call's; the page then says so and offers the usual search. Each call holds that guess against the day's cap until its real cost is added (`miroir.web.chat_spend.Budget`, in the site's process), so conversations calling at once cannot each pass it. A call that timed out may have been paid for: it counts its guess. An OpenRouter answer without a cost is priced from its tokens at Mistral's prices. Each paid call is logged with its cost, the conversation's total and the day's (never the key). Mistral's answers carry no price, so the cost is worked out from the tokens at the prices typed into `miroir.jobs.mistral.PRICES` ($2 per million input tokens, $0.20 cached, $6 output: the highest quoted on release day, since Mistral's price page did not list the model yet). Check them against the bill in Mistral's console and lower them; a model with no price there is refused. The day's total lives in a file on the demo machine's disk (`chat-days.json`), so a restarted site keeps it; on the Mac in `~/miroir-data/spend/chat-days.json`, and each paid call also goes to the project ledger.

**Model.** Mistral Large 4 (open, takes images and tools), through OpenRouter when `OPENROUTER_API_KEY` is set (the owner's choice, 2026-11-02), else on Mistral's own API (`miroir.web.chat_model`). On Mistral's API the model always reasons before it answers (it refuses "none"): reasoning "low" keeps a turn quick and leaves room in the output for the thinking; only the text counts as the answer, and the thinking goes to the logs. A smoke test against the fake engine (2026-10-16, 3 conversations, 17 calls, $0.082) showed the tool calls work as written; it also led to the reminder, the separate thumbnail cap, the French-only rule for anything the visitor reads, and the commune article fix. A turn cost about $0.02-0.04 through OpenRouter. A second smoke test after the method (2026-10-16, words only, fake engine, 3 conversations, 18 calls, $0.062): the model looked before it searched, gave a why at every step, ran `more_like` from a vase it had looked at, hit the 3-search stop and the stale stop, and ended a "gold Roman dish with coins" search with `found: none` and the closest coins and dishes.

### 8.2 The MCP connector

The site is also a remote MCP server (`miroir.web.mcp`, `mcp_tools`, `mcp_photo`; official Python SDK 2.x, `mcp` in the `api` extra), so ChatGPT or Claude can search through MIROIR. `mount_mcp` adds it to the site's app when `MIROIR_MCP_TOKENS` is set: Streamable HTTP, stateless, at `/mcp/<token>` or at `/mcp` with a bearer token; its session manager starts in the app's lifespan. Tools: `search` (the site's `Engine.search`, same filters, position and card levels), `fetch` (the record page's content, `app.entity_page`) and `delegate_search` (one turn of §8.1's agent through `ChatService.open` and `send`, session `mcp:<token name>`, waited for up to `wait_seconds`, then read from its events). Tokens are named; each name has its own rate limits and conversations; the agent's caps are §8.1's, shared with the site. Image links are fetched with the checks of prototype.md, "Utiliser MIROIR depuis ChatGPT ou Claude". Images in results are publishable ones only. Each call is logged with the token's name, never the token.

## 9. Logging and privacy

- **What we log:** each search's query (image hash, box, text, filters), returned refs and timing. Query images are stored only for logged-in testers who agreed in writing.
- **Deletion:** test photos and logs are deleted at the end of the PoC.
- **Third parties:** only `publishable` collection images, Commons photos and test-set queries go to outside model services. One exception: open models on our own GPU machines (Modal until 2026-11-03, Scaleway since) embed every image for the full-sample index (§7.3, `--all-images`), publishable or not; approved by the project owner on 2026-10-13. OpenRouter never gets them.
- **Testers' photos** stay on our machines, with three exceptions:
  - *Archive print captions on the CPU site.* When a photo search (the page's, or the MCP connector's `search`, which returns the caption) takes the photo for an archive print on its card, the site paints the print over and sends the card alone to Mistral Large 4, on Mistral's own API (through OpenRouter when only that key is set), one call a photo, under a cap per day (`Settings.caption_day_usd`; at 0 nothing is ever sent). The print itself never leaves. The results page then says the card went to that model (`miroir.web.hosted_caption`).
  - *The agentic search* (§8.1) sends the visitor's photo, the part they frame, and thumbnails of publishable images to Mistral Large 4 through OpenRouter (on Mistral's own API when only that key is set); the page says so before the visitor starts.
  - *The MCP connector's `delegate_search`* (§8.2) does the same with the caller's photo and words, and says so in its description; its results, like `search`'s and `fetch`'s, link only to publishable images.

  Any other case needs the rule in §4: a closed model that wins a place in the stack, and testers who agreed in writing.

## 10. Repository layout

Data lives in `MIROIR_DATA_DIR`, outside the repository, and the exports in `MIROIR_EXPORTS_DIR` are never written to.

## 11. Sizing

| Item | First 101k records | Full POP (11.1) |
|---|---|---|
| Records with an image | 101,386 | 2,119,202 |
| Images | about 138,000 | 2,138,564 distinct files |
| Image vectors | 2 × 138,000 | 2 × 2.14 million |
| Tile vectors (not built) | about 240,000 for Rose Valland, about 1.9 million for all | about 14 × images |
| Embedding | $7.54 and about 40 minutes per model on Modal | $124 and about 14 hours (11.1, option a) |

### 11.1 Full POP: what it holds and what indexing it costs

Measured 2026-10-13 for an investment decision. Every figure below comes from the October export (§3.4), a download test on Modal, or the Modal bills of the July full run (§7.3); each says which.

The tables take about 2 minutes to build, a recount 40 s. The download test ran on Modal (its code went with the rest of the Modal code on 2026-11-03).

**Mappers.** Joconde, Mémoire and Rose Valland keep their July fields. Mérimée: title `TICO`, period `SCLE` and `DATE`, place `REG`, `DPT_LETTRE`, `COM`. Palissy: title `TITR` then `TICO`, domain `CATE`, same places. Muséofile: museum name `NOMOFF`, `HIST` and `ATOUT`, domains `DOMPAL`. Two skips are new. The bucket keeps copies of Joconde images under other names (`M500145_0001074_P.JPG` beside `0001074.jpg`, or the same name in other letter case): the mapper keeps one file per name (`RENAMED_COPY`, 800,401 files, half of Joconde). Old links and documents in image lists (12,761 PDFs, web addresses, `[object Object]`) are skipped (`NOT_AN_IMAGE`).

**Publishable.** Same rule as today where the field exists: Mémoire `DIFF`. The open-data Joconde file has no `DIFFU`, so a Joconde record is publishable only when the July export holds it with `DIFFU` other than "non": 28,404 of 605,160. Mérimée and Palissy have no rights field; a record is publishable when every image it lists is a Mémoire photo of a Mémoire record that allows reproduction; a file of its own in the bucket (`merimee/<REF>/…`) has no rights source and closes it. Rose Valland: publishable, as today. Muséofile: not publishable until a rights source exists. Unknown means not publishable: a missing `DIFF` or `DIFFU` closes the record, and a list value is read whole. `build-full` stops when a Mémoire line has no `DIFF` field or when no Mémoire record comes out closed, the signs that the export did not map the rights column. In all, 1,097,443 distinct images (51%) may go to outside services (counted before Mérimée and Palissy bucket files and Muséofile were closed; the next build gives the new count). This does not limit our open models on Scaleway (§9).

**What "all of POP" holds.** Every POP record with an image and an open-data record (Enluminures, 76,373 records read one page at a time, is not in the export):

| Base | Records with an image | Image rows | Files no other base lists |
|---|---|---|---|
| Mémoire (photos) | 1,269,145 | 1,269,145 | 1,269,145 |
| Joconde (museum objects) | 605,160 | 850,241 | 850,241 |
| Palissy (objects in buildings) | 201,642 | 555,504 | 33 |
| Mérimée (buildings) | 39,642 | 787,724 | 0 |
| Rose Valland (MNR) | 2,400 | 17,180 | 17,180 |
| Muséofile (museums) | 1,213 | 1,965 | 1,965 |
| **All** | **2,119,202** | **3,481,759** | **2,138,564** |

The export's metadata counts 4.3 million images; half are copies. Mérimée and Palissy add no file: their images are Mémoire photos that point to them (1,253,329 files are listed by two bases or more), and the July full run already treats those photos as views of the building or object. The bucket also holds Mémoire photos for about 2.15 million refs with no open-data record; with no record to describe them, they are left out.

| Kind | Distinct images | Buildings or objects |
|---|---|---|
| Building: Mérimée, Muséofile, Mémoire photos linked to a PA record | 729,402 | 41,001 |
| Object: Joconde, Palissy, Rose Valland, Mémoire photos linked to a PM record | 1,394,180 | 809,454 |
| Mémoire photo linked to neither | 14,982 | 19,194 |

Buildings have many views (18 images each on average); objects mostly one or two.

**Download test** (`fetch-probe`, 922 images drawn with seed 20261012 from the distinct files, Modal CPU containers with 2 cores, one download each, no retry). One container, a fresh batch of 120 images at each level:

| Requests at once | Images/s | MB/s | Median download | 95th percentile | Failed |
|---|---|---|---|---|---|
| 4 | 14.9 | 10.4 | 0.14 s | 0.60 s | 0 |
| 8 | 24.6 | 19.5 | 0.13 s | 0.61 s | 0 |
| 16 | 40.0 | 29.4 | 0.15 s | 0.77 s | 1 (empty file) |
| 32 | 50.3 | 32.7 | 0.29 s | 0.94 s | 0 |

The test stops climbing when the median download doubles: at 32 it did, so 16 is the safe level per container. Four containers at 16 at once (193 images) gave 65 images/s with no error. The batches last 1 to 8 seconds, too short to show what the bucket does over hours. The July image fill gives that: 137,775 images, billed as 14 minutes of 8 containers at 16 requests each (128 at once), 161 images/s (20 per container, writes to the volume included), with 3 refusals (HTTP 403) and no sign of throttling. Plans below use 161 images/s.

Failures: 2 of 922 in the test (0.2%: one empty file, one file Pillow cannot read), no 404, no timeout, no server error. The July fill lost 0.8% (missing from bucket and IIIF, or unreadable); plan on 1%. Mean file size, by base (test sample): Mémoire 0.18 MB, Joconde 0.24 MB, Muséofile 0.37 MB, Rose Valland 4.8 MB (12 megapixel scans). Weighted by base: 0.24 MB a file, so 0.52 TB to download for everything; a 512 px JPEG keeps 48 KB (mean of 23,490 in the local cache), 102 GB for everything.

Within a record, one picture saved twice is rare once renamed copies go: 4 of 77 images in 30 Joconde records with several images (3 the same file, 1 the same picture by perceptual hash), 1 of 52 in 25 Muséofile records. About 1% of all images; not worth a pass of its own.

**Answer to §12 question 2:** the bucket is fast enough. At the level already used in July, all 2.14 million files come down in about 4 hours; no bulk copy from the POP team is needed. Tell them before the run: 0.5 TB over 4 hours from one address range.

**Cost model.** From the Modal bills of the July full run (spend ledger, L4 GPU with 4 cores and 16 GB, $1.12 an hour):

| Step | Paid | Images | Per million images | Speed |
|---|---|---|---|---|
| Fill: download, shrink to 512 px, store | $0.24 | 137,775 | $1.74 | 161/s with 8 CPU containers |
| A7 EmbeddingGemma 2 | $5.08 | 121,442 | $41.81 | 7.4/s per L4 |
| A3 MegaLoc | $2.14 | 118,961 | $17.98 | 17.2/s per L4 |
| **Both models** | | | **$61.52** | |

The $7.54 of §7.3 covered 137,775 images, but 21,785 of them reused earlier vectors; per image paid, the July run cost $61.52 per million, not $55. Its bills include one crash and restart (a scan over Pillow's pixel limit), so the rate already carries some waste. The Commons gallery run (F2, 10,221 images) cost $49.5 per million; the July rate is the cautious one. The 119,188 images already embedded in July keep their ids and are reused (`--reuse`).

**Options.** Times assume the July set-up: 8 containers fill, then 8 L4s run A7 while 3 run A3. A7 and A3 take about the same time; twice the GPUs halves the time at the same cost. The "with margin" column adds 25% for failed chunks and restarts.

| Option | Images | New to embed | Cost | With margin | Wall time | A7 vectors (fp16) | A3 vectors fp16 / fp32 |
|---|---|---|---|---|---|---|---|
| (a) everything | 2,138,564 | 2,019,376 | $124 | $155 | 14 h (fill 3.5 h, then A3 10.8 h) | 3.3 GB | 36.1 / 72.3 GB |
| (b) each record's cover | 1,877,951 | 1,795,330 | $110 | $138 | 12.7 h | 2.9 GB | 31.7 / 63.5 GB |
| (b′) one image per building or object | 859,906 | 820,807 | $51 | $63 | 5.8 h | 1.3 GB | 14.5 / 29.1 GB |
| (c) step 1: buildings | 729,402 | 689,227 | $42 | $53 | 4.9 h | 1.1 GB | 12.3 / 24.6 GB |
| (c) step 2: objects and unlinked photos | 1,409,162 | 1,330,149 | $82 | $102 | 9.4 h | 2.2 GB | 23.8 / 47.6 GB |

(b) as asked saves little: a Mémoire record is one photo, and Mémoire is 59% of the files. (b′) keeps one image per building or object: the cover of its own Mérimée, Palissy or Joconde record, else its first Mémoire photo. It halves the cost, but a building then has one view, where today's results on phone photos of buildings come from having many (T2: buildings with Commons views in the index are found 58.6% of the time in the top 10, against 24.9% without; §7.3, prototype.md). (c) costs the same as (a) in two steps and lets us stop after step 1.

**What the serving side must hold.** Raw, no compression (compressed vectors: last paragraph of this section). A7 is 768 numbers a vector, A3 8,448; fp16 takes 2 bytes a number, fp32 4. In October 2026 the site kept 147,000 vectors of each model, about 2.5 GB, on one L4 (24 GB) beside four models, the caption reader alone about 9 GB.

- (a): 39 GB in fp16 (79 GB in fp32). No longer fits an L4: it needs an 80 GB GPU (an A100 costs about 2.7 times the site's L4 per hour while awake), the vectors in CPU memory (a container with 48 GB or more; one search reads all 36 GB of A3 vectors, an estimated 2 s on CPU against 20 ms on an A100), or compression. A cold start must also load 39 GB from the volume, where the October 2.5 GB took part of the 50–110 s.
- (c) step 1: 13.4 GB in fp16. Fits an L4 only if the caption reader leaves the GPU; else an L40S (48 GB, about twice the L4's price).
- Records: 2.1 million instead of 101,000 for the record pages and the BM25 word index; the tables take 330 MB on disk.

**What these figures assume.** Modal prices of 2026-10-12 (they were in `jobs/modal_spec.py`, removed on 2026-11-03). The same models, sizes and code as July; a GPU that ran faster or slower changes cost in step. Image mix: the July run held the same kinds of images, but more large Rose Valland scans (12% of images against 1%), which slow the fill; the models read 512 px copies, so file size does not change what they cost. Download speed from 14 minutes of July fill, not from hours; a slower bucket over hours lengthens the fill, not the cost (CPU time costs $1.74 per million). One percent of images will fail and get no vector.

**Compressed search vectors (results.md "Storage for all of POP").** Raw, (a) needs 39 GB of GPU. Stored as `full-f2-shortlist` is (`IndexSpec.a3_shortlist_dims`, `miroir.web.store`), for the 2.14 million files of (a): EmbeddingGemma 2 (3.3 GB, float16) and MegaLoc reduced by PCA to 1,024 dims (4.4 GB in float16, 2.2 GB in int8) on the GPU; every MegaLoc vector whole in int8 (18 GB) in host memory. A photo search shortlists the 2,000 closest images by each model, then scores the shortlist exactly: every tune set within 1 point of today. Images off the shortlist keep their reduced cosine, capped at the lowest exact one, so they stay in the ranking (words can still lift them) and both models are min-max scaled over the same entities; until 2026-11 they scored -inf, which the 1-point figure was measured with. On an L4 at 3 million images (a ceiling) the vector step takes 87 ms and today's NumPy ranking 236 ms. So in October all of POP looked set to run on the site's L4 (24 GB): 7.7 GB of vectors beside the models (about 12 GB with the caption reader; never measured together), with 48 GB of host memory: about $1.37 an hour while awake, against $1.18 then. *Built instead (results.md, "A site without a GPU"):* a CPU machine with no GPU (POP2-HM-8C-64G, €0.42 an hour) serves `pop-full-crops-cpu`, 4.8 million image rows, in 25 to 27.6 GB of memory, with FAISS IVF-PQ shortlists, EmbeddingGemma 2 scanned in int8 and MegaLoc rescored from disk; a photo search takes about 7 s (§1).

## 12. Open technical questions

1. ~~Which POP bases does the full export contain, and how many images?~~ Answered in 11.1: six bases with images, 2,119,202 records, 2,138,564 distinct image files.
2. ~~Is the POP asset bucket fast enough to download millions of images, or do we need a bulk copy from the POP team?~~ Answered in 11.1: fast enough, about 4 hours for everything at 128 requests at once.
3. Does fp16 or byte encoding of tile vectors cost too much accuracy on T4? *Moot: tiles were not built. For whole-image vectors, int8 loses nothing (results.md, "Storage for all of POP").*
