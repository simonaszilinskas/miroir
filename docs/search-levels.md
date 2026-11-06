# Search levels and the move to Scaleway

Plan set 2026-11-02, cut down the same day. The ministry's Scaleway project ("Miroir") replaces Modal for compute: GPU machines and Object Storage in Paris. Spend cap: €100 without asking again.

## Why

- The site searches 147k images. POP holds 2.14M distinct images in 2.1M records. The two targets the ministry has named (APMH047981, the Vétheuil altarpiece, and APMH00020986, the Virgin and Child of Thoisy-le-Désert) are not in the July export, but both are in our own POP download. Other tools on the market (Arte-fact: 3M objects) search everything; so must we.
- Today's search compares a whole photo with whole photos. It cannot find a part inside a whole: a carved group from a sale catalogue against the 1896 photo of the altarpiece it came from, where the group covers about 3% of the frame.

## What changes

1. **Index every image of POP.** All 2.14M distinct images, every collection, publishable or not (our own models only), with A7 and A3 as today.
2. **Crop vectors.** Each photo also gets vectors for its parts (2×2 and 3×3 grids and the detector's outlines), so a visitor's photo of one part can meet the part of a POP photo where it stands. A record takes the score of its best crop. Same models, same ranking.
3. **Two levels on one page.**
   - **Instant** (under 2 s, free): today's search, crops included.
   - **Deeper** (1–3 min, a few cents): the agent (Mistral Large 4) already on `/chat`. It looks at the photo, writes the words a record would use ("Mise au tombeau, retable flamand"), searches, reads records with `read_record` and asks the visitor questions. "Chercher plus loin" starts it from the Instant search, keeping the photo, the framing and the words.

Nothing else is added unless the measurements below call for it. Held back: AMES re-ranking and point matching (SuperPoint + LightGlue), for the case where crops find the whole but rank it too low; DINOv3, which lost to A7 and A3 in R1.

## Indexing

1. Download all 2.14M images to Object Storage, at the largest size POP serves up to 1,024 px on the long side. Report every image that fails, by collection and reason.
2. Whole-photo vectors, A7 and A3. A3 for 2.14M images is 36 GB at full length, so test a shorter A3 (1,024 numbers) on the tune sets first, from the stored vectors on the Mac (no model).
3. Crop vectors. How many crops per photo, and with which model, is set from the measured speed of the GPU so that the whole run stays within €100: every image gets crops, the grid's fineness is what moves.
4. Words: the existing word index over all 2.1M records.
5. A coverage report: every record with an image has vectors, or the reason it does not.

## Measures

On VET (3 Vétheuil images) and PARTS (360 detail → whole pairs from POP, tune and sealed halves), plus T2, T2b, T8c and H4 so nothing gets worse:

1. Today's search on the full index.
2. The same with crops.
3. The agent.

## Order of work

1. Move the jobs and the query search from Modal to Scaleway. (Done 2026-11-03: the jobs run on Scaleway machines and the site on the demo machine; the Modal code is gone.)
2. Build VET and PARTS. (Done: `miroir testsets vet`, `miroir testsets parts`.)
3. Download and embed everything; build the full index on Scaleway. (Done 2026-11-03: bundle `pop-all`, below.)
4. Crop vectors; measures 1 to 3. (Crops built and measured 2026-11-03: bundle `pop-all-crops`, below; not deployed yet. The agent, measure 3, is still to do.)
5. One page with Instant and Deeper; deploy on Scaleway. (Deploy done 2026-11-03: the site serves `pop-all` on the demo machine, `miroir demo up`; prototype.md, "Hosting". On VET today's search puts the target first for VET-1 and VET-3, fourth for VET-2. The one page is still to do.)

### What step 3 built (2026-11-03)

- **Images.** 2,156,747 distinct files in the `miroir-images` bucket, 3,798 of them failed (0.18%): 1,700 not an image, 985 missing on POP, 803 unreadable, 303 refused (HTTP 403), 7 that the GPU could not read.
- **Vectors.** July's 136,731 files kept their vectors; the other 2,016,218 were embedded with A7 and A3 on five L40S machines (one test run, then four side by side for 6 h 10 min each), at 23 images a second per machine. Cost €35.
- **Bundle `pop-all`.** 27.4 GB in the `miroir-index` bucket under `pop-all/`: 2,257,225 image rows (Commons photos included), 2,135,437 records, 885,596 buildings and objects. A3 is kept as a 1,024-number shortlist (4.6 GB, for the GPU) plus every full vector in int8 (19.1 GB, in memory); A7 3.5 GB.
- **Coverage.** 2,133,636 of the 2,136,583 records with an image have vectors (99.86%); per collection 99.75% (Rose Valland) to 100% (Museo). Both targets are in: APMH047981 (Vétheuil, PM95000723) and APMH00020986 (Thoisy, PM21002346).
- **Spend.** €39.95 of the €100 on Scaleway so far, all jobs included. Crops at the same speed would cost about €35 per crop per image for A7 and A3 together, so step 4 must pick fewer crops or A3 alone.

### Crop slice test (2026-11-03)

Before paying for crops of all of POP, a cheap test: do crop vectors find a whole from a photo of its part? Full figures and method in [results.md](results.md), "Crop slice test".

- **How.** A gallery of 20,000 `pop-all` images: every image of the answers of VET, PARTS tune, T3 tune and 100 seeded T2 tune queries, plus 8,339 others drawn with a fixed seed. Each photo cut into a 2×2 grid (windows of 60% of each side, so neighbours share 20%) and a 3×3 grid (40%, sharing 10%): the overlap keeps a part that sits on a grid line whole in one window. MegaLoc (A3) only. An image scores the best of its whole and crop cosines; ranking as on the site. Every L4, L40S and H100 was out of stock all morning, so it ran on a RENDER-S (Tesla P100) at 48 crops a second, smaller than the planned 50,000 images and without EmbeddingGemma 2 (A7) crops. Cost €3.10, the failed starts included.
- **Crops find wholes.** PARTS hit@10 over the whole index, estimated: 58.3 today, 66.7 with 2×2, 78.9 with 2×2 + 3×3, 76.7 with 3×3 alone. Altarpieces, furniture, stained glass and paintings gain most; statues were already found; building details barely move (half of them are black-and-white Mémoire photos, which the site ranks by A7 alone).
- **Nothing gets worse.** T3 hit@10 82.8 → 89.9, T2 65.0 → 68.0. Crops put a wrong record first for 1 T2, 2 T3 and 2 PARTS queries, and the right one first for 2, 6 and 26.
- **VET.** The altarpiece comes first for all three photos with or without crops, through its other photos. Through the photo from before 1896 alone, crops do not help: the carved groups fill about 3% of that photo, a 3×3 window 16%.
- **Next.** 3×3 alone gives nearly all the gain for 9 crops a photo: about 19 million MegaLoc crops, 40 hours of L40S, about €58, more than the €55 left of the €100. Serving them whole would take 163 GB in int8, so crops must be stored shorter (1,024 numbers, 20 GB), which this test did not measure. Measure that on a slice first (about €2 on an L40S), then decide between 3×3 for every photo and 2×2 (€26).

### Short crops (2026-11-03)

Crops kept whole would weigh 163 GB in int8. On the slice, shortened crops (PCA 128 to 1,024 axes) alone keep most of PARTS' gain but let look-alike crops pass the right record: T2 hit@1 falls from 68 to 59–64, at every length and weight. Picking crops with 128 axes and scoring the picked ones whole matches whole-length crops on PARTS, T2 and T3. So crops are kept in both forms: 128 axes on the GPU (2.5 GB) and whole vectors in int8 on a disk of their own (164 GB). MegaLoc in float16 runs three times faster than float32 for the same vectors (cosine 0.9996 at worst). Full figures: [results.md](results.md), "Short crops".

### Crops of all of POP (2026-11-03)

- **Built.** 19,376,523 crops (3×3 windows of 40%) of the 2,152,947 stored files (7 unreadable), on one L40S and six L4 side by side, 3 h 50 min, €23.39. Bundle `pop-all-crops` in `miroir-index`: `pop-all` (27.4 GB) plus the crops (2.6 GB for the GPU, 164 GB of whole vectors for disk).
- **Measured** over all of POP, tune halves, with the site's code, crops off → on (hit@1 / hit@10): PARTS 42.8 / 58.3 → **53.9 / 71.1**; T3 54.5 / 82.8 → 57.6 / 85.9; T2 53.7 / 64.9 → 55.4 / 64.3; T2b 78.0 / 88.0 → 78.4 / 88.3; T5 26.9 / 41.8 → 28.1 / 42.8; T1 unchanged; VET the altarpiece first for 2 of 3 photos, as before. Full figures: [results.md](results.md), "Crops of all of POP".
- **Cost of a search.** Expected 0.65 s end to end against 0.25 s today, with the short crops on the GPU. Deployed 2026-11-04 on an L4, they did not fit (every photo search ran out of memory), so the CPU picks them: 2.4–3 s a photo search, 2.3 s at the median with 12 at once.
- **Serving.** The demo machine needs a 200 GB Block Storage volume for the whole crop vectors (about €19 a month). To install it, demo machine on (`uv run miroir demo up` first):

  ```sh
  cd /Users/simonaszilinskas/miroir && uv run miroir demo crops
  ```

  It makes, attaches and mounts the volume the first time, then installs `pop-all-crops` (only the crop files come down: the files it shares with `pop-all` are linked on the disk), and `demo up` keeps serving it afterwards. Back to the search without crops: `uv run miroir demo install --index pop-all`. On the L4 the crops add about 2.5 GB of GPU memory to the 19 of 23 GB the site uses; check `uv run miroir demo status` after the first searches. Without a GPU the crops are scored on the CPU (not measured).
- **Next.** Paused until the ministry's full data export arrives: its new images get vectors and crops in one pass, and the index is rebuilt once. The crop job writes whole pieces of the file ids, and new files fall into pieces already written: that run must redo the pieces that gained files (or start a new job name).

### The ministry's dump (2026-11-05)

The ministry sent POP's database as a mongodump in a zip: Palissy, Mérimée, Joconde, Mémoire, MNR and Autor, with no photos. `enluminures` is not in it. The zip stays read-only and private.

```sh
uv run miroir records build-dump --dump <zip> --bucket-files <json>   # full-dump/ tables, 9 minutes
uv run miroir scw dump-lists --stored <ids.txt> --upload              # what is left to fetch, by host
uv run miroir scw pop-download --shards 0,1,2,3 --of 8 --job dump-pop --list-key lists/dump-pop.parquet --max-hours 3
uv run miroir scw pop-download --shards 0 --of 1 --workers 8 --rate 4.5 --small --job dump-www2 --list-key lists/dump-www2.parquet --max-hours 6
uv run miroir scw dump-finish --jobs dump-pop:8,dump-www2:1,dump-extra:1
```

- **Tables.** The loader streams the zip and keeps only the fields the mappers read, so internal fields cannot reach a table. Every `pop-all` record keeps its ids, text and files: July's and `pop-all`'s vectors stay valid. It gains new files and fresh rights. Joconde now reads `DIFFU` itself. Palissy, Mérimée and Autor take their photos from the `MEMOIRE` list. A record of the dump's bases that the dump lacks stays, closed.
- **Rights.** Mémoire opens only on an empty `DIFF` or "communication libre". The dump also holds "tous droits réservés" and "reproduction interdite", which the old rule let through. A web link has no rights source, so it closes a Palissy or Mérimée record.
- **`CONTIENT_IMAGE` is not used.** It says "non" on records whose POP pages show a photo.
- **One file per photo.** Rows share a file when the path matches whatever the encoding, case or Unicode form, and a `www2` link shares a POP file with the same name. In a sample of 8 pairs, 7 were the same picture and 1 the same photo at another crop.
- **Failures.** POP's bucket holds a 16 KB "Page inexistante" web page in place of about 21,000 photos, nearly all ARN and ARR. `dump-finish` takes every file that is no photo out of the tables, drops records left with none, and writes `failed-photos.csv`.
- **Paris Musées.** 371,462 links stay in the tables, without a photo. Their site's terms ban robots and automatic extraction, and the links are 300 px thumbnails, so we wait for an answer from Paris Musées.
- **Vectors.** Pieces are written once, so the dump's files go to `vectors-dump/`, and `lists/embedded.txt` names what must not be embedded again (`scw pop-embed --dump`). Files stored after their piece was written take a second pass under `vectors-dump-2` (`scw dump-second-pass`).
- **Crops.** Spec `dump-3x3` lists the new files and keeps the first run's projection, so the two sets serve as one (`scw crop-dump-spec`, `scw crop-embed --dump`).

Measured on 2026-11-05 and 6:

| Step | Machines | Time | Cost |
|---|---|---|---|
| Download, POP | 2 GP1-M | 54 min | €0.71 |
| Download, `www2` at 4.5 a second | 1 POP2-2C-8G | 4 h 52 | €0.44 |
| A7 and A3, 1,684,592 files | 2 L40S, 2 L4, then fewer | 32.5 machine hours | €34.98 |
| 3x3 crops, 15.2M | 1 to 2 L40S, 1 L4 | 10.9 machine hours | €14.85 |
| `pop-full`, crops, CPU form, one failed run included | 1 POP2-HM-16C-128G, 1 POP2-HC-16C-32G | 5.4 machine hours | €5.49 |

An L40S embeds 23 files a second, an L4 9.4. An L40S cuts and embeds 500 crops a second.

- **What exists.** 3,837,546 photos stored (415 GB). `pop-full`: 4,785,530 image rows, 4,037,903 records, 2,750,570 entities. `pop-full-crops`: 34,537,851 crops. `pop-full-crops-cpu`: the form the site serves (192.6 GB).
- **Left out.** 49,795 image rows whose file is no photo, missing or refused (`failed-photos.csv`), 32,812 records with them. 233,499 Joconde records with only a Paris Musées link. `enluminures`.
- **Serving.** 25 GB at rest and 27.6 GB at most, 19 GB of it the catalog. A photo search takes 7.3 s with crops and models on POP2-HM-8C-64G. Searches run one after another: four at once take 25 s each.
- **Scores.** Tune halves, 1,718 queries, on the serving machine, with crops: hit@10 T1 59.4, T2 62.0, T2b 88.0, T3 85.9, T5 42.6, PARTS 70.0, VET 3 of 3. `pop-all-crops`, on a GPU: 59.4, 64.5, 88.3, 85.9, 42.8, 71.1, 3 of 3. Hit@1 falls most on T2, from 55.8 to 47.7: 2.2 times the images to confuse a phone photo with, and the indexes' shortlist in place of a full scan. The two causes have not been measured apart.
- **Tune queries.** 11 of 1,954 lost their photo and are left out of the bundle's calibration: T1 1, T5 9, T8 1.
- **Swap.** The root disk holds one bundle. `demo crops --new-volume` puts all of a new bundle on a second volume and leaves the old one; `demo crops --go-back` returns to it.
