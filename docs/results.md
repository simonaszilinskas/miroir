# MIROIR: results

The lab notebook of the proof of concept: every evaluation run, in the order it happened, with what we expected beforehand and what we learned. For the website as it stands, read [prototype.md](prototype.md).

One section per round of [experiments.md](experiments.md). Before each round, write what we expect and why. After it, add the table and what we learned.

Runs before 2026-11-03 ran their open models on Modal; later runs use Scaleway GPU machines.

**Reading these numbers (2026-11-04).** Every score below is on a tune half, in-sample: the options, weights and thresholds were chosen on the same queries, so the headline figures are optimistic until round R4 opens the sealed halves once (`miroir eval r4`, experiments.md §5). In particular:

- T1 with its caption (89.1 hit@10) picked the caption weights on those 138 prints; T3's first-view order (77.8 hit@5) was picked on those 99 crops.
- "Très proche" right about 8 times in 10 is the target the level thresholds were set to reach (`VERY_CLOSE_TARGET`), on the same searches: true by construction.
- T3 measures finding the outline and matching a crop to its record: its answers are other crops of the same room photo (technical spec §7), not the work in a visitor's photo.
- T2b is mostly one museum (529 of 573 queries from the Musée Saint-Raymond), many photos are the museum's own or a few regulars' uploads, and a few same-photo copies remain.

Code fixed on 2026-11-04 changes how some runs below would score; none has been run again (no data on the machine that made the fix). Ties with a wrong record now count against a query (records that share an image score 1.0), intervals resample buildings or room photos instead of queries (T2 is 1,000 photos of 385 buildings: its intervals were too narrow), T8 hides the F2 Commons photos of its building, the type guess no longer trains on sealed query images, T1 hides copies of its shoot held by Mérimée records and T5 the copies of its query in the same record, and the H1 and H4 word search index descriptions cut as the site cuts them. The site-ranking measurement used by "Sure answers", "E1 in the website" and step C routed every photo guessed a building to the archive bucket (it passed no chroma). In practice little moved: the sure margin and the re-ranking read object searches, and the room photos of step C are black and white, which is the archive bucket anyway; only the T8c building searches of "E1 in the website" ran on EmbeddingGemma 2 instead of MegaLoc. Re-measure all of them on the full export.

## R0: harness check

Expected (written 2026-10-12, before any run): DINOv2 ViT-g/14 (`facebook/dinov2-giant`), class token after the final LayerNorm, shortest side 256 then centre crop 224, cosine, top 128, lands within 2 points of 48.9 mAP (DINOv3 paper, Tables 9 and 23) in one of the three directions. Our guess: "all" (both directions pooled) lands nearest, near 49, with archive → street view and street view → archive a few points either side of it. Archive photos are greyscale and often odd crops, so we expect street-view queries (searching the archive) to score lower. If no direction lands within 2 points, suspect preprocessing first (resize, crop, colour), then the AP formula.

Second check, expected (written 2026-10-12, before any run): DINOv3 ViT-7B/16 (`facebook/dinov3-vit7b16-pretrain-lvd1689m`), same protocol, lands within 2 points of 56.5 mAP (same tables). It is the only DINOv3 size with a published AmsterTime score; the distilled ViT-L and H+ have none. It runs in bf16 on an L4, since float32 needs a 48 GB GPU.

Results (2026-10-12). DINOv2 ViT-g/14 on Modal (L4, float32), run `R0-dinov2-giant-224-amstertime`, $0.36 (17 minutes, most of it reading files one by one from the volume; fixed since). mAP with 95% intervals:

| Direction | Queries | mAP | Hit@1 | vs 48.9 |
|---|---|---|---|---|
| old: archive → street view | 1,231 | **50.7** [48.4, 53.3] | 40.4 | +1.8, within 2: **pass** |
| all: both pooled | 2,462 | 46.7 [45.0, 48.4] | 36.6 | −2.2 |
| new: street view → archive | 1,231 | 42.7 [40.2, 45.1] | 32.7 | −6.2 |

What we learned:

- The harness passes: archive queries land 1.8 points from the published 48.9. That is the direction the AmsterTime paper's text describes, so the DINOv3 paper likely reports it.
- Our guess on direction was wrong: "all" is not nearest, it sits 2.2 below. Street-view queries searching the archive do score lowest, as guessed, by 8 points.
- "all" equals the DINOv2 paper's own ViT-g figure (46.7). That may be the protocol behind the two papers' 2.2-point gap.

DINOv3 ViT-7B/16 on Modal (L4, bf16), run `R0-dinov3-vit7b16-224-amstertime`, $0.18:

| Direction | Queries | mAP | Hit@1 | vs 56.5 |
|---|---|---|---|---|
| new: street view → archive | 1,231 | **57.1** [54.7, 59.3] | 44.8 | +0.6, within 2: **pass** |
| all: both pooled | 2,462 | 59.0 [57.4, 60.6] | 47.1 | +2.5 |
| old: archive → street view | 1,231 | 61.0 [58.5, 63.4] | 49.3 | +4.5 |

- Both checks pass, but not in the same direction: DINOv2 matches its figure on archive queries, DINOv3 on street-view queries. So the paper's direction stays unknown, and a 2-point bar on one direction is looser than it looks. The harness itself (preprocessing, cosine, AP cut at 128) is not in doubt: both models land within 2 points in some direction, with the expected 8–12-point gap between them.
- DINOv3 7B beats DINOv2 g by 12–14 points in every direction, as the paper reports. It ran in bf16, not float32; that may move scores by a fraction of a point.

## R1: image models alone (step A)

Expected (written 2026-10-12, before any R1 score): on the 19,212-image publishable screening gallery, scored on queries a closed model may see, the DINO family (A1, A2) should win T1 and T5: published instance-retrieval scores put DINOv2 and DINOv3 well ahead of text-aligned models (Oxford-H, Met, AmsterTime). We expect the two closed embedders, Gemini Embedding 2 (A9) and Voyage multimodal 3.5 (A10a), to be weaker on T1's archive building photos, which are greyscale shots of one building from different angles, where meaning-level likeness pulls in other buildings of the same kind. They may do better on T3, where query and answers are crops of the same negative, and on T5 museum objects. Between the two, no strong guess; Gemini has the larger vectors (3,072 against 1,024). T8 waits for the not-found measure.

Results: A9 and A10a first; open models join when their runs exist. Each closed-model score uses `--gallery screening-20k-publishable --publishable-queries` (T1 500, T3 99, T5 449 queries); score open models the same way to compare them.

### T1 rule changed after seeing a score (2026-10-12)

We changed T1 after seeing A9's score on it, and say so plainly: the new T1 is not a set chosen blind. A9 (Gemini Embedding 2) scored 90.8% hit@1 on the old T1 tune half. Looking at its hits, 443 of 453 were a photo from the query's own shoot (same photographer and year), 298 of them the very next ref: the next frame on the same film, the same card layout, the same light. 357 of the 499 queries had no answer outside that shoot. So the old T1 measured finding a sibling print, not knowing a building from another visit.

New rule (technical spec §7): a T1 query no longer sees any photo of its building from its own shoot, and buildings photographed in one shoot only are dropped. T1 goes from 1,000 queries (500 / 500) to 273 (139 / 134); halves and galleries are unchanged, so A9's vectors still serve. T3, T5 and T8 are unchanged: their closest pairs are other faces of the same object or other buildings, not copies.

A9, tune half, gallery `screening-20k-publishable-fetched` (19,105 images), queries a closed model may see:

| Set | Rule | Queries | Hit@1 | Hit@10 | mAP |
|---|---|---|---|---|---|
| T1 | old: only the query's own record hidden | 499 | 90.8 [88.2, 93.2] | 94.6 [92.6, 96.6] | 92.1 [89.9, 94.3] |
| T1 | old, on the 138 queries the new rule keeps | 138 | 92.0 | 94.2 | |
| T1 | new: the query's whole shoot hidden | 138 | **33.3** [26.1, 40.6] | **51.4** [44.2, 59.4] | 38.9 [32.1, 46.0] |
| T5 | unchanged | 443 | 34.8 [30.5, 39.1] | 51.2 [46.3, 55.5] | 41.0 [36.9, 45.1] |

What we learned:

- On the same 138 queries, hit@10 falls from 94% to 51% once the shoot is hidden. Nearly all of A9's old T1 score came from same-shoot siblings.
- A9 now sits far below T1's 80% top-10 bar. The bar was set against the old set; keep it until an open model has run on the new one.
- 139 tune queries give intervals about ±8 points. Only 957 of the 3,163 buildings have photos from two or more shoots, so a larger T1 means drawing from those 957, which moves the screening gallery and needs every run embedded again.

A10a (Voyage multimodal 3.5) against A9 (Gemini Embedding 2), same gallery and queries, paired bootstrap (`miroir eval compare`):

| Set | Queries | A10a hit@1 | A10a hit@10 | A9 − A10a, hit@10 | A9 − A10a, mAP |
|---|---|---|---|---|---|
| T1 | 138 | 29.7 [22.5, 37.7] | 40.6 [33.3, 49.3] | +10.9 [+5.1, +16.7] | +5.3 [+0.6, +10.2] |
| T3 | 99 | 28.3 [20.2, 37.4] | 64.6 [55.6, 74.7] | +19.2 [+11.1, +28.3] | +24.9 [+18.1, +31.4] |
| T5 | 443 | 32.1 [27.5, 36.6] | 43.6 [38.8, 48.1] | +7.7 [+4.5, +11.1] | +4.4 [+2.0, +6.7] |

What we learned:

- A9 beats A10a on every set beyond the error bar for hit@10 and mAP. At hit@1 they tie on T1 and T5. Gemini is the closed reference to beat; Voyage adds nothing over it.
- Both runs cost about the same: $2.22 (A9) and $2.28 (A10a) for 19,212 images. A9's run file says $3.25 because an earlier attempt died at 8,004 images, before runs saved their progress.
- 107 of the 19,212 images could not be fetched (84 missing from the bucket and the IIIF service, 23 broken files), so both runs score on `screening-20k-publishable-fetched` (19,105 images). Score open models on that list with `--publishable-queries` to pair with these.

### Open models on Modal (2026-10-12)

Same gallery (`screening-20k-publishable-fetched`, 19,105 images) and queries as A9 and A10a (T1 138, T3 99, T5 443), tune halves. Each cell: hit@1 / hit@10, 95% interval in brackets. Cost: the Modal run, by the published price.

| Option | Cost | T1 | T3 | T5 |
|---|---|---|---|---|
| A7 EmbeddingGemma 2, 512 px | $1.05 | **36.2** [29–44] / **50.0** [43–58] | **56.6** [47–67] / 84.8 [78–92] | 33.4 [29–38] / 48.1 [43–53] |
| A3 MegaLoc, 322 px | $0.27 | 20.3 [14–27] / 29.7 [22–37] | 55.6 [46–66] / **85.9** [79–92] | **39.5** [35–44] / **62.5** [58–67] |
| A4 SigLIP 2 so400m, 384 | $0.27 | 23.2 [17–30] / 37.0 [29–45] | 49.5 [39–60] / 80.8 [73–88] | 29.3 [25–34] / 47.6 [43–52] |
| A5 PE-Core L, 336 | $0.45 | 23.2 [17–30] / 35.5 [28–43] | 45.5 [35–55] / 79.8 [71–88] | 30.7 [26–35] / 49.7 [45–54] |
| A8 Qwen3-VL-Embedding 2B, 512 | $0.47 | 24.6 [18–32] / 31.9 [25–39] | 39.4 [30–49] / 75.8 [68–84] | 26.4 [22–30] / 42.0 [37–47] |
| A2 DINOv3 L/16, 256, CLS | $0.35 | 20.3 [14–28] / 29.0 [22–36] | 37.4 [27–47] / 62.6 [54–72] | 29.8 [26–34] / 42.7 [38–47] |
| A2 DINOv3 L/16, 256, GeM | $0.55 | 12.3 [7–18] / 21.7 [15–28] | 34.3 [24–43] / 61.6 [53–71] | 27.8 [24–32] / 46.3 [42–51] |
| A2 DINOv3 H+/16, 256, CLS | $0.81 | 24.6 [18–32] / 33.3 [25–41] | 30.3 [21–39] / 55.6 [45–65] | 31.2 [27–35] / 41.1 [36–46] |
| A2 DINOv3 H+/16, 256, GeM | $0.82 | 15.2 [9–22] / 26.8 [20–34] | 30.3 [21–39] / 59.6 [51–69] | 27.8 [24–32] / 44.0 [39–49] |
| A2 DINOv3 7B/16, 256, CLS (bf16) | $0.63 | 22.5 [16–30] / 33.3 [26–41] | 32.3 [23–41] / 59.6 [49–69] | 30.9 [26–35] / 42.9 [38–47] |
| A1 DINOv2 L/14, 224, CLS | $0.45 | 14.5 [9–20] / 25.4 [18–33] | 33.3 [24–42] / 50.5 [40–60] | 29.6 [25–34] / 39.5 [35–44] |
| A1 DINOv2 L/14, 224, GeM | $0.34 | 7.2 [4–12] / 19.6 [14–26] | 29.3 [20–38] / 54.5 [45–65] | 28.9 [25–33] / 43.8 [39–49] |
| A1 DINOv2 g/14, 224, CLS | $0.63 | 13.0 [8–19] / 24.6 [17–32] | 31.3 [23–41] / 52.5 [43–62] | 27.8 [23–32] / 39.7 [35–45] |
| A1 DINOv2 g/14, 224, GeM | $0.73 | 7.2 [4–12] / 19.6 [14–26] | 30.3 [21–39] / 57.6 [48–68] | 32.3 [28–37] / 51.0 [46–56] |
| A9 Gemini Embedding 2 (closed) | $2.22 | 33.3 [26–41] / 51.4 [44–59] | 54.5 [44–65] / 83.8 [76–91] | 34.8 [30–39] / 51.2 [46–56] |

What we learned:

- Our guess was wrong. The DINO family does not win T1 or T5; it comes last. DINO runs use the published eval crop (shorter side to 256 × crop/224, then a centre square), which cuts off the sides of every wide photo; the other models see the whole image. That crop is the first suspect, before concluding anything about DINO itself.
- EmbeddingGemma 2 (open, 740M) ties Gemini Embedding 2 on T1 and T3 (paired bootstrap, every interval crosses 0) and trails it on T5 by 3 points hit@10 [−5.6, −0.5].
- MegaLoc wins T5 outright: hit@10 62.5 against A9's 51.2, +11.3 [+7.4, +14.9] paired. It also ties the best on T3.
- GeM pooling never beats CLS on T1, and helps a little on T5 hit@10.
- The 14 runs cost $7.82 together; probes, the image volume and R0 make up the rest of the Modal spend. Project spend after R1: $14.74 (OpenRouter $5.55, Modal $9.18).
- T8 is not scored: the harness refuses queries with no right answer until the not-found measure exists. T6 and T7 do not exist yet, so EmbeddingGemma 2's text side waits.

### DINO on the whole photo (2026-10-12)

Which R1 models crop, from our code and each model's published preprocessing config:

| Option | What the model sees |
|---|---|
| A1 DINOv2, A2 DINOv3 | **A centre square.** Shorter side to crop × 256/224, then a crop × crop square: a 4:3 photo keeps 58% of its area, a 2:1 photo 38% |
| A3 MegaLoc | The whole image, stretched to 322 × 322 |
| A4 SigLIP 2 | The whole image, stretched to 384 × 384 (processor: resize to 384 × 384, no crop) |
| A5 PE-Core | The whole image, stretched (open_clip config: `resize_mode` "squash") |
| A7 EmbeddingGemma 2 | The whole image, aspect kept (Gemma 4 image processor, up to 280 image tokens) |
| A8 Qwen3-VL-Embedding | The whole image, aspect kept, within 512² pixels |

Only DINO crops, so only DINO was rerun. New runs see the whole image: shorter side 256 (DINOv3, patch 16) or 224 (DINOv2, patch 14), longer side rounded to the patch grid and capped at twice the shorter. CLS and GeM come from one pass. These runs are in bf16; R1's L, H+ and g ran in float32 (the 7B was bf16 in both). Same gallery and queries as above. Each cell: hit@1 / hit@10 without the crop, then R1's hit@10 with it.

| Option | Cost | T1 | T3 | T5 |
|---|---|---|---|---|
| A2 DINOv3 L/16, CLS | $0.16 (both) | 20.3 / 29.7 (29.0) | 26.3 / 59.6 (62.6) | 29.1 / 40.9 (42.7) |
| A2 DINOv3 L/16, GeM | | 11.6 / 21.7 (21.7) | 28.3 / 64.6 (61.6) | 31.4 / **51.2** (46.3) |
| A2 DINOv3 H+/16, CLS | $0.35 (both) | 21.0 / 34.1 (33.3) | 30.3 / 60.6 (55.6) | 29.1 / 41.5 (41.1) |
| A2 DINOv3 H+/16, GeM | | 13.0 / 26.1 (26.8) | 30.3 / 60.6 (59.6) | 27.3 / 45.4 (44.0) |
| A2 DINOv3 7B/16, CLS | $0.88 (both) | 23.2 / 36.2 (33.3) | 31.3 / 65.7 (59.6) | 30.7 / 42.4 (42.9) |
| A2 DINOv3 7B/16, GeM | | 13.8 / 26.8 (none) | 35.4 / 70.7 (none) | 29.8 / 51.2 (none) |
| A1 DINOv2 g/14, CLS | $0.29 (both) | 15.2 / 29.7 (24.6) | 27.3 / 53.5 (52.5) | 28.2 / 39.5 (39.7) |
| A1 DINOv2 g/14, GeM | | 10.9 / 18.1 (19.6) | 27.3 / 56.6 (57.6) | 34.1 / **58.2** (51.0) |

What we learned:

- The crop is not why DINO comes last. On T1 and T3 no run moves beyond the error bar at hit@10 (paired bootstrap against the cropped run), and the best uncropped DINO run on T1 (7B CLS, 23.2 hit@1) stays far behind EmbeddingGemma 2 (36.2).
- GeM on T5 gains from the whole object: DINOv2 g +7.2 hit@10 [+4.1, +10.6], DINOv3 L +5.0 [+2.3, +7.9]. DINOv2 g GeM now sits between MegaLoc (62.5) and Gemini (51.2) on T5, but still trails on T1 and T3.
- One loss beyond the bar: DINOv3 L CLS on T3, hit@1 −11.1 [−19.2, −3.0]. We have no explanation yet; bf16 is the other change in these runs.
- The four runs cost $1.67, and their probes $0.09.

### Commons photos: T2, T2b, T8c (2026-10-12)

Expected (written 2026-10-12, before any score). Queries are recent colour photos from Commons (technical spec §7); the gallery is `screening-v2-publishable`, so every model sees the same images and T2b keeps only works with a publishable image.

- T2 (a visitor's photo of a building, answers mostly black-and-white Mémoire photos): A7 and A9 lead, as on T1, with hit@10 near 40%, below the 60% target. MegaLoc (A3) is trained on street-level colour photos, so it should do better here than on T1's archive queries, but still trail A7. Exterior photos score at least 10 points above interior and detail ones: most Mémoire photos show the outside.
- T2b (Roman sculpture, lamps and coins of one museum, shot on stands): A3 leads, as on T5, near 50% hit@10; A7 and A9 near 40%. Coins shot on the other face are misses for every model.
- G1-A7+A3 sits between its two models on each set and edges the best single model on the mean of the two, but not beyond the error bar on either set (as on T1, T3, T5).
- T8c: a quarter or more of not-found photos still get a confident wrong answer at the cut-off that answers half of T2 and T2b, as on T8.

Results (2026-10-12). Gallery `screening-v2-publishable-fetched` (21,785 images: the 107 images no run could fetch on `screening-20k` and 2 of the 2,682 new ones are left out), tune halves, `--publishable-queries`: T2 516 queries, T2b 122 (the tune half's works with a publishable image), T8c 150. Each model's 19,105 old vectors were reused; only the 2,682 new images and the 957 Commons photos were embedded. Hit@10, 95% interval in brackets:

| Option | T2 | T2b | T2 exterior (346) | T2 interior (73) | T2 detail (97) |
|---|---|---|---|---|---|
| A3 MegaLoc | **31.0** [27.3, 35.1] | 92.6 [87.7, 96.7] | **32.7** | 13.7 | **38.1** |
| A9 Gemini Embedding 2 (closed) | 24.8 [21.3, 28.7] | 97.5 [94.3, 100] | 25.4 | 12.3 | 32.0 |
| A7 EmbeddingGemma 2 | 21.9 [18.4, 25.6] | 97.5 [94.3, 100] | 24.0 | 11.0 | 22.7 |
| A5 PE-Core L | 19.4 [16.1, 23.1] | 94.3 [89.3, 97.5] | 20.2 | 12.3 | 21.6 |
| A4 SigLIP 2 so400m | 9.1 [6.8, 11.6] | 95.1 [91.0, 98.4] | 9.5 | 4.1 | 11.3 |
| G1-A7+A3 (0.7 / 0.3) | 31.2 [27.5, 35.5] | **98.4** [95.9, 100] | | | |

Paired bootstrap, hit@10: on T2, G1-A7+A3 ties A3 (+0.2 [−1.9, +2.3]) and loses on mAP (−2.4 [−4.0, −0.9]); A3 beats A9 by +6.2 [+3.3, +9.3] and A9 beats A7 by +2.9 [+1.0, +5.0]. On T2b, G1 ties A9 (+0.8 [−1.6, +3.3]) and beats A3 (+5.7 [+1.6, +10.7]).

T8c, against T2 and T2b tune (638 in index, 150 not found):

| Run | Wrong but confident, cut-off at 50% matched | Matched, cut-off at 5% wrong |
|---|---|---|
| A9 (closed) | **26.0** [17.3, 33.3] | **25.1** [21.6, 31.5] |
| G1-A7+A3 | 35.3 [27.3, 43.3] | 21.8 [16.9, 27.6] |
| A7 | 36.0 [26.7, 44.0] | 19.6 [16.1, 25.9] |
| A5 | 38.7 [31.3, 50.0] | 17.2 [14.3, 22.7] |
| A3 | 40.0 [32.0, 48.0] | 21.5 [17.1, 25.1] |
| A4 | 45.3 [36.0, 54.7] | 22.3 [18.2, 25.9] |

What we learned:

- Our T2 guess was wrong twice. Every model sits far below the 60% target, lower than we guessed (best 31%), and MegaLoc, not EmbeddingGemma 2, finds buildings best from a visitor's photo: the street-level colour photos it was trained on look like these queries, not like T1's archive prints. A7, the T1 winner, comes third.
- Interior photos are hard for every model (11–14% hit@10), as guessed: few Mémoire photos show the inside. Detail photos score as well as or better than exterior ones, against our guess; many show a portal or a sculpted part that Mémoire also photographed.
- T2b is easy, against our guess: 92–98% hit@10 for every model. Its works are distinctive Roman objects of one museum, and the gallery holds few look-alikes. A look at hits found real visitor photos, not leftover copies of the museum's image, but many come from the museum's own Commons uploads. T2b does not separate models; the label-noise check of 100 tune queries (technical spec §7) should come before we read more into it.
- Fusion again buys a compromise, not a step up: G1-A7+A3 equals the best single model on each set (A3 on T2, A9 on T2b) and beats neither beyond the error bar. The grid again picks its edge weight, 0.7 on A7.
- T8c: a confident wrong answer for a quarter (A9) to almost half (A4) of photos with no answer in the index, at the cut-off that answers half of T2 and T2b. As on T8, a top-1 cosine is not a "not found" signal.
- Cost: OpenRouter $0.43 (A9: probe, 2,680 new images, 957 Commons photos), Modal $0.37 (image volume and A3, A4, A5, A7 on new images and Commons photos). Fetching the 957 Commons thumbnails took about 10 minutes at Wikimedia's pace; every later model read them from the cache.

## R2: fusion (step G), re-ranking (E1), query expansion (E5), "not found" (T8)

G belongs to R3 in experiments.md §5. We pulled it forward because it costs nothing: it only combines vectors we already have, with NumPy, on the Mac.

Same gallery (`screening-20k-publishable-fetched`, 19,105 images) and queries as R1 (T1 138, T3 99, T5 443), tune halves. Run with `miroir eval stack` (technical spec §7.2). Every fusion picks one first-model weight from 0.3–0.7 by mean hit@10 over T1, T3 and T5 together, never one weight per set; with three models, the other two share the rest equally.

### G1 and G2: fusing image models (2026-10-12)

Hit@10, 95% interval in brackets. Best single models from R1 for reference.

| Run | Weights | T1 | T3 | T5 | Mean |
|---|---|---|---|---|---|
| G1-A7+A3 | 0.7 / 0.3 | 45.7 [38–54] | **89.9** [84–96] | 54.9 [50–59] | **63.5** |
| G1-A9+A3 (closed) | 0.6 / 0.4 | 41.3 [33–49] | 88.9 [82–95] | 60.5 [56–65] | 63.6 |
| G1-A7+A3+A5 | 0.7 / 0.15 / 0.15 | 47.8 [41–56] | 88.9 [83–95] | 52.8 [48–57] | 63.2 |
| G2-A9+A3 (closed) | 0.7 / 0.3 | 44.9 [38–53] | 88.9 [83–95] | 55.8 [51–60] | 63.2 |
| G2-A7+A3 | 0.7 / 0.3 | 44.2 [37–52] | 89.9 [84–96] | 51.9 [48–57] | 62.0 |
| G1-A7+A4 | 0.7 / 0.3 | **51.4** [44–59] | 84.8 [78–92] | 49.0 [44–54] | 61.8 |
| G2-A7+A3+A5 | 0.5 / 0.25 / 0.25 | 42.0 [35–50] | 88.9 [83–95] | 52.6 [48–57] | 61.2 |
| G2-A7+A4 | 0.6 / 0.4 | 46.4 [39–55] | 84.8 [77–92] | 48.1 [44–53] | 59.8 |
| A9 alone (R1) | | 51.4 | 83.8 | 51.2 | 62.1 |
| A7 alone (R1) | | 50.0 | 84.8 | 48.1 | 61.0 |
| A3 alone (R1) | | 29.7 | 85.9 | **62.5** | 59.4 |

G1-A7+A3 against the best single model on each set, paired bootstrap, hit@10:

| Set | Best single | G1-A7+A3 − best |
|---|---|---|
| T1 | A9 51.4 (A7 50.0) | −5.8 [−10.9, −0.7] (vs A7: −4.3 [−8.7, −0.7]) |
| T3 | A3 85.9 | +4.0 [+0.0, +9.1] |
| T5 | A3 62.5 | −7.7 [−10.8, −4.3] |

What we learned:

- Fusion does not beat the best single model on any set beyond the error bar. On T3 it gains 4 points, and the interval only just touches zero. On T1 and T5 it loses to the best single model, beyond the error bar.
- Averaged over the three sets, G1-A7+A3 (63.5) edges out every single model (A9 62.1), because no one model is best on every set. The gain is a compromise, not a step up.
- One weight for all sets is the catch: T1 wants EmbeddingGemma 2, T5 wants MegaLoc. The grid picks the weight at its edge (0.7) for most pairs, so a higher weight might score a little better, but it would only move closer to A7 alone.
- G1 beats G2 on every pair. Min-max sums keep how far ahead a model's top answer is; ranks throw that away.
- Adding PE-Core L (A5) or swapping MegaLoc for SigLIP 2 (A4) does not help.

### E5: query expansion (2026-10-12)

The query plus its top 3 images (hidden images never used), weighted by similarity to the power alpha, then searched again. Alpha 0 is a plain average, as experiments.md words it; alpha 3 is the usual α-QE setting. Paired against the same stack without expansion, hit@10:

| Stack | Alpha | T1 | T3 | T5 |
|---|---|---|---|---|
| A7 | 0 | −5.1 [−8.7, −1.4] | −7.1 [−12.1, −2.0] | −4.7 [−7.0, −2.9] |
| A7 | 3 | −4.3 [−8.0, −0.7] | −6.1 [−11.1, −2.0] | −4.3 [−6.3, −2.5] |
| A3 | 0 | −4.3 [−8.7, −0.7] | −6.1 [−11.1, −2.0] | −8.8 [−11.7, −6.1] |
| A3 | 3 | −2.2 [−5.1, 0.0] | 0.0 | −5.6 [−8.1, −3.4] |
| G1-A7+A3 | 0 | −2.2 [−6.5, +1.5] | −5.1 [−9.1, −1.0] | −3.8 [−6.1, −1.8] |
| G1-A7+A3 | 3 | −1.4 [−5.8, +2.2] | −2.0 [−5.1, 0.0] | −3.6 [−5.9, −1.6] |

- Expansion hurts, or at best does nothing, on every stack and set. With only about a third of top-1 answers right, the top 3 hits are mostly wrong, and the second search follows them. Drop E5 unless a re-ranker first makes the top hits right.

### T8: "not found" (2026-10-12)

T8 tune holds 250 queries from T1 and T5 tune (125 each) with their whole building or object taken out of the gallery, so any answer is wrong; 232 have a publishable image in the gallery list. In-index queries are the 581 T1 and T5 tune queries (138 + 443). Confidence is the top entity's cosine; for fusion, the weighted cosines of the entity fusion put first.

| Run | Wrong but confident, cut-off at 50% matched | Matched, cut-off at 5% wrong |
|---|---|---|
| A7 | **25.0** [18.5, 31.5] | 12.4 [8.6, 17.9] |
| G1-A7+A3 | 27.6 [21.6, 34.1] | **15.0** [10.2, 19.4] |
| A9 (closed) | 29.7 [23.3, 35.8] | 8.8 [3.3, 17.6] |
| A3 | 30.2 [23.7, 36.2] | 11.9 [7.1, 20.7] |

- A top-1 cosine is a poor "not found" signal for every model. With a cut-off that answers half the in-index searches, a quarter or more of searches with no answer still get a confident wrong one. Keeping wrong answers under 5% (the spec target) leaves only 9–15% of in-index searches answered.
- The intervals overlap: no model is clearly better at it. G3 (a learned score over several signals, R3) and a geometric re-ranker (E1) are the next things to try.

### H1 and H3: ask a vision model, search its answer (2026-10-12)

H belongs to R3. We pulled H1 forward because it is cheap: one question per query photo.

Expected (written after the 100-photo probe of Qwen, before the full runs): the probe answers showed that most T1 archive photos are mounted on a card with a typed caption ("JÉZEAU (Hautes-Pyrénées). Eglise. Nef Sud…"), and the model copies it. So we expected H1 to beat every image model on T1 by reading, and to fail on T3, whose queries are blurred black-and-white crops of room photos with no text (checked: every T3 query is a crop, `jdp-<room>-<item>-<n>.jpg`). T5 museum objects carry labels and inventory numbers now and then; we expected a little help there.

Method. `miroir vlm ask` sends each publishable query photo of T1, T3 and T5 tune (138 + 99 + 443 = 680, the same queries as R1) to a vision model, asking in French for JSON: type, likely name, commune, department, region, period or style, author, any visible text, a one-line description and a confidence from 0 to 1. Answers are kept in `~/miroir-data/vlm/<model>.jsonl`. `miroir vlm score` turns each answer into a query (name and commune said twice) and searches it with BM25 over the record text of the gallery (`screening-20k-publishable-fetched`: title, description/LEG, denomination, domain, authors, period, commune, department, region; the record model has no materials field). A record's score goes to each of its images, hidden images leave, an entity scores its best image: the same ranking as the image runs. H3 mixes H1 with A7 (EmbeddingGemma 2) as G1 does: weighted sum of min-max scores, one A7 weight for all three sets, picked from 0.3–0.9 by mean hit@10. Both pick 0.7.

Models: Qwen3-VL 30B-A3B instruct (open; no batch variant on OpenRouter, so standard price) and Gemini 3.5 Flash Lite (closed) through the half-price Batch API. Cost, probes included: Qwen $0.13, Gemini $0.26, $0.39 together. The Batch API refuses images sent as data URLs and Google could not fetch 99 of 100 IIIF URLs in time, so batch requests send the asset bucket URL.

Hit@10 with 95% intervals; paired difference against A7 alone on the same queries:

| Run | T1 | T3 | T5 |
|---|---|---|---|
| A7 alone (R1) | 50.0 [43–58] | **84.8** [78–92] | 48.1 [43–53] |
| H1 Qwen3-VL 30B-A3B | 87.0 [81–92]; +37.0 [+28.3, +44.9] | 9.1 [4–14]; −75.8 | 20.1 [17–24]; −28.0 |
| H1 Gemini 3.5 Flash Lite (closed) | **97.1** [94–99]; +47.1 [+39.9, +54.3] | 22.2 [14–31]; −62.6 | 38.1 [34–43]; −9.9 [−15.8, −4.1] |
| H3 A7 0.7 + H1 Qwen 0.3 | 79.7 [73–86]; +29.7 [+22.5, +37.0] | 82.8 [75–91]; −2.0 [−7.1, +3.0] | 47.0 [42–52]; −1.1 [−4.5, +2.3] |
| H3 A7 0.7 + H1 Gemini 0.3 | 89.1 [84–94]; +39.1 [+31.2, +46.4] | 82.8 [75–90]; −2.0 [−6.1, +1.0] | **53.7** [49–59]; +5.6 [+2.0, +9.3] |

What the models said (from `miroir vlm score`):

| | Qwen T1 | Gemini T1 | Qwen T5 | Gemini T5 |
|---|---|---|---|---|
| Right commune (of 138 / 443) | 79 | 123 | 0 | 9 |
| … of which read in the image | 76 | 113 | 0 | 2 |
| Gave a name / name matches the record | 103 / 84 | 135 / 118 | 36 / 16 | 82 / 41 |
| Read some text | 136 | 136 | 276 | 269 |
| Hit@10, confidence ≥ 0.8 | 90% (134 q) | 99% (136 q) | 25% (147 q) | 69% (91 q) |
| Hit@10, confidence < 0.5 | 0% (2 q) | 0% (2 q) | 11% (123 q) | 28% (318 q) |

What we learned:

- On T1, H1 wins by reading, not by knowing buildings. 113 of Gemini's 123 right communes, and 76 of Qwen's 79, were copied from the caption typed on the photo's mount. Every one of the 54 T1 queries that H3 Gemini gains over A7 has such a caption. This holds for archive prints in Mémoire; it says nothing about phone photos of a building (T2), where there is no caption.
- H1 alone fails on T3 (no text, blurred crops) and trails A7 on T5. Mixed with A7, it costs nothing beyond the error bar on T3 and, with Gemini, gains 5.6 points on T5 [+2.0, +9.3]. 41 of those 45 T5 gains come from read text: medal legends, signatures, inventory labels, captions on the photo.
- Gemini beats Qwen on every set beyond the error bar (H1 hit@10: T1 +10.1, T3 +13.1, T5 +18.1). By experiments.md rule 1 that is a closed model winning; Qwen still makes H3 a large T1 gain at no loss elsewhere.
- Gemini's confidence means something on T5 (69% hit@10 when ≥ 0.8, 28% below 0.5); Qwen says 0.9 to nearly everything. A G3 score could use Gemini's confidence to decide how much to trust the text.
- One weight for all sets is again the catch: on T1, H1 Gemini alone (97.1) beats the mix (89.1), because A7 at 0.7 drowns a sure text match. Weighting by the model's confidence, or by whether it read a place name, is the obvious next step (G3).
- Text the model reads but our index cannot use: inventory numbers on museum labels ("2019.0.998") are not in the record model. Adding the Joconde inventory field to the records would let BM25 match them exactly.

### G4: weights chosen per photo by a building-or-object guess (2026-10-12)

G1 gives every photo the same weight, but T1 (archive photos of buildings) wants EmbeddingGemma 2 (A7) and T5 (museum objects) wants MegaLoc (A3). G4 guesses from the photo's own vectors whether it shows a building or an object, then sets A7's weight: `p(building) × w_building + (1 − p) × w_object`, or a hard switch at p > 0.5. Run with `miroir eval route` (technical spec §7.2).

Expected (written before the run): the guess should be easy, since buildings and objects look nothing alike; the gain should come on T1 and T5, where G1 lost to the best single model.

**The guess.** A logistic regression on A7 vectors (no model runs; NumPy on the Mac). Labels come from the records: Joconde, Rose Valland and Mémoire photos linked to a Palissy object (PM) are objects; Mémoire photos linked to a Mérimée building (PA) are buildings; 538 Mémoire photos linked to neither are left out. Every building or object of a T1, T3, T5 or T8 tune query (826) is kept out of training, leaving 12,980 gallery images. The penalty (0.1) was picked on a fifth of the gallery's buildings and objects held out.

| Guess reads | Held-out gallery, balanced | T1 (138) | T3 (99) | T5 (443) | T8 (232) |
|---|---|---|---|---|---|
| A7 | 98.7% | 98.6% | 100% | 99.8% | 99.6% |
| A7 + A3 side by side | 98.7% | 98.6% | 100% | 100% | 99.6% |

Adding MegaLoc's 8,448 numbers buys nothing: one more T5 photo right, at about 20 times the training time. Routing on it (`G4-router-A7+A3-guessA7A3`, weights 1.0 / 0.1) scores T1 51.4, T3 89.9, T5 62.1, within a point of the A7 guess. The rest of this section uses the A7 guess.

**Ranking.** The grid (A7 weight 0 to 1 in steps of 0.1, one pair for T1, T3 and T5 together) picks A7 1.0 for buildings and 0.2 for objects; the hard switch picks 0.9 and 0.2. Hit@10, 95% interval:

| Run | Weights (buildings / objects) | T1 | T3 | T5 | Mean |
|---|---|---|---|---|---|
| G4-switch-A7+A3 | 0.9 / 0.2, switch | **52.2** [45–60] | **89.9** [84–96] | 61.4 [57–66] | **67.8** |
| G4-router-A7+A3 | 1.0 / 0.2, blend | 51.4 [44–59] | **89.9** [84–96] | 61.4 [57–66] | 67.6 |
| G1-A7+A3 | 0.7 for all | 45.7 [38–54] | **89.9** [84–96] | 54.9 [50–59] | 63.5 |
| best single (R1) | | A9 51.4 / A7 50.0 | A3 85.9 | A3 **62.5** | |

Paired bootstrap, G4-router-A7+A3 minus the other run, hit@10 (the switch gives the same verdicts):

| Set | − G1-A7+A3 | − best single |
|---|---|---|
| T1 | **+5.8** [+2.2, +10.1] | A7: +1.4 [0.0, +3.6]; A9: 0.0 [−5.1, +5.1] |
| T3 | 0.0 [−3.0, +3.0] | A3: **+4.0** [+1.0, +9.1] |
| T5 | **+6.5** [+3.8, +9.3] | A3: −1.1 [−3.2, +0.9] |

With one building set, the building weight is in effect tuned on T1 alone, which flatters G4. A two-fold check picks the weights on half of each set's buildings and objects and scores the other half: G4 T1 50.7, T3 86.9, T5 61.2, against G1 on the same grid 46.4, 88.9, 53.0. The gain holds.

**Not found (T8).** Confidence is the routed mix of the top entity's cosines. With one cut-off, 66.8% [59.9, 73.7] of T8 searches still get a confident wrong answer at 50% matched (G1: 27.6%), because A7 and A3 cosines sit on different scales and routing puts buildings on one and objects on the other. A cut-off per guessed type (each confidence replaced by its rank among in-index confidences of the same type; this is the T8 row in the summary) brings it to 42.2% [35.3, 50.4] for the blend and 36.2% [30.2, 43.5] for the switch, still worse than G1 and A7 (25.0%). Matched at 5% wrong: 14.8% and 16.5%, against G1's 15.0%.

What we learned:

- Our guess held: telling buildings from objects is near-perfect from A7 vectors alone (98.6–100% on tune queries).
- G4 removes G1's compromise. It beats G1 on T1 and T5 beyond the error bar, ties it on T3, and matches the best single model on every set (beats A3 on T3). Mean hit@10 rises from 63.5 to 67.6.
- The grid gives buildings to A7 alone and objects mostly to A3. This is the reverse of the idea that started G4 (MegaLoc for streets, EmbeddingGemma for objects): MegaLoc wins on museum objects here, EmbeddingGemma on archive building photos.
- Blend and switch tie: the guess is almost always sure, and the top 10 differs on one query in 680. Keep the switch; it is simpler to explain.
- The guess does not help "not found". Keep a separate confidence score (A7's or G1's cosines) for that, and leave the cut-off to G3.
- Before R4: the guess learned from gallery images of entities that may be in sealed queries (we cannot see which). Retrain it in R4 with every sealed-query entity left out too.

### E1: re-ranking the top 50 by keypoint matches (2026-10-12)

We wrote no guess before these runs; the reasons below came after the scores.

Set-up: for each tune query (the same queries as R1), the top 50 entities by cosine, each with its best image. ALIKED keypoints (2,048 at most, on the 512 px images; BSD licence, where SuperPoint's weights forbid commercial use), LightGlue matching, then OpenCV MAGSAC fits one homography (4 px). Two ways to re-rank, the second fixed before scoring:

- **inliers**: matches that agree on the homography, most first;
- **mix**: cosine + inliers / 100.

Matching ran on a Modal L4, one pair after another. It adds 1.2 s per search at the median (0.7 to 1.4 s by set, 95th percentile at most 1.6 s), with the gallery's keypoints computed ahead. Cost: $0.71 for the A7 shortlists, $0.52 for A3.

Each cell: hit@1 / hit@10. Last two columns: paired difference, mix minus the shortlist's model alone, with 95% intervals.

| Shortlist | Set | Alone | Inliers | Mix | Mix − alone, hit@1 | Mix − alone, hit@10 |
|---|---|---|---|---|---|---|
| A7 EmbeddingGemma 2 | T1 | 36.2 / 50.0 | 23.2 / 44.9 | 25.4 / 46.4 | −10.9 [−17.4, −4.3] | −3.6 [−10.1, +2.9] |
| A7 EmbeddingGemma 2 | T3 | 56.6 / 84.8 | 71.7 / 91.9 | **72.7 / 92.9** | +16.2 [+8.1, +24.2] | +8.1 [+2.0, +14.1] |
| A7 EmbeddingGemma 2 | T5 | 33.4 / 48.1 | 31.8 / 45.4 | 37.9 / 50.3 | +4.5 [+0.7, +8.4] | +2.3 [−0.7, +5.4] |
| A3 MegaLoc | T1 | 20.3 / 29.7 | 20.3 / 29.0 | 21.0 / 29.7 | +0.7 [−4.3, +5.8] | +0.0 [−4.3, +4.3] |
| A3 MegaLoc | T3 | 55.6 / 85.9 | 67.7 / 90.9 | 66.7 / 92.9 | +11.1 [+3.0, +19.2] | +7.1 [+3.0, +12.1] |
| A3 MegaLoc | T5 | 39.5 / 62.5 | 35.2 / 54.0 | **44.7 / 63.2** | +5.2 [+2.0, +8.6] | +0.7 [−2.0, +3.8] |

What we learned:

- T3 gains most: crops of one negative share every detail, so the right record gets 195 inliers at the median against 6 for wrong ones. A7 then mix reaches 72.7 hit@1, 16 points above any model alone.
- T1 loses with A7. Wrong buildings still get 27 inliers at the median (right ones 51): archive prints share borders, mounts and repeated stonework. With 49 wrong candidates, one often beats the right one. On A3's shortlist the gains and losses cancel.
- On T5, inliers alone hurt; the mix lifts hit@1 by about 5 points on both shortlists, and A3 + mix is the best T5 result so far (44.7 / 63.2).
- The mix scores at or above inliers alone everywhere but A3 on T3 at hit@1 (one point lower). Its weight was not tuned.
- 1.2 s per search is slow for a website; matching the 50 pairs in one batch would cut it.

## Commons label check (2026-10-12)

The hand check of 100 tune queries that technical spec §7 asks for: 70 drawn from T2 (516 tune queries), 30 from T2b (291). For 79 pairs we set the Commons photo beside a POP image of the answer. For the 21 whose answer is not publishable (1 T2, 20 T2b) we judged from the photo, the record's title and description, and the Commons file title and category. One verdict per line, with its reason and how it was judged: `eval/labels/commons-check-100.jsonl`.

Verdicts: **same**, the photo shows the labelled building or work; **part**, it does, but only an interior, a small detail, the other face of a coin or the side of a sarcophagus: a fair label, a hard match; **wrong-nearby**, a neighbouring building, or the right one far in the background; **wrong-other**, something else; **unsure**.

| Set | Pairs | Same | Part | Wrong-nearby | Wrong-other | Unsure | Wrong labels, 95% interval |
|---|---|---|---|---|---|---|---|
| T2 | 70 | 44 | 23 | 1 | 2 | 0 | **4.3%** [1.5, 11.9] |
| T2b | 30 | 24 | 5 | 0 | 0 | 1 | **0%** [0, 11.4]; 3.3% [0.6, 16.7] if the unsure one is wrong |

Wilson score intervals. The three wrong T2 labels: a tomb now in the Agen museum, filed in the Château de Lafox category ("Agen - Musée des Beaux-Arts - Tombeau"); a Canada goose on the lawn of Plessis-Bourré; "Torsac 3", a village view with the church spire behind trees and a château. The unsure T2b pair is a gladiator lamp: title and scene match the record, but its cracks differ from the POP image's.

What we learned:

- Wrong labels come only from files read out of the item's category: 3 of 45 (6.7%). The 19 P18 photos and the 6 from interior subcategories hold none. Two of the three have a title that names only the commune, or another place.
- A third of T2 is "part" (23 of 70), mostly interiors and details. The view guess misses many: 5 of the 48 photos guessed exterior are interiors (a nave, a cellar, a council room, a painted vault), and 3 more are close details. Of photos guessed interior or detail, 15 of 22 are part. These labels are right, but they test a different task from finding a building by its outside.
- T2b labels are clean. Its Commons categories carry the Musée Saint-Raymond inventory number, and every one we checked agrees with its record. The hard cases are views: two coins show the other face (both files end in `-R`, though a third `-R` file shows the face the record describes), two sarcophagi a short side, one head its back.

Proposed filters for the T2 builder (the sets are unchanged here). Shares are of the T2 tune half; "sample after" counts what stays of the 70 checked pairs.

| Rule | T2 tune kept | Sample after: same / part / wrong | Wrong labels |
|---|---|---|---|
| None (today) | 516 | 44 / 23 / 3 | 4.3% [1.5, 11.9] |
| A. Drop a category file whose title shares no distinctive word with the category name (`names_place` false) | 490 (95%) | 44 / 22 / 2 | 2.9% |
| B. Drop a title that holds only the commune and numbers ("Torsac 3", "Mazangé (11)") | 474 (92%) | 42 / 18 / 2 | 3.2% |
| A and B | **451 (87%)** | 42 / 17 / 1 | **1.7%** [0.3, 8.9] |
| A and B, exterior guess only | 302 (59%) | 36 / 6 / 1 | 2.3% [0.4, 12.1]; part falls from 33% to 14% |

- Apply A and B: they cut the wrong labels by more than half and cost 13% of the set. B also drops 2 good photos and 5 part ones in the sample.
- Keep interiors and details, but score them as their own slice rather than drop them: the view guess is wrong for about 1 photo in 10, so the slice needs a better guess before it means much.
- No word rule catches the goose: its title, "Branta canadensis Plessis", names the place. One such photo in 70 is noise we can live with.
- T2b needs no label filter. Its coin and sarcophagus views are hard but right; report them, do not drop them.

## R2: phone photos of buildings (G5, F2, F1)

T2, a visitor's colour photo of a building, sits far below its 60% target, and the router of G4 sends every building photo to EmbeddingGemma 2 (A7), the archive-print winner. Three cheap fixes, in order of cost. Gallery `screening-v2-publishable-fetched` (21,785 images) unless named; tune halves; queries a closed model may see (T1 138, T2 516, T3 99, T5 443). The label check above found T2's labels 96% right, so the gap is real.

### G5: three buckets, archive building, colour building, object (2026-10-12)

Expected (written before the run): T2 photos are buildings, so G4 gives them A7 weight 0.9 and loses to MegaLoc (A3) alone. A third bucket for colour building photos should take a low A7 weight, lift T2 to A3's level or a little above, and leave T1, T3 and T5 as they are.

Method. `miroir eval route3` (technical spec §7.2). A building photo (G4's guess, p > 0.5) is an archive building when its chroma spread, the standard deviation of Cb and Cr over the pixels at 128 px, is under 2; else a colour building. No model: Mémoire prints are stored grey and score 0; 1% of T2 photos score under 3. One A7 weight per bucket (A3 takes the rest; min-max weighted sum, hard switch), picked from the 0–1 grid by mean hit@10 over T1, T2, T3 and T5 together. Each set is ranked once per grid weight, so G1, G4 and G5 are all read from the same rankings. The guess leaves out T2 tune buildings too.

Buckets found: T1 136 archive, 2 object; T3 and T5 all object; **T2 2 archive, 209 colour building, 305 object**. The building-or-object guess, trained on grey Mémoire buildings and mostly colour museum objects, calls 59% of phone photos of buildings objects: it partly learned colour.

Hit@10, 95% interval in brackets:

| Run | A7 weight: archive / colour / object | T1 | T2 | T3 | T5 | Mean |
|---|---|---|---|---|---|---|
| **G5-router3-A7+A3** | 1.0 / 0.4 / 0.2 | **50.7** [43.5, 58.7] | **32.4** [28.7, 36.4] | 89.9 [83.8, 96.0] | 61.2 [56.4, 65.7] | **58.6** |
| G4 (picked on the same four sets) | 0.9 / 0.9 / 0.2 | **50.7** | 28.5 [24.8, 32.6] | 89.9 | 61.2 | 57.6 |
| G1 | 0.6 for all | 41.3 | 32.0 | **90.9** | 56.4 | 55.2 |
| A3 alone | | 28.3 | 31.0 [27.3, 35.1] | 85.9 | **62.1** | 51.8 |
| A7 alone | | 50.0 | 21.9 | 84.8 | 47.9 | 51.2 |

The G4 grid picks its old weights (0.9 / 0.2) again with T2 added. Paired bootstrap, hit@10, G5 minus:

| Set | G4 | Best single model |
|---|---|---|
| T1 | 0.0 [−2.2, +2.2] | A7: +0.7 [0.0, +2.2] |
| T2 | **+3.9** [+2.1, +6.0] | A3: **+1.4** [+0.4, +2.5] |
| T3 | 0.0 | A3: **+4.0** [+1.0, +9.1] |
| T5 | 0.0 | A3: −0.9 [−3.2, +1.1] |

Split-half check (weights picked on half the buildings and objects, scored on the other half): G5 T1 50.0, T2 31.8, T3 89.9, T5 60.5; G4 48.6, 29.7, 89.9, 60.5; G1 42.8, 31.8, 89.9, 55.3. T2 exterior photos (346): G5 34.4, A3 32.7, A7 24.0.

What we learned:

- The guess held in direction, not in size: a colour bucket fixes G4's T2 loss (+3.9 points) at no cost on T1, T3 or T5, and G5 now matches or beats the best single model on every set. But T2 only edges past A3 alone (+1.4): routing cannot make a phone photo easier, only stop sending it to the wrong model.
- The grid gives colour buildings A7 0.4 and objects 0.2, so 514 of 516 T2 photos lean on MegaLoc either way. Whether the guess calls a phone photo a building or an object matters little here; it would matter for a mixed stack where objects should get a different model.
- For the prototype: route on colour first. A grey photo of a building goes to A7 alone; anything in colour gets A7 0.2–0.4 and A3 the rest.

### F1: grey query photos, then grey everything (2026-10-13)

Expected (written before the run): Mémoire prints are grey, phone photos are colour; greying the query should help T2 a little, more for A7 (trained on colour pairs) than for A3. T1 should not move: its queries and answers are already grey.

Method. `miroir embed modal-grey` turns every image with colour (any pixel's R, G or B more than 1 level from its luma on average) grey with Pillow on the Mac and sends the bytes to Modal: 5,162 of 22,302 images (gallery plus T1 and T2 tune queries), $0.27 for both models. Images already grey keep their vectors: greying them changes no pixel beyond JPEG noise. Query only: grey query vectors against the usual gallery (`F-F1-query-*`). Both: the gallery's colour images greyed too (`F-F1-both-*`). Baselines `F-base-A7-v2`, `F-base-A3-v2` are the same models on the same gallery and queries. Hit@10, paired difference with the baseline:

| Run | T1 | T2 | T5 (side check) |
|---|---|---|---|
| A3, grey query | 28.3; 0.0 | **32.9; +1.9** [+0.4, +3.7] | 55.3; −6.8 |
| A3, grey query and gallery | 28.3; 0.0 | 32.4; +1.4 [−0.2, +3.1] | 58.0; −4.1 |
| A7, grey query | 50.0; 0.0 | 20.5; −1.4 [−2.7, 0.0] | 40.0; −7.9 |
| A7, grey query and gallery | 49.3; −0.7 [−2.2, 0.0] | 20.2; −1.7 [−3.3, −0.4] | 44.5; −3.4 |

What we learned:

- Our guess was half wrong. Grey queries help MegaLoc a little on T2 (+1.9, just beyond the error bar) and hurt EmbeddingGemma 2; colour is not what keeps A7 from finding buildings in phone photos.
- T1 does not move, as expected: its queries and answers are grey already.
- Greying museum objects costs T5 4–8 points: colour tells objects apart. If used at all, grey only a colour building photo's MegaLoc query, never the gallery. The gain is too small to be worth a second pass in the prototype.

### F2: Commons photos as gallery images of each building (2026-10-13)

Expected (written before the run): a phone photo is closer to another visitor's colour photo of the same building than to a 1950s print. Adding a few Commons photos per building should lift T2 by several points, most with MegaLoc, and leave T1 and T5 alone (their queries are grey prints and museum objects).

Method. `miroir testsets commons-gallery --gallery screening-v2-publishable-fetched` takes each Mérimée building of the gallery (1,840; 1,495 with one unambiguous Wikidata item), reads its P18 file and the 50 newest files of its Commons category, keeps those that pass T2's photo rules plus filters A and B of the label check (category files only), puts exteriors and new visits first, and keeps up to 5. Left out so no test query reaches the gallery: every T2, T2b and T8c photo, tune and sealed (1,107 files), any file within 12 bits of one by perceptual hash (48), any file by the author and day of a query photo of the same building (1,812), and any file within 12 bits of a POP image of the same building (none). Result: **4,588 photos for 1,208 buildings**, read as 500 px copies; 5,809 requests to Wikimedia at about 1.4 a second (70 minutes). Each counts as an image of its building (`commons-gallery-*.parquet`, gallery `screening-v2-publishable-fetched+F2`, 26,373 images). Embedded on Modal: A3 $0.11, A7 $0.15. Same queries as above.

Hit@10, paired difference with the same run without F2 photos:

| Run | T1 | T2 | T2 exterior (346) | T3 | T5 |
|---|---|---|---|---|---|
| A3 + F2 | 28.3; 0.0 | **40.5; +9.5** [+5.8, +13.0] | 42.8 (was 32.7) | | 62.1; 0.0 |
| A7 + F2 | 50.0; 0.0 | 21.9; 0.0 [−4.5, +4.3] | 23.1 (was 24.0) | | 47.9; 0.0 |
| **G5 + F2**, weights re-picked (1.0 / 0.0 / 0.2) | **50.7**; 0.0 | **40.5; +8.1** [+4.7, +11.8] | 42.8 (was 34.4) | 89.9 | 61.2; 0.0 |
| G5 + F2, weights of G5 above (1.0 / 0.4 / 0.2) | 50.7; 0.0 | 38.4; +6.0 [+2.5, +10.1] | | 89.9 | 61.2; 0.0 |

With F2 the grid sends colour buildings to MegaLoc alone (A7 weight 0.0). Split-half: G5 T1 50.0, T2 40.3, T3 89.9, T5 60.5.

The gain sits where the photos are. Only 80 of the 193 T2 tune buildings got F2 photos: the T2 builder had already taken their best Commons files, and other frames of those visits are left out. On the 239 queries of those 80 buildings, G5 hit@10 goes **from 30.5 to 58.6**; on the 277 others it falls from 33.9 to 24.9, since 4,588 colour photos of other buildings now compete with their grey answers.

T8c, against T2 and T2b tune on the F2 gallery (R1 numbers without F2 in brackets):

| Run | Wrong but confident, cut-off at 50% matched | Matched, cut-off at 5% wrong |
|---|---|---|
| A3 + F2 | 26.7 [17.3, 34.7] (40.0) | 35.4 [29.5, 40.1] (21.5) |
| A7 + F2 | 11.3 [6.0, 16.7] (36.0) | 31.5 [26.3, 43.1] (19.6) |

What we learned:

- F2 is the largest T2 gain so far: +9.5 points for MegaLoc, +8.1 for G5, beyond the error bar, at no cost on T1, T3 or T5. A building with Commons photos is found from a phone photo 59% of the time, at the 60% target.
- A building without them loses ground, because the gallery's colour photos all belong to others. So F2 must cover every building, not some: in the full index, give every Mérimée building its Commons photos.
- EmbeddingGemma 2 gains nothing: it ranks colour photos of the wrong building above the right one (F2 photos sit close together in its space, mean cosine 0.72 against 0.04 for MegaLoc). Phone photos of buildings belong to MegaLoc.
- "Not found" improves for both models: right answers now match a near-identical colour photo, so their confidences rise above those of photos with no answer.
- Full sample: 3,924 buildings, about 13,000 requests, about 2.6 hours at the pace measured here (0.9 hours at the 4-a-second cap) and about 9,800 photos; embedding them with A3 and A7 costs about $0.60.

## H2: where the photo was taken (2026-10-13)

Expected (written before the run): a visitor stands next to the building they photograph, so keeping what lies within 2 km should help T2 a lot; less in the full index, where a town centre holds dozens of buildings, than in the sparse screening gallery.

Method. `miroir geo places` gives each building or object one position: Mérimée's own point for a Mémoire building (`coordonnees_au_format_WGS84`, whole POP download), Muséofile's point for a Joconde object's museum, else the centre of the commune the record names (INSEE code, geo.api.gouv.fr). `miroir geo positions` reads where each Commons query photo was taken: EXIF GPS, else the camera location on its file page (never the page's "object location", which is the monument's own point). `miroir eval location` ranks with the G5 weights picked with F2 photos (archive building A7 alone, colour building A3 alone, object 0.2 A7), then changes each query's ranking: a hard filter (only entities placed within 2 km), or a soft prior (each placed entity gains `b · exp(−d / s)` on a fused score running 0–1; `b` and `s` picked on T2 tune by hit@10 from a 6 × 6 grid). Noise moves the photo's position 50 m or 300 m in a seeded random direction. The same command also cuts the gallery to the answer's département, commune or museum, as if the visitor had named it. Full index: `full-fetched` (136,731 images, no F2 photos yet); screening: `screening-v2-publishable-fetched+F2`.

Coverage. 59,876 of 63,407 entities have a place (94%): every Joconde object (its museum), 26,879 of 28,010 Mémoire entities (3,744 Mérimée points, 23,135 commune centres; 347 carry an old commune code, 784 none), no Rose Valland work. Query photos with a position: T2 288 of 1,000 (106 EXIF, 182 file page), **152 of 516 in the tune half**; T2b 43 of 573 (8 of the 122 publishable tune queries); T8c 101 of 300 (45 tune). A T2 photo lies a median 30 m from its building's point; 99% within 2 km.

T2 tune photos with a position (152), hit@10 and paired difference with no position:

| Policy | Full index | Hit@1 (full) | Screening gallery |
|---|---|---|---|
| No position | 31.6 | 21.7 | 48.0 |
| Hard filter, 2 km | 82.9; **+51.3** [+44.1, +59.2] | 63.8 | 94.7; +46.7 |
| Hard filter, 2 km, position off by 300 m | 82.9; +51.3 | | 94.7 |
| **Soft prior, b = 1, s = 1 km** | **97.4; +65.8** [+58.6, +73.7] | **79.6** | 100.0; +52.0 |
| Soft prior, position off by 50 m | 97.4; +65.8 | | 99.3 |
| Soft prior, position off by 300 m | 90.1; +58.6 [+51.3, +66.4] | 68.4 | 96.1 |

Split-half check of the soft prior (picked on half the buildings, scored on the other half): 97.4 on the full index. Around a T2 photo the full index holds a median 5 entities within 1 km and 16 within 2 km (screening: 2 and 3).

"Not found" (T8c tune photos with a position, 45, against the 160 T2 and T2b photos with one; share of not-found photos answered "sure" at the cut-off that matches half the in-index ones): no position 48.9%, hard filter 17.8% (44% of these photos have nothing placed within 2 km), soft prior 48.9%.

A field the visitor names, all tune queries, full index (hit@10; paired difference with nothing named):

| Field named | T1 (138) | T2 (516) | T5 (443) | T2b (122) |
|---|---|---|---|---|
| Nothing | 45.7 | 26.7 | 42.2 | 91.0 |
| Département | 65.9; +20.3 [+13.8, +27.5] | 32.2; +5.4 [+3.7, +7.6] | 42.4; +0.2 | 97.5; +6.6 [+2.5, +11.5] |
| Commune | 82.6; +37.0 [+29.7, +44.2] | 33.5; +6.8 [+4.8, +8.9] | 42.2; 0.0 | 97.5; +6.6 |
| Museum (Joconde only) | | | 42.4; +0.2 [0.0, +0.7] | 97.5; +6.6 |

What we learned:

- The photo's position is the largest gain on phone photos of buildings so far: from 32% to 97% in the top 10 on the full index, and from 22% to 80% first. A building's photo is taken a few dozen metres from Mérimée's point, so nearness picks it out of the 16 or so known buildings within 2 km; the picture then orders the near ones.
- The soft prior scores 14.5 points above the hard filter and stays ahead with a position 300 m off. It keeps far entities, so nothing breaks when the visitor is far from anything known, but it does not help "not found": the hard filter does (48.9% to 17.8% sure-but-wrong), because half the not-found photos have nothing known within 2 km.
- Naming the commune helps archive prints (T1 +37) far more than phone photos (T2 +7): Paris or Toulouse hold too many buildings for a commune to single one out. GPS does what the commune cannot.
- Naming the museum barely helps (T5 +0.2; T2b reaches 97.5 as with the département, since it is one museum): a photo of an object already finds records of its own museum. No "Musée" filter on the site for now. The museum could be guessed from the phone's position (the nearest Muséofile museum within 300 m was the right one for 12 of 12 T2b tune photos that close), but the soft prior already favours that museum's objects.
- 28% of T2 photos carry a position, and phones often strip it when a web page reads a photo: on the site, the visitor's own position (one tap, the browser asks) matters more than EXIF.
- For the site: the soft prior (b = 1, s = 1 km), on when the photo carries GPS or the visitor turns on "Utiliser ma position". Rose Valland works have no place, so a photo of one taken with the position on ranks it lower; the visitor can turn it off.

## Step B: search by words (T7, 2026-10-13)

Expected: the site mixed the EmbeddingGemma 2 text vector (A7) and French BM25 half and half, untuned. We expected BM25 to carry names and A7 to carry descriptions, and a mix near half and half to win.

Method. T7 (technical spec §7): 1,000 publishable images in the site's index (400 Mémoire buildings, 400 Joconde objects, 200 Rose Valland works), split by entity, 500 tune. For each, Qwen3-VL 30B-A3B (`miroir words ask`; not a Google model, since EmbeddingGemma is scored) wrote the search a visitor would type, in French: 45% a few words, 35% one sentence, 20% two, in plain or expert words, with no text read off the photo and no names unless famous. 200 images also got the same search in English (T7en, 105 tune). The image and, for a building, every photo of its shoot leave the index; the answer is the building or object. Words were embedded on Modal with the site's prompt (`SearchQuery`, now one constant shared with the site) and ranked with the site's own code (`engine.word_signals`, `ranking.fuse`) over the full index (63,085 buildings and objects). `miroir words score`.

| T7 tune, hit@10 | All (500) | Mémoire (210) | Joconde (201) | Rose Valland (89) | A few words (170) | Sentences (330) | English (105) | Same 105 in French |
|---|---|---|---|---|---|---|---|---|
| BM25 alone | 4.8 | 1.0 | 4.0 | 15.7 | 7.1 | 3.6 | 0.0 | 2.9 |
| A7 alone | 17.2 | 5.2 | 14.4 | 51.7 | 11.8 | 20.0 | 21.9 | 21.9 |
| Mix A7 0.5 (the site before) | 8.0 [5.8–10.6] | 4.3 | 5.0 | 23.6 | 8.8 | 7.6 | 4.8 | 6.7 |
| **Mix A7 0.9 (the site now)** | **17.6** [14.6–21.0] | 7.1 | 13.4 | 51.7 | 14.7 | 19.1 | 23.8 | 21.9 |

A7 weight 0.7 scored 13.2. Hit@1: 7.6 at 0.9, 2.2 at 0.5.

What we learned:

- Half and half was the worst choice: BM25 on a description ("pièce de monnaie ancienne en métal") matches thousands of records equally, and its min-max score drowns the text vector. At A7 0.9 word search finds the right record in the top 10 twice as often (17.6 against 8.0).
- We kept 0.1 for BM25 rather than A7 alone (17.2, inside the error bar): T7 leaves names out by design, and names are where BM25 matters. Checked by hand: "Pont du Gard" and "nature morte au lièvre" still put the right record first at 0.9.
- English works as well as French (23.8 against 21.9 on the same images): the text vector is multilingual; BM25 is French only and finds nothing in English.
- Mémoire buildings are the hard case (7%): thousands of photos of churches and wall paintings answer the same description. Rose Valland works are the easy one (52%).
- Words refining a photo (the commune of the right record typed with T1, T2 and T5 tune photos): at the site's 0.5, hit@10 goes from 45.7 to 74.6 on T1 and 26.9 to 40.9 on T2, but from 43.1 to 39.5 on T5 (a museum's town names every object in it). 1.0 helps buildings more and objects less; the weight stays 0.5.
- Cost: $0.11 on OpenRouter (Qwen3-VL has no batch variant), $0.03 on Modal.

T6 (50 descriptions written by hand) does not exist yet; [t6-guide.md](t6-guide.md) says how to write it.

## R3: outlines (step C), sure answers, keypoints in the website (E1)

### C: outlines on the Jeu de Paume room photos (2026-10-13)

Method. `miroir detect locate`, `miroir detect rooms --option <id>`, `miroir eval detect --option <id>` (technical spec §7, T3). Each detector sees the 14 room photos at 1,024 px, as the page sends them, with step C's seven prompts. Every box is cut from the photo at 2,048 px (what the page holds), shrunk like any query photo and searched with the site's own ranking on the full index. The export has no boxes, so we found where each T3 tune artwork hangs by matching its crops to the room photo (ALIKED + LightGlue + homography): 95 of 115 (photo, artwork) pairs, 81 of 99 artworks. A hit: the outline a visitor would tap (highest IoU with the artwork, at least 0.3) puts the artwork in its top 5. The outline rule (score threshold, overlap, size) was tuned per detector on T3 tune. Results: `eval/results/R3/C-*.json`, details in `C-detail/`.

The page draws the 12 surest outlines, then "Afficher les N autres objets repérés" shows up to 40. T3 tune, 99 queries, hit@5 of the tapped outline, 95% interval:

| Detector | Every outline | First 12 | Outlines per photo | Box recall (IoU 0.5) | Detection, warm L4 |
|---|---|---|---|---|---|
| **C2 Grounding DINO tiny** | **86.9** [79.8, 92.9] | 52.5 | 17 | 81% | 284 ms |
| C1 OWLv2 base | 84.8 [77.8, 91.9] | 50.5 | 32 | 69% | 197 ms |
| C1 OWLv2 large | 84.8 [77.8, 91.9] | 51.5 | 33 | 78% | 887 ms |
| C2 Grounding DINO base | 84.8 [77.8, 91.9] | 52.5 | 26 | 74% | 357 ms |
| Located artworks (a perfect detector) | 88.9 [82.8, 94.9] | 71.7 | 6 | 100% | |

Paired, Grounding DINO tiny minus each other detector: +2.0 points, intervals from −5 to +9. C4 (Qwen3-VL 8B on Modal) was stopped before it finished: it writes its boxes one token at a time, tens of seconds a photo, too slow for the page. Modal cost of step C: about $0.60, the stopped Qwen3-VL run included.

What we learned:

- Once an outline covers an artwork, the search finds it: every tapped outline put its artwork in the top 5. What fails is coverage: these rooms hold 20 to 50 pictures, so 12 outlines cannot cover them. With every outline shown, the pass bar (70% in the top 5) is met with room to spare; with 12, it is not.
- The four detectors tie within the error bar. Grounding DINO tiny scores highest with half the outlines of OWLv2, so the photo stays readable. The website uses it.
- Photos of one object (20 T5 museum views, 20 T2b Commons photos): when the surest box covers 40% of the photo or more, the page shows no outline. That leaves outlines on 4 of 20 Commons photos and 13 of 20 museum views (often the object plus a detail).

### C: which outlines the first view shows (2026-10-13)

`miroir eval detect-order` (`eval/results/R3/C-C2-gdino-tiny-order.json`, table in `C-detail/order.json`). The site's outlines (Grounding DINO tiny, same rule), put in another order; the page draws the first ones, the rest behind "Afficher les N autres objets repérés". T3 tune, 99 queries: share whose work has an outline to tap among the first ones, then tapped hit@5.

| Order | First 12 | First 16 | First 20 | Every outline |
|---|---|---|---|---|
| Surest first (before) | 63.6 / 53.5 | 71.7 / 61.6 | 76.8 / 67.7 | 91.9 / 86.9 |
| **Biggest and most central first (now)** | 72.7 / 64.6 | 77.8 / 72.7 | **82.8 / 77.8** | 91.9 / 86.9 |
| Strongest match to a record | 72.7 / 65.7 | 79.8 / 74.7 | 82.8 / 77.8 | 91.9 / 86.9 |
| Size and centre × match⁴ | 75.8 / 70.7 | 80.8 / 75.8 | 81.8 / 76.8 | 91.9 / 86.9 |

Score: √area × closeness to the photo's centre (1 at the centre, 0 in a corner); boxes around several works stay last. The site now draws the first 20 (was 12): hit@5 of the first view goes from 53.5 to 77.8, +24.2 points [+15.2, +33.3] paired (25 works gained, 1 lost). (Surest first at 12 reads 53.5 here, 52.5 above: the page moved boxes around several works last before cutting at 12, the step C score after.) It adds no time: sorting at most 40 boxes on the GPU.

What we learned:

- Size and centre do as well as how strongly a crop matches a record, at no cost. Matching needs every outline searched before the visitor taps (17 to 40 searches per photo on the GPU), for at most a point or two: not kept.
- Dropping boxes hurts. With every outline shown, dropping boxes that hold another lowers hit@5 from 86.9 to 79.8, boxes inside another to 62.6, boxes under 0.5% of the photo to 76.8: on these walls a painting often sits inside a larger frame box, or is small. Boxes around several works cost nothing to keep, since they already come last.
- 20 outlines still read at 375 px on the densest room photo (40 outlines sent); small works get the 44 px tap area as before.

### Sure answers for objects (2026-10-13)

The site said "sure" for 8% of object searches and was right for 28% of those (T3 0%, T5 21%, T2b 75%). Its cosine cut-off cannot fix this: many records share an image (a pair of candlesticks photographed together, crops shared by neighbouring works), so the top answer scores 1.0 and is still the wrong record; raising the cut-off only removes right answers. What tells a right answer is how far it stands above the next one.

New rule (`miroir web sure`, `sure.json` in the bundle): an object search is sure when its top entity's confidence beats every other of its top 30 by at least a margin. The margin is the smallest that keeps at least 70% of sure answers right on T3, T5 and T2b tune (together and each) and at most 10% of T8 object searches sure. Result: **0.09**.

| Object searches, tune | Sure | Right among sure |
|---|---|---|
| Cut-off 0.824 (before) | 8% | 28% |
| Margin 0.09 (now) | 36% | **86%** (T3 73%, T5 73%, T2b 98%) |
| T8, entity removed (any answer is wrong) | 10% before, 9% now | |

Buildings keep their cut-off. Details: `eval/results/R3/G-detail/sure-margin.json`.

### E1 in the website: keypoint re-ranking of object searches (2026-10-13)

`miroir rerank site`, `miroir eval rerank-site`. For object searches only, the best image of each of the site's top 30 entities matched with ALIKED + LightGlue (E1's code), re-ranked by E1's mix (cosine + inliers / 100), timed on an L4 the way the site would run it: candidates read from the image volume, every keypoint computed at search time.

| Set (object queries matched) | Hit@1 before | after | Difference | Hit@10 before / after |
|---|---|---|---|---|
| T3 (99) | 55.6 | 67.7 | +12.1 [+4.0, +20.2] | 86.9 / 91.9 |
| T5 (299 of 494) | 27.1 | 30.4 | +3.3 [0.0, +6.7] | 43.8 / 44.8 |

Added time per search: median 3.1 s, 95th percentile 6.1 s. Reading the 30 candidate images from the volume takes most of it (median 3.1 s on T5, where files are read for the first time); keypoints 0.4 s, matching 0.6 s. **Not kept**: the time rule (95th percentile under 2 s) fails by a wide margin, so the run was stopped before T2b and the rest of T5. Cost: about $0.55.

### T1 archive prints: the card and its caption (2026-10-13)

Expected: T1 query photos are prints glued on a card with a typed caption. Searching the print alone should help the image models, and the caption names the commune and the building (H1: a vision model read the right commune for 113 of 138).

Method (`miroir archive remote`, `miroir archive score`). Each T1 tune photo as POP serves it, through the site's own `Engine.search` on the full index with the query's shoot hidden. `miroir.images.mount` finds the print on its card with no model (paper tone from the edges, the largest block of not-paper, writing around it, a grey photo): on the tune halves it finds a card on 133 of 138 T1 photos, and wrongly on 3 of 488 T5, 4 of 291 T2b, 1 of 99 T3, 0 of 516 T2 and 0 of 150 T8c. Qwen3-VL Instruct, 2B and 4B (open, on a Modal L4), copies the caption line that names the place. Its commune, matched against the index's communes, gives a position (H2's soft prior); its words join the search as typed words do, at a weight against the photo's 1.

| T1 tune, 138 prints, full index | Hit@1 | Hit@10 |
|---|---|---|
| Whole photo (the site today) | 34.1 | 45.7 [38, 54] |
| The print alone, card cut off | 11.6 | 21.0 |
| Whole photo + caption's commune as position (1 km) | 36.2 | 48.6 |
| Print alone + words 0.5 + commune (2B) | 37.0 | 52.2 |
| Whole photo + caption words, weight 1 (2B) | 61.6 | 80.4 [74, 87] |
| Whole photo + caption words, weight 1 + commune (5 km, 4B) | 63.0 | 82.6 |
| **Whole photo + caption words, weight 1 (4B), shipped** | **70.3** | **87.0** [81, 92] |
| Whole photo + caption words, weight 2 (4B) | 73.2 | 87.7 |

Captions: the 2B named a commune the index knows on 100 prints (88 right), the 4B on 106 (95 right). Warm reading time on an L4: 2B median 1.21 s (95th percentile 2.37 s), 4B 1.38 s (2.05 s). Cost of the whole step: $0.20 on Modal, none on OpenRouter. Result files: `eval/results/R3/T1archive-*.json`.

What we learned:

- The caption's words carry the gain: 46% to 87% in the top 10, past the 80% bar. BM25 finds the commune and the building's name in the record text.
- Cutting the card off loses more than half the hits. The index's own prints sit on the same cards, and EmbeddingGemma 2 likely reads their typed captions too, so the whole card matches better than the print alone. The site still finds the card, but only to decide when to read the caption.
- The commune as a position helps the photo alone a little (+3) and hurts once the words are in: a commune centre pulls in every building near it, while the words already name the right commune.
- The 4B reads communes better than the 2B (95 against 88 right) for 0.2 s more; the 4B stays for machines with a GPU. (2026-11-18: on the CPU machine the site reads captions with Mistral Large 4 by API.)
- Weight 2 scores the same as 1 within the error bar; the site keeps 1.

### T1 archive prints: caption words weighed apart from typed words (2026-10-13)

Expected: step B set typed words to text vector 0.9, BM25 0.1, and caption words followed. On `full-f2` that dropped T1 with its caption from 89.1 to 79.7 hit@10. Captions are mostly place names, which BM25 finds, so captions should do best with BM25 leading, while typed words keep 0.9 / 0.1.

Method. `miroir archive score --model qwen3-vl-4b --only words-1 --caption-a7 …`: the shipped rule (whole photo, caption words at the photo's weight, 4B captions), cached captions and vectors, no model run, index `full-f2`. Only the caption's two weights change; typed words stay at 0.9 / 0.1 (`TextWeights.caption_a7`, `caption_bm25` in `routing.json`).

| T1 tune, 138 prints, `full-f2`: caption words, text vector / BM25 | Hit@1 | Hit@5 | Hit@10 |
|---|---|---|---|
| 0.9 / 0.1 (typed words' weights, the site before) | 62.3 | 76.8 | 79.7 [73, 86] |
| 0.5 / 0.5 | 71.0 | 82.6 | 89.1 [83, 94] |
| **0.3 / 0.7 (the site now)** | **71.0** | **84.1** | **89.1** [84, 94] |
| 0.1 / 0.9 | 72.5 | 84.8 | 88.4 [83, 93] |
| 0 / 1 (BM25 alone) | 70.3 | 84.8 | 88.4 [83, 93] |

What we learned:

- Any BM25-led mix wins back the ten points: 0.5 to 0 all score 88–89 hit@10, one print apart. The site takes 0.3 / 0.7, in the middle of that flat stretch.
- Other sets cannot get worse in the bundle's own scores: they search without captions (T5 43.2, T2b 94.5 hit@10, T8 9.6% and T8c 3.3% sure are the same after the rebuild). On the site, caption words reach a photo only when the card finder fires: 3 of 488 T5 and 4 of 291 T2b photos, 0 of T8c, so at most 0.6 and 1.4 points could move there. For a building, adding words can only lower the "sure" rate: the top result's confidence is its photo cosine, and the photo alone already puts the highest cosine first.
- Result files: `eval/results/R3/T1archive-words-1-caption*.json`.

## Storage for all of POP (2026-10-13)

All of POP is about 3 million images, 20 times `full-f2` (146,952). Kept as today (both models in float16 on the GPU) that is 4.6 GB for EmbeddingGemma 2 (A7) and 51 GB for MegaLoc (A3): only an 80 GB GPU holds it. Tested on the stored `full-f2` vectors with the site's ranking, tune halves, cut-offs set again per variant as `build-index` sets them (`eval/results/R3/S-detail/storage-full-f2.json`). Hit@1 / hit@10, and the share of not-found searches still answered sure:

| Storage | Bytes per image | T1 | T2 | T2b | T3 | T5 | T8 sure | T8c sure |
|---|---|---|---|---|---|---|---|---|
| Today: both float16 | 18,432 | 34.1 / 45.7 | 25.8 / 36.8 | 82.1 / 94.5 | 55.6 / 86.9 | 27.2 / 43.2 | 9.2% | 4.0% |
| Both int8 (one scale per row or per dimension) | 9,216 | 34.1 / 45.7 | 25.8 / 36.8 | 82.1 / 94.5 | 56.6 / 86.9 | 27.2 / 43.2 | 9.2% | 4.0% |
| A3 PCA 4,096, int8 | 4,096 + A7 | 34.1 / 45.7 | 23.6 / **31.4** | 80.4 / 94.5 | 58.6 / 86.9 | 27.0 / 42.6 | 10.0% | 4.0% |
| A3 PCA 2,048, int8 | 2,048 + A7 | 33.3 / 45.7 | 21.7 / **29.8** | 80.8 / 94.8 | 53.5 / 86.9 | 26.4 / 42.0 | 9.6% | 4.0% |
| Two stages: A7 top 2,000 only, exact A3 on them | | 34.1 / 45.7 | 25.0 / 34.3 | 81.1 / 94.8 | 55.6 / 85.9 | 27.6 / 43.0 | 9.2% | 4.0% |
| **Two stages: A7 top 2,000 + A3 PCA 1,024 top 2,000, exact A3 on them** | 1,024 + 768 on the GPU, 8,448 in RAM | 34.1 / 45.7 | 25.6 / 35.9 | 81.1 / 94.2 | 55.6 / 85.9 | 27.2 / 43.2 | 9.2% | 4.0% |

- **int8 loses nothing** on any set, for either model, and halves the size.
- **PCA loses phone photos of buildings.** At 4,096 dims T2 hit@10 drops 5.4 points, at 2,048 dims 7. MegaLoc spreads its variance: 1,024 dims hold 64% of it, 2,048 80%, 4,096 93%.
- **Two stages keep every set within 1 point** (T2 hit@10 −0.9, T3 −1.0, the rest within 0.3); sure answers and not-found rates do not move. The right building is in the shortlist for only 55% of T2 photos with A7 alone, 60% with the PCA shortlist added (T1 83%, T5 89%, T3 and T2b 100%), yet hit@10 barely moves: a building outside the shortlist was rarely in the top 10 before. A7's top 5,000 alone gives T2 35.7.
- **Time on an L4 at 3 million images** (random vectors, 1.3 million entities, one-minute run): A7 float16 product 18 ms; A3 PCA 1,024 in int8 60 ms; the whole two-stage step (both shortlists, 4,000 int8 rows read from host memory, exact cosines) 87 ms; today's NumPy ranking over 3 million images (best image per entity, min-max, sort) 236 ms on the container's CPU. With the models (about 200 ms today) a warm search stays near half a second on the GPU side.

The switch is `IndexSpec.a3_shortlist_dims` (`miroir.web.store`); bundle `full-f2-shortlist` is `full-f2` stored this way. Its `report.json`, built by the shipped code with MegaLoc whole in int8, gives the same figures as the row in bold: T1 45.7, T2 35.9, T2b 94.2, T3 85.9, T5 43.2 hit@10; T8 9.6%, T8c 3.3% sure; sure answers on T2 17.4% (72% right), as today. The site keeps `full-f2` until a bundle is too big for the GPU.

## H4: a vision model leads the search (2026-10-16)

> Everything below comes from H4's own agent, deleted on 2026-11-04: its tools, brief, schemas and lenient filters had drifted from the site's, and it had none of the site's method. Since then `miroir vlm h4` runs the deployed agentic search (H5) offline (technical spec §7.4), and it has not been run: the deployed method has never been scored on the test sets. Expected cost, from H4's S3 and S4 ($0.015–0.017 a photo at up to 8 tool calls) and the site's smoke tests ($0.003–0.005 a call, 17–18 calls for 3 conversations), the deployed agent making 6–12 calls a query: about $0.04 a query, so $0.3–0.5 for the 10-photo test (`uv run miroir vlm h4 --max-usd 1`), about $1 for `--per-set 5` (20 queries), and $35–60 for all 1,196 tune queries (`--all`), more than the usable budget had left when H4 ran: a full run is a project decision.

Method: technical spec §7.4. Mistral Large 4 (open) sees the photo and drives image search (A7, A3, or a mix), text search (BM25) and filters (boost or hard cut), three ways: one plan carried out by code (S1), the plan then a review of its top 20 as thumbnails (S2), a free loop of up to 8 tool calls (S3). Baselines on the same queries: G5 with F2 photos, and H1 redone with the same model (its words alone, and mixed with A7 as H3). Gallery `screening-v2-publishable-fetched+F2`; tune halves a closed model may see (T1 138, T2 516, T3 99, T5 443).

Expected (written 2026-10-16, before any paid call). G5 stands at hit@1 / hit@10: T1 37.0 / 50.7, T2 31.2 / 40.5, T3 56.6 / 89.9, T5 39.7 / 61.2.

- T1 is won by reading, not by leading. Mistral should copy the typed caption as Qwen and Gemini did, so H1, H3 and all three scenarios land near 85–95 hit@10, far above G5; the scenarios beat H3 by a few points at most, mostly at hit@1, through a commune filter. A hard commune filter on a misread caption loses a few prints.
- T2 is where leading could pay. No caption, but the model may name a well-known building or its town, and S2 and S3 can check the colour F2 photos by eye. Guess: S1 near G5 (±3), S2 and S3 5–10 points above it at hit@10, more at hit@1. H1 alone stays well below G5 (under 25).
- T3 has nothing to read, and G5 is already strong. S1 risks a few points by adding text or the wrong weights. Looking at thumbnails should lift hit@1 (crops of one negative look alike to the eye), by 5–10 points in S2 and S3; hit@10 moves little.
- T5: labels now and then, no place. S1 near G5; S2 and S3 a few points up at hit@1 by eye, hit@10 within the error bar.
- Hard filters: used on T1 when a caption names the commune, rarely elsewhere. S3 averages 3–5 tool calls, mostly one image search, one text search and one view; a few runs loop on near-identical searches until the 8-call limit.
- Cost, by the project lead's estimate before measuring: S1 about $3 for all 1,196 queries, S2 about $10, S3 about $40. The 20-query smoke test should cost under $2.

Change of plan (2026-10-16, after a 20-query smoke test of S1–S3 and before any S4 call): the product owner set the test to 10 photos (T1 2, T2 3 with 2 placed, T3 2, T5 3), every scenario on the same 10, and no full run. Ten photos show how the model behaves, not a score: the guesses above stay as written, unscored.

S4, ask then search (expected, written before any S4 call). The past runs say which answers matter: the photo's position lifts T2 by 66 points of hit@10 with the soft prior, the commune lifts T1 by 37, the museum barely moves T5. Our guess on whether the model asks the useful questions:

- It will ask where the photo was taken almost every time, since that is the obvious question. That helps T1 (the commune) and the two placed T2 photos, but only if the model turns "à Nantes" or a position into a commune or `near` filter; a position as raw numbers may puzzle it, and we expect it to use `near` on one of the two at most.
- It will also ask what the thing is and which museum, which add little: the photo already shows the kind, and the museum barely helps.
- It will ask for names (the artist, the building's name) now and then, and get "je ne sais pas": a wasted question, not a wrong answer.
- On these 10 photos, S4 should match or beat S3 on T1 and the placed T2 photos, and tie elsewhere. It costs about one more short call than S3, plus the visitor's call.

Results, 10 photos (2026-10-16). Ten photos show how the model behaves, not a score: no interval, and a one-photo swing is noise. `uv run miroir vlm h4 --max-usd 1`; traces and costs in `MIROIR_DATA_DIR/vlm/h4/photos-10/` (`traces-short.txt` holds every S3 and S4 run, `photos.json` the tables below). Rank of the right answer, 1 is first; H3 mixes A7 0.7 with H1, the weight both models picked in H1, since 10 photos cannot pick one. The three T2 photos carry a position.

| Photo | G5 | H1 | H3 | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|---|---|
| T1-5abbedd3a1592af1 | 45 | 1 | 1 | 1 | 1 | 1 | 1 |
| T1-c47020a775274aeb | 251 | 1 | 1 | 1 | 1 | 1 | 1 |
| T2-commons-1782acd640f2f52c | 7 | 249 | 127 | 7 | 2 | 2 | 6 |
| T2-commons-419bbc177c577f59 | 4 | 4 | 3 | 2 | 2 | 2 | 1 |
| T2-commons-c3ba71e2af6f7d2c | 1 | 1,006 | 34 | 1 | 1 | 1 | 1 |
| T3-0ed7a0d82a0ff006 | 35 | 3,639 | 14 | 10 | 10 | 49 | 10 |
| T3-24c5dbe4813fe02f | 1 | 85 | 8 | 219 | 219 | 1 | 1 |
| T5-0993838f4998c05f | 74 | 138 | 242 | 55 | 55 | 94 | 84 |
| T5-b7b7cd0dc2a09eea | 16 | 1 | 2 | 2 | 2 | 2 | 21 |
| T5-ec6850ff384a9a42 | 2 | 343 | 43 | 2 | 3 | 2 | 17 |

Cost per photo, as paid: H1 $0.0008, S1 $0.0010, S2 $0.0032 (S1's call included), S3 $0.015 (6–42 thousand tokens in), S4 $0.017 (6–41 thousand). Mistral counts a 512 px photo as about 300 tokens and a 256 px thumbnail as about 140, so long loops cost through repeated history, not images. All tune queries (1,196) would cost about $0.90 (H1), $1.20 (S1), $3.90 (S2), $18 (S3), $20 (S4): $44 for everything, under the $50 estimate but more than the $16 left in the usable budget. Paid for H4 in all: $0.55 (two smoke tests of S1–S3 on 4 and 20 queries, then S4 on the 10 photos; every other reply was replayed).

What the runs show:

- T1 is read, as expected: every Mistral run, H1 included, puts both prints first from the typed caption, where G5 ranks them 45 and 251. Leading adds nothing there.
- S4's questions: 3 every time (30). By the question's words: place 9, kind 7, museum 7, name 2, other 5 (a plaque or label, "did you take it yourself"). It asked where the photo was taken on every photo but never for the phone's position, so the visitor answered with the town and the `near` filter was never used: the 66-point gain of a position never came into play. It asked which museum on all 3 museum objects and got it each time, which helps little, as H2 found. 18 of 30 answers were "je ne sais pas": questions about labels, plaques and what the visitor saw near the object, which the simulated visitor cannot know.
- What the answers changed against S3: one T2 windmill went from rank 2 to 1 (the visitor said Ambon, Morbihan; S3 had guessed Vendée), and the T3 crop from 49 to 10. Two T5 objects went from 2 to 21 and 17: with the museum's town in hand, the model put hard Saint-Omer filters on every search or chased a medal "Louis XIV" by text, and lost the image match. One T2 building fell from 2 to 6 when the model cut its answer to 5 names.
- S3 uses its whole budget: 7 tool calls on average, 8 on 6 photos, with 5 calls refused past the limit; S4 stops sooner (5.3). Both call text search more than image search (31 against 27 in S3), and S3 often searches the same idea in other words.
- S2's review leaves the right answer where S1 put it on 8 of 10 photos; it moved it up once (T2, 7 to 2) and down once (T5, 2 to 3). S1's plan lost a T3 crop that G5 had first (rank 219) by adding a text query and a boost on the wrong kind of object.
- Failure modes: no bad JSON, no loop without end, no invented id in a final answer. The model sends filter keys that do not exist ("description"), and once a garbled one; they are dropped without a word back. The simulated visitor sometimes tacks "je ne sais pas" onto an answer it knows, and said "c'est moi qui ai pris la photo" for an archive print.

## Crop slice test (2026-11-03)

Question: do crop vectors help find a whole from a photo of one of its parts, and by how much? A slice, to decide whether crops of all of POP are worth paying for (docs/search-levels.md, step 4). `uv run miroir scw crop-slice --render --gallery 20000 --t2-queries 100`, then `uv run miroir eval crops`; scores in `eval/results/R3/SL-crop-slice.json`.

Method.

- **Gallery.** 20,000 image rows of the `pop-all` index: every row of the answers of VET (3 queries), PARTS tune (180), T3 tune (99) and 100 T2 tune queries drawn with the project seed (11,661 rows), and 8,339 other rows drawn with the same seed. Query photos are left out. 203 Commons photos have no stored file and keep their whole vectors only.
- **Crops.** Each stored photo (at most 1,024 px) cut into a 2×2 grid of windows 60% of each side (neighbours share 20%) and a 3×3 grid of 40% (sharing 10%); the overlap keeps a part lying on a grid line whole in one window. Each window shrunk as the whole photos were (512 px JPEG) and embedded with MegaLoc (A3). Whole vectors are the bundle's own (A7 in float16, A3 in int8).
- **Ranking.** As on the site: each photo routed by the type guess and its colour (archive building: A7 alone; colour building: A3 alone; object: A7 0.2, A3 0.8), an entity takes its best image per model, min-max, weighted sum. With crops an image's A3 score is the best of its whole and crop cosines. hit@k as in R1: the first right entity's rank.
- **Two measures.** The slice ranks the gallery's 7,930 entities only: easy, since most look-alikes are missing, but each look-alike there has crops too. The full-index estimate ranks all 885,596 entities of `pop-all` as the site does (A7 and A3 shortlists, exact A3 on 4,000 images), the gallery's entities also with their crops; it flatters crops, since none of the other 2.2 million images gets any.
- **Machine.** Every L4, L40S and H100 in fr-par-1, fr-par-2 and pl-waw-2 was out of stock from 09:30 to 11:00; the run used a RENDER-S (Tesla P100, 16 GB), the one GPU in stock: 257,231 crops in 90 minutes, 48 a second. No A7 crops (no bfloat16 on that GPU and too slow), so the sample with A7 crops planned for VET and PARTS was dropped. Cost €3.10, failed starts included.

Hit@1 / hit@10:

| Set | Queries | a. Today (whole) | b. + 2×2 | c. + 2×2 + 3×3 | d. + 3×3 |
|---|---|---|---|---|---|
| **Full-index estimate** | | | | | |
| VET | 3 | 66.7 / 100 | 66.7 / 100 | 66.7 / 100 | 66.7 / 100 |
| PARTS | 180 | 42.8 / 58.3 | 50.0 / 66.7 | **61.7 / 78.9** | 61.1 / 76.7 |
| T2 (100) | 100 | 54.0 / 65.0 | 54.0 / 67.0 | 55.0 / 68.0 | 55.0 / 66.0 |
| T3 | 99 | 56.6 / 82.8 | 62.6 / 85.9 | 65.7 / 89.9 | 64.6 / 89.9 |
| **Slice (20,000 images)** | | | | | |
| VET | 3 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| PARTS | 180 | 64.4 / 77.2 | 67.8 / 82.8 | 77.8 / 88.3 | 77.8 / 88.9 |
| PARTS altarpiece | 30 | 53.3 / 70.0 | 63.3 / 80.0 | 76.7 / 90.0 | 76.7 / 90.0 |
| PARTS statue | 30 | 100 / 100 | 96.7 / 100 | 100 / 100 | 100 / 100 |
| PARTS painting | 30 | 70.0 / 83.3 | 73.3 / 83.3 | 83.3 / 93.3 | 83.3 / 93.3 |
| PARTS furniture | 30 | 56.7 / 70.0 | 60.0 / 76.7 | 73.3 / 83.3 | 73.3 / 83.3 |
| PARTS stained glass | 30 | 46.7 / 63.3 | 53.3 / 76.7 | 70.0 / 83.3 | 70.0 / 83.3 |
| PARTS building | 30 | 60.0 / 76.7 | 60.0 / 80.0 | 63.3 / 80.0 | 63.3 / 83.3 |
| T2 (100) | 100 | 68.0 / 75.0 | 68.0 / 77.0 | 69.0 / 78.0 | 68.0 / 78.0 |
| T3 | 99 | 70.7 / 91.9 | 72.7 / 93.9 | 74.7 / 94.9 | 74.7 / 94.9 |

Today's full-index figures match the bundle's own report within ties (T3 56.6 / 82.8 against 54.5 / 82.8).

Wrong record first (slice; "lost": right first before, wrong first after; "gained": the other way):

| Set | b. lost / gained | c. lost / gained | d. lost / gained |
|---|---|---|---|
| PARTS | 4 / 10 | 2 / 26 | 2 / 26 |
| T2 | 1 / 1 | 1 / 2 | 1 / 1 |
| T3 | 1 / 3 | 2 / 6 | 2 / 6 |

VET, rank of the altarpiece (PM95000723), any of its photos, then through the photo from before 1896 (APMH047981) alone, its other photos hidden. Today → 2×2 → 2×2 + 3×3:

| Query | Any photo, slice | Any photo, full index | Target photo alone, slice | Target photo alone, full index |
|---|---|---|---|---|
| VET-1 sale catalogue, Mise au tombeau | 1 → 1 → 1 | 1 → 1 → 1 | 261 → 485 → 285 | past 2,000 |
| VET-2 the altarpiece today | 1 → 1 → 1 | 3 → 2 → 2 | 1 → 1 → 1 | 3 → 2 → 2 |
| VET-3 sale catalogue, Descente de croix | 1 → 1 → 1 | 1 → 1 → 1 | 87 → 93 → 91 | 1,790 → 1,753 → 1,698 |

What the runs show:

- Crops find wholes from their parts. On PARTS, 2×2 + 3×3 lifts hit@10 by 20.6 points over the whole index (estimate) and 11.1 in the slice, where the look-alikes have crops too; 26 queries gain first place, 2 lose it. 3×3 alone does nearly as well (76.7 against 78.9): the 2×2 windows add little once the 3×3 ones are there.
- Altarpieces, furniture, stained glass and paintings gain 10–20 points of hit@10 in the slice. Statues were already found. Building details barely move: half are black-and-white Mémoire photos, which the site ranks by A7 alone, and A7 had no crops here.
- Nothing gets worse: T3 gains 7 points of hit@10 (its queries are crops of room photos), T2 3. Crops put a wrong record first for 5 of the 379 queries, and the right one for 34.
- VET: the altarpiece is found first through its other photos, crops or not. Through the 1896 photo alone, crops do not help: each stolen group fills about 3% of that photo, a 3×3 window 16%, and crops of other photos rise as much as the target's.
- Not measured: A7 crops, a 50,000-image gallery, all T2 queries, and crops stored shorter than 8,448 numbers.
- Full run, MegaLoc only, at the L40S speed of 135 images a second (€1.47 an hour): 2×2 is 8.6 million crops, about 18 hours, €26; 3×3 is 19.3 million, about 40 hours, €58; both about €84. Kept whole in int8, 3×3 crops would take 163 GB, which no machine here serves; at 1,024 numbers, 20 GB. The shorter crops need their own test before the full run.

## Short crops (2026-11-03)

Question: crops of all of POP kept whole would weigh 163 GB in int8, more than any machine here serves. Can they be kept shorter and still find wholes from their parts, without letting look-alikes pass the right record? `uv run miroir scw crop-short-slice`, then `uv run miroir eval crop-short`; scores in `eval/results/R3/SL-crop-short.json`.

Method.

- **Crops.** The crop slice's 19,787 stored files, cut into the same 3×3 grid (178,083 crops), embedded with MegaLoc on an L40S in float32 and in bfloat16, every vector kept. The float32 crops match the slice test's to 0.0005 on every one of 7.6 million query–file cells. 27 minutes, €0.66.
- **Shortened** to the first 1,024, 512, 256 or 128 axes of the `pop-all` PCA (fitted on whole photos), or of a PCA fitted on the crops of the slice's other photos (never an answer's), in int8 with one scale per crop. Two scales: "norm", the cosine of the shortened vectors renormalised, as the site's whole-photo shortlist uses it; "approx", the whole cosine put back from the PCA (coordinates, plus each crop's dot with the PCA mean).
- **Two-stage.** Short vectors pick, whole ones score. Picking files: each query's top 20 (or 100) files of the slice's 19,787, about the share 2,000 (or 10,000) files are of all of POP. Picking crops: the share of the slice that 5,000, 20,000 or 50,000 crops are of all of POP's 19.4 million.
- **Ranking and measures** as in the crop slice test: an image's MegaLoc score is max(whole, weight × best crop); the slice (every photo has crops) and the full-index estimate (only the answers have crops). Tune halves only.

Hit@1 / hit@10:

| Variant | PARTS slice | T2 slice | T3 slice | PARTS full est. | T2 full est. | T3 full est. |
|---|---|---|---|---|---|---|
| Today, no crops | 64.4 / 77.2 | 68.0 / 75.0 | 70.7 / 91.9 | 42.8 / 58.3 | 54.0 / 65.0 | 56.6 / 82.8 |
| 3×3 whole length, float32 | 77.8 / 88.9 | 68.0 / 78.0 | 74.7 / 94.9 | 61.1 / 76.7 | 55.0 / 66.0 | 64.6 / 89.9 |
| 3×3 whole length, bfloat16 | 77.8 / 88.9 | 68.0 / 79.0 | 74.7 / 94.9 | 61.1 / 77.2 | 55.0 / 66.0 | 63.6 / 89.9 |
| PCA 1,024, approx | 70.6 / 87.2 | 68.0 / 81.0 | 71.7 / 94.9 | 47.2 / 65.6 | 55.0 / 65.0 | 58.6 / 88.9 |
| PCA 256, approx | 64.4 / 81.1 | 68.0 / 75.0 | 70.7 / 90.9 | 42.8 / 58.3 | 54.0 / 65.0 | 56.6 / 83.8 |
| PCA 1,024, norm | 76.1 / 88.9 | 63.0 / 73.0 | 74.7 / 90.9 | 66.7 / 83.3 | 59.0 / 72.0 | 67.7 / 89.9 |
| PCA 512, norm | 75.6 / 87.8 | 63.0 / 72.0 | 72.7 / 89.9 | 67.2 / 84.4 | 61.0 / 71.0 | 67.7 / 88.9 |
| PCA 256, norm | 73.3 / 86.7 | 59.0 / 73.0 | 68.7 / 85.9 | 63.9 / 82.8 | 59.0 / 71.0 | 64.6 / 85.9 |
| PCA 256, norm, weight 0.9 | 74.4 / 86.7 | 60.0 / 73.0 | 69.7 / 87.9 | 65.0 / 82.8 | 60.0 / 71.0 | 64.6 / 87.9 |
| PCA 128, norm | 66.1 / 83.9 | 52.0 / 65.0 | 63.6 / 80.8 | 59.4 / 81.7 | 51.0 / 65.0 | 60.6 / 81.8 |
| Crop PCA 256, norm | 71.7 / 88.9 | 58.0 / 71.0 | 66.7 / 85.9 | 62.8 / 85.6 | 58.0 / 69.0 | 64.6 / 84.8 |
| Two-stage, PCA 256 picks top 20 files | 76.7 / 87.2 | 69.0 / 80.0 | 75.8 / 94.9 | 60.6 / 75.0 | 55.0 / 66.0 | 64.6 / 89.9 |
| Two-stage, PCA 128 picks 5,000 of POP's crops | 76.1 / 86.1 | 69.0 / 79.0 | 74.7 / 96.0 | 60.6 / 73.9 | 55.0 / 66.0 | 63.6 / 88.9 |
| **Two-stage, PCA 128 picks 20,000 of POP's crops** | **77.8 / 88.3** | **68.0 / 79.0** | **75.8 / 96.0** | **61.1 / 76.1** | **55.0 / 66.0** | **64.6 / 89.9** |
| Two-stage, PCA 256 picks 20,000 of POP's crops | 77.8 / 88.9 | 68.0 / 78.0 | 75.8 / 94.9 | 61.1 / 76.7 | 55.0 / 66.0 | 64.6 / 89.9 |

int8 storage moves no figure by more than a point against float32. Wrong record first, slice ("lost": right first before, wrong first after): whole length loses 1 T2 and 2 T3 queries; PCA 256 norm loses 10 T2 and 8 T3; PCA 128 norm 16 and 12; two-stage with PCA 128 and 20,000 crops 1 and 1, as whole length does.

Speed of MegaLoc on the L40S, 1,024 crops, cosine with float32 (`trial.json`): float32 241 crops a second; TF32 449 (worst cosine 0.999996); bfloat16 790 (worst 0.961); float16 764 (worst 0.9996, median 0.999994).

What the runs show:

- Short crops alone do not hold. Renormalised, they keep most of PARTS' gain but let look-alike crops pass the right record: T2 hit@1 falls from 68 to 59–64 and T3 hit@10 from 92 to 86–91, at every length, int8 or not. A lower weight (0.8–0.95) does not fix it, and neither does a PCA fitted on crops. The full-index estimate hides this: there only the answers have crops, so inflated crop scores only lift answers.
- Put back on the scale of a whole cosine ("approx"), short crops lose nearly all of their effect: two parts that match share their detail on the axes the PCA drops, so the short cosine of a matching crop falls short of its whole cosine. Judging a crop against its own photo in the short space did no better (T2 hit@1 59 at 512 axes).
- Picking with short vectors and scoring with whole ones keeps the whole-length result. 128 axes picking 20,000 crops of all of POP equals the whole-length crops on all three sets, within a point; 5,000 crops keep 85% of PARTS' gain.
- float16 MegaLoc is three times faster than float32 for the same vectors. bfloat16 is as fast but further off (its slice scores still match).

Decision: two stages. 128 axes in int8 (2.5 GB for all of POP, on the GPU) pick 20,000 crops per search; their whole vectors in int8 (164 GB, on a disk of their own) score them. Every crop of POP embedded once in float16, both forms kept.

## Crops of all of POP (2026-11-03)

Question: with crops of every POP photo, does the site find wholes from their parts, and does anything else get worse? `uv run miroir scw crop-embed` (4 ranges), `uv run miroir scw crop-bundle`, `uv run miroir scw crop-measure`; scores in `eval/results/R3/SL-pop-all-crops.json`.

Method.

- **Crops.** Every stored file of `pop-all` (2,152,947; 7 unreadable) cut into 3×3 windows of 40% (19,376,523 crops), embedded with MegaLoc in float16, each kept twice: 256 PCA axes (the `pop-all` PCA) and the whole vector in int8. One L40S and six L4 side by side, 3 h 50 min in all, €23.39 (an L40S did about 370 crops a second here, an L4 about 190; reading the files from Object Storage, not the GPU, held them back).
- **Bundle `pop-all-crops`.** `pop-all` plus 128 axes of every crop in int8 (2.5 GB, on the GPU), the whole crop vectors in int8 (164 GB, on a disk of their own) and which crop file each image row has (2,247,002 of 2,257,225 rows; Commons photos have none).
- **Search** (`miroir.web.crops`): the query's 128-axis vector meets every crop on the GPU; the best 5,000 (or 20,000) crops are read whole from disk and scored exactly; each image takes its file's best crop; the 2,000 best images join the MegaLoc shortlist; an image's MegaLoc score is max(whole, crop). Routing and fusion as before.
- **Measure.** The tune halves of T1, T2, T2b, T3, T5, PARTS and VET (1,718 queries; 10 Commons photos without stored vectors left out), each searched by the site's own code on an L40S with a 200 GB Block Storage volume (5,000 IOPS) for the whole crop vectors: crops off (the `pop-all` search), crops on with 20,000 rescored crops, and with 5,000. A POP query photo uses its stored vectors and is hidden from its own search with the images its set hides. The machine: €2.35, plus €1.22 for three starts that failed (too many open files; Object Storage answering "internal error").

Hit@1 / hit@10 over all of POP, tune halves:

| Set | Queries | Crops off (`pop-all`) | Crops on, 5,000 rescored | Wrong first, lost / gained (20,000 rescored) |
|---|---|---|---|---|
| PARTS | 180 | 42.8 / 58.3 | **53.9 / 71.1** | 4 / 24 |
| T3 | 99 | 54.5 / 82.8 | 57.6 / 85.9 | 2 / 5 |
| T2 | 516 | 53.7 / 64.9 | 55.4 / 64.3 | 4 / 15 |
| T2b | 291 | 78.0 / 88.0 | 78.4 / 88.3 | 4 / 5 |
| T5 | 491 | 26.9 / 41.8 | 28.1 / 42.8 | 2 / 8 |
| T1 | 138 | 45.7 / 59.4 | 45.7 / 59.4 | 0 / 0 |
| VET | 3 | 66.7 / 100 | 66.7 / 100 | 0 / 0 |

20,000 rescored crops give the same figures to a tenth (T2 55.8 / 64.5). VET: the altarpiece stays first for VET-1 and VET-3; for VET-2 it goes from third to fourth.

Time on the L40S, median per query, ranking only (the models' time is the same either way): crops off 120–190 ms; crops on with 5,000 rescored 510–600 ms (the crop step alone 390–420 ms); with 20,000, 1.3–2.3 s (the step alone 1.2–2.1 s, most of it reading the disk). End to end on the three VET photos (models included), with 20,000: 1.5 s against 0.25 s; with 5,000 expect about 0.65 s. Memory on the L40S: 14.2 GB of GPU at most (both models, gallery and crops); the process peaked at 50.5 GB of host memory while loading.

What the runs show:

- Crops find wholes from their parts over the whole index: PARTS hit@10 58.3 → 71.1, hit@1 42.8 → 53.9; 24 queries gain first place, 4 lose it. Less than the slice's estimate (76.7), as expected: every photo of POP now has crops too.
- Nothing else gets worse beyond a query or two. T3 gains 3 points (its queries are crops of room photos), T2 hit@1 and T5 a point or two; T2's hit@10 loses 0.6 (3 of 516 queries). T1 (archive prints, ranked by EmbeddingGemma 2 alone) does not move: crops are MegaLoc only.
- Rescoring 5,000 crops does as well as 20,000 and takes a quarter of the time: the bundle keeps 5,000.

## A site without a GPU (2026-11-05)

Question: can the site run on a CPU machine with little memory, a photo search under 20 s, at today's 2.26M images and 19.4M crops, and at about 4.4M images and 39M crops after the ministry's export? `uv run miroir eval cpu-index`; scores in `eval/results/R3/SL-cpu-index.json`. No model ran and no paid machine started: quality, index sizes and index times are measured, photo search times and model memory are estimates.

**Answer.** Yes, on a POP2-8C-32G (8 CPUs, 32 GB, €0.29 an hour). Keep EmbeddingGemma 2 (A7) as a full scan in int8; put MegaLoc's (A3) 1,024-axis shortlist and the crops' 128 axes in FAISS IVF-PQ indexes, each search reading an eighth of the lists; score the shortlists from whole vectors on disk. Every set stays within a point of today's hit@10 on the sample. Estimated photo search: 6–7 s at today's size, about 10 s at 4.4M images. 16 GB is too tight even today.

Method.

- **Sample.** 200,380 rows of `pop-all` (8.9%), seeded: every image of every entity a tune query needs, then runs of 400 neighbouring rows, read from the bucket by range. No whole file came down. Each arm goes through the site's own `engine.final_a3` and `ranking.rank_photo`; "exact" is today's search on the same sample, crops on. The sample is easier than all of POP, so only the gaps with exact mean anything, not the levels.
- **Scale.** Shortlists shrink with the sample: 10,000 images of POP are 885 here. A row of the table names its size on all of POP. Lists scale the same way: 1,024 lists here, a search reading 128, match 8,192 lists reading 1,024.
- **Off-list images.** An index gives no cosine for them, so they take the lowest exact cosine of the shortlist, and 1% of the rows are always scored, so min-max scaling keeps its low end. Without those rows the figures hardly moved, so they can go.
- **Crops at full scale.** All 19.4M short vectors are on the Mac, so both crop indexes were built on all of them and checked on 462 queries against the exact pick.
- **Whole crops at fewer bits.** Worked out from the int8 rows the search reads, each row renormalised.

Hit@10; T1 stays 70.3 and VET 3 of 3 in every row below:

| Search (sizes on all of POP) | Index memory, 2.26M / 4.4M | PARTS | T2 | T2b | T3 | T5 |
|---|---|---|---|---|---|---|
| Exact, today | 8.1 GB + 2.5 GB crops, on GPU | 78.9 | 74.0 | 95.5 | 88.9 | 63.1 |
| Crops off | | 68.3 (hit@1 55.6, was 67.8) | 71.7 | 94.8 | 85.9 | 62.9 |
| **A7 scan, A3 1,024 axes PQ128, crops PQ32, 10,000** | **2.9 / 5.7 GB** | **78.9** | **73.3** | **94.8** | **88.9** | **63.3** |
| A7 scan, A3 256 axes scanned, crops PQ32, 4,000 | 3.1 / 6.1 GB | 78.9 | 73.1 | 94.8 | 87.9 | 63.3 |
| All three by index, PQ96, A3 1,024 axes, 10,000 | 1.4 / 2.8 GB | 76.1 | 72.9 | 95.2 | 88.9 | 63.5 |
| All three by index, 256 axes, 2,000, reading a 32nd of the lists | 1.2 / 2.5 GB | 77.2 | 72.1 | 94.5 | 84.8 | 63.7 |

T8c has no right answer. No first card passed its route's cut-off on the sample, in any arm, so T8c shows nothing here; all of POP must check it. H4 is not measured: the agent has never been run on the test sets (see H4 above). It searches with the same cosines, but its filtered searches on an index are untested.

What the runs show:

- **A7 must stay a scan.** A7 by index loses PARTS 2.2 points at any shortlist size, and a longer list does not help. An object's score mixes both models, so an answer far down A7's list still needs its cosine. Words need A7 over every image too, with filters, so an A7 index would change more code for 1.7–3.3 GB.
- **Crops need a wider search, not more bytes.** Reading a 32nd of the lists loses T3's crop gain (85.9); reading an eighth equals the exact pick to one query on PARTS, T2 and T3. Over all 19.4M crops, an eighth of the lists keeps an answer's crop in 98.6% of 432 queries, at 9 ms a query on the Mac. Plain recall of the exact pick stops near 70%, but the crops it misses do not change the ranking.
- **PQ16 keeps crops nearly as well** (77.2 on PARTS, 72.3 on T2 at a 32nd of the lists) for 0.47 GB against 0.78 GB; it was not tried at an eighth. PQ32 stays: the gap is 0.6 GB at 39M.
- **A3's short lists cost T2 under a point.** MegaLoc spreads its detail over many axes, as "Storage for all of POP" found.
- **Rescoring 1,000 crops instead of 5,000** moves hit@10 by about a point at most, T2b hit@1 by 0.6. 10,000 gain nothing.
- **Whole crops at 4 bits lose nothing** (PARTS 76.1, T2 72.3, T3 87.9 against 76.1, 71.9, 86.9 in the same arm). 2 bits fail (PARTS 68.3: crops lose their effect). 1 bit holds hit@10 but PARTS hit@1 falls 4.4 points.
- **Neither model can go.** A7 alone: T2 49.0, T5 45.9. MegaLoc alone: T1 44.2, T2b 92.4, and a search needs A7 to route and for words. MegaLoc can be skipped on a photo routed to A7 alone, which saves time, not memory.

FAISS: MIT licence (`faiss-cpu` 1.15.1), fine beside this repository's Licence Ouverte. `IO_FLAG_MMAP` loaded the crop index in 0.2 s.

Build (measured on the Mac, 6 threads, peak 2.4 GB): IVF8192,PQ32 over 19.4M crops, 35 s of training on 262,144 rows and 260 s of adding, 0.78 GB. An estimate for 34.6M at 16,384 lists: 15 minutes, on any CPU machine, no GPU.

Memory, GB. Sizes of indexes and vectors follow from measured bytes per row; site tables are traced Python allocations on 200,000 rows, scaled up, plus 20%, and doubled for 4.4M (less if the new links join existing records); models are estimates from their weights. All of this is an estimate until a real machine runs it:

| Item | 2.26M, 19.4M | 4.4M, 39M |
|---|---|---|
| Catalog, BM25, filters | 5.5 | 10.7 |
| EmbeddingGemma 2, float32 (744M numbers) | 3.0 | 3.0 |
| MegaLoc, float32 (229M numbers) | 0.9 | 0.9 |
| Outline detector (Grounding DINO tiny) | 0.7 | 0.7 |
| PyTorch and working memory of the models | 1.5 | 1.5 |
| A7 in int8 | 1.7 | 3.4 |
| A3 index, 162 bytes a row | 0.4 | 0.7 |
| Crop index, 40 bytes a row | 0.8 | 1.6 |
| Scales and tables | 0.1 | 0.2 |
| Searches under way | 1.0 | 1.5 |
| **Total** | **15** | **24** |

The site tables, not the vectors, are the largest item. 16 GB leaves nothing at today's size and cannot hold 4.4M, so the machine is 32 GB. Moving the catalog to disk would be needed for 16 GB, and saves €0.08 an hour.

A photo search on 8 CPUs at 4.4M, an estimate: models 4.5–6 s (the whole search took 3.9–4.1 s on 12 CPUs, gallery scans included), A7 scan 1.6 s (the CPU picked 2.5 GB of int8 crops in 1.2 s), index searches under 0.2 s, 22,000 whole vectors read from disk 2–3 s (20,000 took 1.2–2.1 s on 5,000 IOPS), ranking 0.5 s. About 10 s. At today's size, 6–7 s. Searches at once will queue: not measured.

Disk and money. Whole crops in int8 take 330 GB at 39M (€31 a month on block storage); in 4 bits, 165 GB (€16). So the 200 GB volume holds them, and the disks stay as today: €28.47 a month, €32.12 with the address. The bucket alone would cost €5 a month, but from the Mac 1,000 reads took 3–32 s and 5,000 took 65 s, with no steady rate; from inside Paris is not measured, so the block volume stays. The machine: €0.29 an hour, €212 a month always on, €51 at 8 hours on 22 days. Against €0.79 for an L4.

Embedding on a CPU was not measured: the short run planned for it was dropped, since the estimate below settles the choice. An L4 costs €1.15 per million crops at 190 a second (€1.21 in the real run). A POP2-8C-32G would need 70 crops a second to match. From the 3.9 s search above, expect 2–4 a second, or €20–40 per million: an estimate, 15–35 times the L4. At that rate the 19.6M new crops cost over €400, so crops stay on a GPU and only the search moves to the CPU.

What a real machine must prove (POP2-8C-32G, about 2 hours, €0.60): memory after load and at peak, photo search time alone and at four at once, disk reads, and that FAISS and PyTorch run side by side. `uv run miroir scw crop-measure --index <bundle>-cpu --cpu` measures these. T8c and the card levels on all of POP stay to do.

Decision (2026-11-05): GPU to embed, CPU to serve. A bundle stays as it is, and `uv run miroir scw cpu-forms --index <bundle>` builds `<bundle>-cpu` beside it on a CPU machine (`miroir.index.cpu_forms`): lists sized for about 34.6M crops give 16,384 lists, reading 2,048 per search. The site reads the form from the bundle (`form.json`), so old bundles are served as before.

## T1 prints read by the hosted model (2026-11-05)

Question: without a GPU, Qwen3-VL cannot read a print's caption in time. Does Mistral Large 4 read it as well? `uv run miroir eval caption-hosted`; scores and every caption in `eval/results/R3/T1archive-hosted-mistral-large-4.json`.

Method. 20 T1 tune prints of publishable records, seeded, on `full-f2`, where captions were last measured, with the same prompt. Cached photos and cosines, through the site's `Engine.search`. No model here embeds words, so caption words count by BM25 alone in every arm (88.4 hit@10 against 89.1 with the text vector, results above). The model read each print twice: the whole photo, and the card with the print painted over.

| Reader, 20 prints | Hit@10 |
|---|---|
| No caption | 40.0 |
| Qwen3-VL 4B, cached | 90.0 |
| Mistral Large 4, whole photo | 90.0 |
| Mistral Large 4, card alone | 90.0 |

All tune prints with stored photos, same scoring: no caption 45.7, Qwen3-VL 4B 89.9. So the sample sits near the whole set, and BM25 alone repeats the 89 figure.

20 prints show the reader is not worse by much, no more: all three read 18 of 20 right, and a print is 5 points. The card alone keeps the print on the machine, so the site sends that; 4 of its 20 captions came shorter (often the commune alone), and none lost its answer here.

Time and cost, on Mistral's API, per print. Card alone: median 8.0 s, 90th percentile 12.0 s, slowest 36.6 s, $0.0044 (whole photo: 7.2, 14.1 and 14.4 s, $0.0046). A search waits 20 s at most and then goes on without the caption, which 1 print of 20 would have done. The wait holds no one else: the caption is read beside the search thread (`miroir.web.serial_search`). All told $0.22, with $0.04 lost to OpenRouter: there the same model spent its 3,000 tokens thinking and answered nothing on 3 prints of 4, in about 30 s. So captions go to Mistral's own API first, unlike the agentic search.

Not measured: T1 with a caption over all of POP. The 89 figure is `full-f2` (147,000 images), and the 59.4 without a caption is `pop-all`, so "89 to 59" compared two galleries. On `full-f2`, the loss without a caption is 89 to 46.

## Summary of all runs

<!-- summary:start (generated by `miroir eval summary`; do not edit) -->
Each cell: value in %, then the 95% bootstrap interval (1,000 resamples; over queries, or over the buildings, objects and room photos a result file names for its queries).

| Round | Set | Half | Gallery | Run | Model | Px | Pooling | Queries | Hit@1 | Hit@5 | Hit@10 | mAP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | amstertime-all | all | amstertime | A-dinov3-vit7b16-224 | facebook/dinov3-vit7b16-pretrain-lvd1689m | 224 | cls | 2,462 | 47.1 [45.1, 49.1] | 73.6 [71.9, 75.4] | 81.1 [79.5, 82.5] | 59.0 [57.4, 60.6] |
| R0 | amstertime-all | all | amstertime | A-dinov2-giant-224 | facebook/dinov2-giant | 224 | cls | 2,462 | 36.6 [34.7, 38.4] | 58.0 [56.2, 59.9] | 65.6 [63.9, 67.4] | 46.7 [45.0, 48.4] |
| R0 | amstertime-new | all | amstertime | A-dinov3-vit7b16-224 | facebook/dinov3-vit7b16-pretrain-lvd1689m | 224 | cls | 1,231 | 44.8 [42.0, 47.7] | 72.2 [69.6, 74.8] | 80.0 [77.6, 82.3] | 57.1 [54.7, 59.3] |
| R0 | amstertime-new | all | amstertime | A-dinov2-giant-224 | facebook/dinov2-giant | 224 | cls | 1,231 | 32.7 [30.0, 35.4] | 53.9 [51.0, 56.8] | 61.3 [58.5, 64.0] | 42.7 [40.2, 45.1] |
| R0 | amstertime-old | all | amstertime | A-dinov3-vit7b16-224 | facebook/dinov3-vit7b16-pretrain-lvd1689m | 224 | cls | 1,231 | 49.3 [46.3, 52.2] | 75.1 [72.5, 77.5] | 82.1 [79.9, 84.2] | 61.0 [58.5, 63.4] |
| R0 | amstertime-old | all | amstertime | A-dinov2-giant-224 | facebook/dinov2-giant | 224 | cls | 1,231 | 40.4 [37.6, 43.1] | 62.1 [59.5, 64.8] | 70.0 [67.6, 72.5] | 50.7 [48.4, 53.3] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A7-embeddinggemma-2-512 | google/embeddinggemma-2 | 512 | head | 138 | 36.2 [29.0, 44.2] | 49.3 [42.0, 57.2] | 50.0 [42.8, 58.0] | 42.2 [35.4, 49.5] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A9 | google/gemini-embedding-2 | 512 | api | 138 | 33.3 [26.1, 40.6] | 45.7 [37.7, 53.6] | 51.4 [44.2, 59.4] | 38.9 [32.1, 46.0] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A10a | voyageai/voyage-multimodal-3.5 | 512 | api | 138 | 29.7 [22.5, 37.7] | 35.5 [28.3, 43.5] | 40.6 [33.3, 49.3] | 33.6 [26.8, 41.4] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A4-siglip2-so400m-384 | google/siglip2-so400m-patch14-384 | 384 | head | 138 | 23.2 [16.7, 30.4] | 34.1 [26.8, 42.0] | 37.0 [29.0, 44.9] | 28.4 [22.3, 35.0] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A8-qwen3-vl-embedding-2b-512 | Qwen/Qwen3-VL-Embedding-2B | 512 | head | 138 | 24.6 [18.1, 31.9] | 29.7 [23.2, 37.0] | 31.9 [24.6, 39.1] | 27.7 [21.1, 34.9] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 138 | 23.2 [15.9, 29.7] | 31.2 [23.2, 39.1] | 36.2 [29.0, 44.2] | 27.6 [21.1, 34.5] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 138 | 24.6 [18.1, 31.9] | 30.4 [23.2, 37.7] | 33.3 [25.4, 40.6] | 27.6 [20.8, 34.6] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A5-pe-core-l-336 | timm/PE-Core-L-14-336 | 336 | head | 138 | 23.2 [16.7, 29.7] | 32.6 [25.4, 40.6] | 35.5 [28.3, 43.5] | 27.1 [20.8, 33.9] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 138 | 22.5 [15.9, 29.7] | 31.2 [23.2, 38.4] | 33.3 [26.1, 40.6] | 26.5 [20.0, 33.5] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 138 | 21.0 [14.5, 28.3] | 29.7 [22.5, 37.0] | 34.1 [26.8, 41.3] | 25.2 [18.8, 31.8] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 138 | 20.3 [13.8, 27.5] | 27.5 [20.3, 34.8] | 29.0 [21.7, 36.2] | 24.2 [17.5, 31.3] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 138 | 20.3 [14.5, 26.8] | 26.8 [19.6, 34.8] | 29.7 [22.5, 37.0] | 24.0 [18.1, 30.8] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322 | gmberton/MegaLoc | 322 | salad | 138 | 20.3 [14.5, 26.8] | 26.1 [18.8, 33.3] | 29.7 [22.5, 37.0] | 23.3 [17.3, 30.0] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-cls | facebook/dinov2-giant | 224 | cls | 138 | 15.2 [9.4, 21.0] | 24.6 [18.1, 31.9] | 29.7 [22.5, 37.0] | 20.0 [14.6, 25.8] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 138 | 15.2 [9.4, 21.7] | 23.9 [17.4, 31.2] | 26.8 [19.6, 34.1] | 19.8 [14.2, 25.8] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-cls | facebook/dinov2-large | 224 | cls | 138 | 14.5 [8.7, 20.3] | 21.0 [14.5, 28.3] | 25.4 [18.1, 32.6] | 18.0 [12.5, 23.7] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-cls | facebook/dinov2-giant | 224 | cls | 138 | 13.0 [8.0, 18.8] | 22.5 [15.9, 29.7] | 24.6 [17.4, 31.9] | 17.8 [12.5, 23.4] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 138 | 13.0 [8.0, 18.8] | 21.0 [15.2, 27.5] | 26.1 [18.8, 32.6] | 17.1 [12.4, 22.5] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-gem | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | gem | 138 | 13.8 [8.7, 19.6] | 18.1 [12.3, 24.6] | 26.8 [19.6, 34.1] | 16.8 [11.8, 22.5] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 138 | 12.3 [7.2, 18.1] | 18.1 [12.3, 24.6] | 21.7 [15.2, 28.3] | 15.1 [10.2, 21.0] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 138 | 11.6 [6.5, 16.7] | 16.7 [10.9, 23.2] | 21.7 [15.2, 29.0] | 14.4 [9.8, 19.7] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-gem | facebook/dinov2-giant | 224 | gem | 138 | 10.9 [5.8, 15.9] | 14.5 [9.4, 20.3] | 18.1 [12.3, 25.4] | 13.4 [8.6, 18.4] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-gem | facebook/dinov2-large | 224 | gem | 138 | 7.2 [3.6, 12.3] | 15.2 [9.4, 21.0] | 19.6 [13.8, 26.1] | 11.5 [7.4, 16.1] |
| R1 | T1 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-gem | facebook/dinov2-giant | 224 | gem | 138 | 7.2 [3.6, 11.6] | 13.8 [8.0, 19.6] | 19.6 [13.8, 26.1] | 11.4 [7.4, 16.2] |
| R1 | T2 | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-v2 | gmberton/MegaLoc | 322 | salad | 516 | 23.8 [20.5, 27.7] | 28.9 [25.4, 32.9] | 31.0 [27.3, 35.1] | 26.6 [23.2, 30.3] |
| R1 | T2 | tune | screening-v2-publishable-fetched | A-A9-v2 | google/gemini-embedding-2 | 512 | api | 516 | 10.3 [7.9, 13.0] | 21.7 [18.4, 25.2] | 24.8 [21.3, 28.7] | 16.1 [13.6, 18.9] |
| R1 | T2 | tune | screening-v2-publishable-fetched | A-A7-embeddinggemma-2-512-v2 | google/embeddinggemma-2 | 512 | head | 516 | 9.1 [6.8, 11.8] | 18.2 [15.1, 21.7] | 21.9 [18.4, 25.6] | 13.6 [11.3, 16.4] |
| R1 | T2 | tune | screening-v2-publishable-fetched | A-A5-pe-core-l-336-v2 | timm/PE-Core-L-14-336 | 336 | head | 516 | 6.6 [4.5, 8.7] | 15.5 [12.4, 18.6] | 19.4 [16.1, 23.1] | 11.2 [9.0, 13.6] |
| R1 | T2 | tune | screening-v2-publishable-fetched | A-A4-siglip2-so400m-384-v2 | google/siglip2-so400m-patch14-384 | 384 | head | 516 | 1.6 [0.6, 2.7] | 6.0 [4.1, 8.1] | 9.1 [6.8, 11.6] | 4.2 [2.9, 5.4] |
| R1 | T2b | tune | screening-v2-publishable-fetched | A-A9-v2 | google/gemini-embedding-2 | 512 | api | 122 | 87.7 [82.0, 93.4] | 95.9 [91.8, 99.2] | 97.5 [94.3, 100.0] | 91.1 [86.7, 95.5] |
| R1 | T2b | tune | screening-v2-publishable-fetched | A-A7-embeddinggemma-2-512-v2 | google/embeddinggemma-2 | 512 | head | 122 | 86.1 [79.5, 91.8] | 92.6 [87.7, 96.7] | 97.5 [94.3, 100.0] | 89.5 [84.7, 94.1] |
| R1 | T2b | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-v2 | gmberton/MegaLoc | 322 | salad | 122 | 82.8 [75.4, 89.3] | 92.6 [87.7, 96.7] | 92.6 [87.7, 96.7] | 87.2 [81.9, 92.3] |
| R1 | T2b | tune | screening-v2-publishable-fetched | A-A5-pe-core-l-336-v2 | timm/PE-Core-L-14-336 | 336 | head | 122 | 79.5 [72.1, 86.9] | 89.3 [83.6, 94.3] | 94.3 [89.3, 97.5] | 84.4 [78.3, 90.0] |
| R1 | T2b | tune | screening-v2-publishable-fetched | A-A4-siglip2-so400m-384-v2 | google/siglip2-so400m-patch14-384 | 384 | head | 122 | 76.2 [68.9, 83.6] | 91.0 [85.2, 95.1] | 95.1 [91.0, 98.4] | 83.0 [77.2, 88.5] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322 | gmberton/MegaLoc | 322 | salad | 99 | 55.6 [46.5, 65.7] | 83.8 [76.7, 90.9] | 85.9 [78.8, 91.9] | 67.5 [59.8, 75.6] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A7-embeddinggemma-2-512 | google/embeddinggemma-2 | 512 | head | 99 | 56.6 [47.4, 66.7] | 78.8 [70.7, 86.9] | 84.8 [77.8, 91.9] | 66.8 [59.0, 75.1] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A9 | google/gemini-embedding-2 | 512 | api | 99 | 54.5 [44.4, 64.6] | 77.8 [69.7, 85.9] | 83.8 [75.8, 90.9] | 65.2 [57.4, 73.6] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A4-siglip2-so400m-384 | google/siglip2-so400m-patch14-384 | 384 | head | 99 | 49.5 [39.4, 59.6] | 73.7 [64.6, 81.8] | 80.8 [72.7, 87.9] | 60.2 [52.2, 68.2] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A5-pe-core-l-336 | timm/PE-Core-L-14-336 | 336 | head | 99 | 45.5 [35.4, 54.6] | 68.7 [59.6, 76.8] | 79.8 [70.7, 87.9] | 55.7 [47.6, 63.9] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A8-qwen3-vl-embedding-2b-512 | Qwen/Qwen3-VL-Embedding-2B | 512 | head | 99 | 39.4 [30.3, 49.5] | 65.7 [56.6, 74.7] | 75.8 [67.7, 83.8] | 50.5 [42.9, 59.0] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-gem | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | gem | 99 | 35.4 [26.3, 45.5] | 63.6 [53.5, 72.7] | 70.7 [61.6, 79.8] | 48.5 [40.2, 57.3] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 99 | 37.4 [27.3, 47.5] | 55.6 [46.5, 65.7] | 62.6 [53.5, 71.7] | 46.5 [38.2, 55.2] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 99 | 34.3 [24.2, 43.4] | 56.6 [47.5, 66.7] | 61.6 [52.5, 70.7] | 44.5 [36.1, 52.9] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 99 | 31.3 [22.2, 40.4] | 53.5 [43.4, 63.6] | 65.7 [56.6, 74.7] | 43.1 [35.1, 51.2] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 99 | 32.3 [23.2, 41.4] | 50.5 [40.4, 59.6] | 59.6 [49.5, 68.7] | 42.1 [33.5, 50.5] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 99 | 30.3 [21.2, 39.4] | 51.5 [42.4, 61.6] | 60.6 [51.5, 69.7] | 41.3 [33.5, 49.4] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 99 | 30.3 [21.2, 39.4] | 51.5 [41.4, 60.6] | 55.6 [45.5, 64.6] | 40.7 [32.5, 49.1] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 99 | 30.3 [21.2, 38.4] | 50.5 [40.4, 59.6] | 60.6 [51.5, 69.7] | 40.6 [32.5, 48.4] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-gem | facebook/dinov2-giant | 224 | gem | 99 | 30.3 [21.2, 39.4] | 50.5 [41.4, 60.6] | 57.6 [48.5, 67.7] | 40.5 [32.7, 48.7] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 99 | 30.3 [21.2, 39.4] | 48.5 [39.4, 57.6] | 59.6 [50.5, 68.7] | 40.5 [32.1, 48.4] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-cls | facebook/dinov2-large | 224 | cls | 99 | 33.3 [24.2, 42.4] | 46.5 [36.4, 55.6] | 50.5 [40.4, 59.6] | 40.3 [31.4, 49.0] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 99 | 28.3 [19.2, 37.4] | 53.5 [44.4, 63.6] | 64.6 [55.6, 73.7] | 40.3 [32.7, 49.0] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A10a | voyageai/voyage-multimodal-3.5 | 512 | api | 99 | 28.3 [20.2, 37.4] | 54.5 [45.5, 64.6] | 64.6 [55.6, 74.7] | 40.2 [32.7, 48.5] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-cls | facebook/dinov2-giant | 224 | cls | 99 | 31.3 [23.2, 41.4] | 49.5 [40.4, 58.6] | 52.5 [43.4, 61.6] | 39.9 [31.8, 48.7] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 99 | 26.3 [17.2, 35.4] | 54.5 [44.4, 63.6] | 59.6 [49.5, 69.7] | 39.6 [31.8, 47.5] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-gem | facebook/dinov2-giant | 224 | gem | 99 | 27.3 [19.2, 36.4] | 51.5 [41.4, 61.6] | 56.6 [46.5, 65.7] | 38.5 [30.6, 47.1] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-gem | facebook/dinov2-large | 224 | gem | 99 | 29.3 [20.2, 38.4] | 46.5 [37.4, 55.6] | 54.5 [45.5, 64.6] | 37.4 [29.4, 46.0] |
| R1 | T3 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-cls | facebook/dinov2-giant | 224 | cls | 99 | 27.3 [19.2, 36.4] | 48.5 [39.4, 58.6] | 53.5 [44.4, 62.6] | 37.1 [29.4, 45.2] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322 | gmberton/MegaLoc | 322 | salad | 443 | 39.5 [35.0, 44.0] | 53.7 [49.0, 58.2] | 62.5 [58.5, 67.0] | 46.7 [42.5, 50.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-gem | facebook/dinov2-giant | 224 | gem | 443 | 34.1 [29.8, 38.4] | 49.0 [44.0, 54.0] | 58.2 [54.0, 63.0] | 42.0 [38.0, 46.0] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A9 | google/gemini-embedding-2 | 512 | api | 443 | 34.8 [30.5, 39.1] | 47.0 [42.2, 51.2] | 51.2 [46.3, 55.5] | 41.0 [36.9, 45.1] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-gem | facebook/dinov2-giant | 224 | gem | 443 | 32.3 [28.0, 36.6] | 45.4 [40.6, 50.1] | 51.0 [46.0, 55.8] | 39.1 [34.8, 43.2] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A7-embeddinggemma-2-512 | google/embeddinggemma-2 | 512 | head | 443 | 33.4 [29.1, 37.7] | 43.3 [38.6, 48.1] | 48.1 [43.3, 52.6] | 38.7 [34.7, 42.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 443 | 31.4 [26.9, 35.7] | 42.9 [37.9, 47.6] | 51.2 [46.5, 56.0] | 37.8 [33.6, 41.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A5-pe-core-l-336 | timm/PE-Core-L-14-336 | 336 | head | 443 | 30.7 [26.4, 34.8] | 44.2 [39.1, 49.0] | 49.7 [44.9, 54.2] | 37.5 [33.2, 41.3] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-gem | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | gem | 443 | 29.8 [25.5, 34.3] | 44.5 [40.0, 49.2] | 51.2 [46.5, 55.8] | 37.0 [33.1, 41.0] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A10a | voyageai/voyage-multimodal-3.5 | 512 | api | 443 | 32.1 [27.5, 36.6] | 40.6 [35.9, 45.1] | 43.6 [38.8, 48.1] | 36.5 [32.3, 40.7] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A4-siglip2-so400m-384 | google/siglip2-so400m-patch14-384 | 384 | head | 443 | 29.3 [25.3, 33.6] | 41.5 [36.8, 45.8] | 47.6 [42.9, 52.1] | 35.5 [31.5, 39.6] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 443 | 30.9 [26.2, 35.2] | 39.5 [34.5, 44.2] | 42.9 [37.9, 47.4] | 34.9 [30.5, 39.2] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-7b-256-nocrop-cls | facebook/dinov3-vit7b16-pretrain-lvd1689m | 256 | cls | 443 | 30.7 [26.4, 35.0] | 39.1 [34.3, 43.8] | 42.4 [37.7, 47.0] | 34.9 [30.6, 39.2] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 443 | 31.2 [26.9, 35.4] | 38.8 [33.9, 43.6] | 41.1 [36.1, 45.6] | 34.8 [30.5, 39.1] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-gem | facebook/dinov2-large | 224 | gem | 443 | 28.9 [24.8, 33.2] | 40.4 [35.7, 44.9] | 43.8 [39.1, 48.5] | 34.6 [30.7, 38.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-gem | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | gem | 443 | 27.8 [23.9, 31.8] | 41.5 [36.8, 46.3] | 46.3 [41.5, 51.0] | 34.1 [30.2, 38.1] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 443 | 29.8 [25.5, 34.1] | 38.6 [33.9, 43.1] | 42.7 [38.1, 47.0] | 33.7 [29.6, 37.9] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 443 | 27.3 [23.0, 31.8] | 40.2 [35.2, 44.7] | 45.4 [40.4, 49.9] | 33.7 [29.6, 37.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-gem | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | gem | 443 | 27.8 [23.9, 32.1] | 39.5 [34.8, 44.0] | 44.0 [39.3, 49.0] | 33.6 [29.7, 37.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-hplus-256-nocrop-cls | facebook/dinov3-vith16plus-pretrain-lvd1689m | 256 | cls | 443 | 29.1 [24.8, 33.6] | 38.6 [33.6, 43.3] | 41.5 [37.0, 46.5] | 33.5 [29.2, 37.8] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A2-dinov3-l-256-nocrop-cls | facebook/dinov3-vitl16-pretrain-lvd1689m | 256 | cls | 443 | 29.1 [24.8, 33.4] | 37.9 [33.4, 42.4] | 40.9 [36.1, 45.6] | 33.5 [29.4, 37.5] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-l-224-cls | facebook/dinov2-large | 224 | cls | 443 | 29.6 [25.3, 33.6] | 36.3 [31.6, 40.9] | 39.5 [34.8, 44.2] | 33.1 [28.8, 37.0] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A8-qwen3-vl-embedding-2b-512 | Qwen/Qwen3-VL-Embedding-2B | 512 | head | 443 | 26.4 [22.3, 30.5] | 37.7 [33.0, 42.2] | 42.0 [37.2, 46.5] | 32.4 [28.4, 36.5] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-nocrop-cls | facebook/dinov2-giant | 224 | cls | 443 | 28.2 [23.9, 32.5] | 35.4 [31.2, 40.2] | 39.5 [34.8, 44.2] | 32.3 [28.2, 36.6] |
| R1 | T5 | tune | screening-20k-publishable-fetched | A-A1-dinov2-g-224-cls | facebook/dinov2-giant | 224 | cls | 443 | 27.8 [23.5, 31.8] | 36.1 [31.8, 40.6] | 39.7 [34.8, 44.7] | 31.9 [27.8, 35.9] |
| R2 | T1 | tune | full-fetched | H-known-commune-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 59.4 [51.4, 67.4] | 76.1 [69.6, 82.6] | 82.6 [76.8, 88.4] | 67.4 [60.8, 73.8] |
| R2 | T1 | tune | full-fetched | H-known-departement-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 39.9 [31.9, 47.8] | 60.9 [53.6, 68.8] | 65.9 [58.7, 73.2] | 48.7 [42.0, 55.7] |
| R2 | T1 | tune | full-fetched | H-known-museum-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 34.1 [26.8, 41.3] | 42.0 [34.1, 50.0] | 45.7 [38.4, 54.3] | 37.6 [30.4, 45.0] |
| R2 | T1 | tune | full-fetched | H-known-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 34.1 [26.8, 41.3] | 42.0 [34.1, 50.0] | 45.7 [38.4, 54.3] | 37.6 [30.4, 45.0] |
| R2 | T1 | tune | screening-20k-publishable-fetched | H-H1-gemini-3.5-flash-lite | google/gemini-3.5-flash-lite | 512 | bm25 | 138 | 86.2 [80.4, 92.0] | 96.4 [93.5, 99.3] | 97.1 [94.2, 99.3] | 90.9 [87.0, 94.8] |
| R2 | T1 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-gemini-3.5-flash-lite | google/embeddinggemma-2 + google/gemini-3.5-flash-lite | 512 | fusion | 138 | 75.4 [68.1, 82.6] | 89.1 [84.1, 94.2] | 89.1 [84.1, 94.2] | 81.0 [75.3, 86.5] |
| R2 | T1 | tune | screening-20k-publishable-fetched | H-H1-qwen3-vl-30b-a3b | qwen/qwen3-vl-30b-a3b-instruct | 512 | bm25 | 138 | 65.2 [57.2, 73.2] | 82.6 [76.1, 88.4] | 87.0 [81.2, 92.0] | 72.7 [66.2, 79.1] |
| R2 | T1 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-qwen3-vl-30b-a3b | google/embeddinggemma-2 + qwen/qwen3-vl-30b-a3b-instruct | 512 | fusion | 138 | 65.2 [57.2, 73.2] | 76.1 [68.8, 83.3] | 79.7 [73.2, 86.2] | 70.7 [63.7, 77.7] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 38.4 [31.2, 46.4] | 48.6 [41.3, 56.5] | 51.4 [44.2, 59.4] | 43.4 [36.3, 50.9] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3-guessA7A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 38.4 [31.2, 46.4] | 48.6 [41.3, 56.5] | 51.4 [44.2, 59.4] | 43.1 [35.9, 50.7] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G4-switch-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 38.4 [31.2, 46.4] | 47.1 [39.9, 55.1] | 52.2 [44.9, 60.1] | 42.8 [35.8, 50.4] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G1-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 138 | 36.2 [29.0, 44.2] | 47.1 [39.9, 55.8] | 51.4 [44.2, 59.4] | 41.3 [34.5, 48.7] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-A7-alpha3 | google/embeddinggemma-2 | 512 | head | 138 | 35.5 [27.5, 42.8] | 44.2 [37.0, 52.2] | 45.7 [38.4, 53.6] | 39.8 [32.6, 47.3] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G1-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 138 | 35.5 [28.3, 43.5] | 42.8 [35.5, 50.7] | 47.8 [40.6, 55.8] | 39.8 [32.8, 47.5] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-A7 | google/embeddinggemma-2 | 512 | head | 138 | 34.1 [26.1, 41.3] | 44.2 [37.0, 52.2] | 44.9 [37.7, 52.9] | 38.9 [31.8, 46.5] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3-alpha3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 35.5 [27.5, 43.5] | 41.3 [33.3, 49.3] | 44.2 [37.0, 52.2] | 38.6 [31.0, 46.1] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 34.8 [26.8, 42.0] | 40.6 [32.6, 49.3] | 43.5 [36.2, 51.4] | 37.8 [30.6, 45.3] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 32.6 [25.4, 40.6] | 40.6 [33.3, 48.6] | 45.7 [38.4, 54.3] | 37.6 [30.4, 45.0] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G2-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 138 | 29.7 [22.5, 37.0] | 42.0 [34.8, 50.0] | 46.4 [39.1, 55.1] | 36.0 [29.4, 43.1] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G2-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 138 | 29.7 [22.5, 37.7] | 37.0 [29.7, 44.2] | 44.9 [37.7, 52.9] | 34.2 [27.4, 41.7] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G1-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 138 | 29.7 [22.5, 37.7] | 37.0 [29.7, 44.9] | 41.3 [33.3, 49.3] | 33.8 [27.2, 41.4] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G2-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 138 | 29.0 [22.5, 36.2] | 36.2 [29.0, 44.2] | 42.0 [34.8, 50.0] | 33.5 [26.8, 40.8] |
| R2 | T1 | tune | screening-20k-publishable-fetched | G-G2-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 28.3 [21.0, 35.5] | 34.8 [27.5, 42.8] | 44.2 [36.9, 52.2] | 33.3 [26.6, 40.1] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-mix | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 138 | 25.4 [18.8, 32.6] | 37.7 [30.4, 45.7] | 46.4 [38.4, 53.6] | 32.1 [25.6, 39.0] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-inliers | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 138 | 23.2 [16.7, 30.4] | 34.1 [26.8, 42.0] | 44.9 [37.0, 52.9] | 29.6 [23.6, 36.2] |
| R2 | T1 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca1024 | gmberton/MegaLoc | 322 | salad | 138 | 21.0 [15.2, 27.5] | 27.5 [20.3, 35.5] | 31.2 [23.2, 38.4] | 24.7 [18.7, 31.2] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-mix | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 138 | 21.0 [14.5, 27.5] | 26.8 [20.3, 34.8] | 29.7 [22.5, 37.7] | 24.3 [18.1, 30.7] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-inliers | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 138 | 20.3 [13.8, 26.8] | 26.1 [19.6, 33.3] | 29.0 [22.5, 37.0] | 23.7 [17.4, 30.1] |
| R2 | T1 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-dims8448 | gmberton/MegaLoc | 322 | salad | 138 | 20.3 [14.5, 26.8] | 26.1 [18.8, 33.3] | 29.7 [22.5, 37.0] | 23.3 [17.3, 30.0] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-A3-alpha3 | gmberton/MegaLoc | 322 | salad | 138 | 20.3 [14.5, 26.8] | 23.9 [17.4, 31.2] | 27.5 [20.3, 34.8] | 22.7 [16.7, 29.3] |
| R2 | T1 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca512 | gmberton/MegaLoc | 322 | salad | 138 | 17.4 [11.6, 23.9] | 27.5 [21.0, 35.5] | 30.4 [23.2, 38.4] | 22.3 [16.4, 28.6] |
| R2 | T1 | tune | screening-20k-publishable-fetched | E-E5-A3 | gmberton/MegaLoc | 322 | salad | 138 | 15.2 [9.4, 21.0] | 23.9 [17.4, 31.2] | 25.4 [18.1, 32.6] | 19.5 [14.0, 25.4] |
| R2 | T1 | tune | screening-v2-publishable-fetched | G-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 37.0 [29.0, 44.9] | 47.8 [40.6, 55.8] | 50.7 [43.5, 58.7] | 42.6 [35.7, 49.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-F1-query-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 36.2 [29.0, 44.2] | 47.1 [39.9, 55.1] | 50.0 [42.8, 58.0] | 41.9 [35.0, 49.1] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-base-A7-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 36.2 [29.0, 44.2] | 47.1 [39.9, 55.1] | 50.0 [42.8, 58.0] | 41.9 [35.0, 49.1] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-F1-both-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 36.2 [29.0, 44.2] | 47.1 [39.9, 55.1] | 49.3 [42.0, 57.2] | 41.8 [35.0, 49.1] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-F1-query-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 20.3 [14.5, 26.8] | 25.4 [18.1, 32.6] | 28.3 [21.0, 35.5] | 22.9 [16.9, 29.5] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-base-A3-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 20.3 [14.5, 26.8] | 25.4 [18.1, 32.6] | 28.3 [21.0, 35.5] | 22.9 [16.9, 29.5] |
| R2 | T1 | tune | screening-v2-publishable-fetched | F-F1-both-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 20.3 [14.5, 26.8] | 25.4 [18.1, 32.6] | 28.3 [21.0, 35.5] | 22.9 [16.9, 29.5] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | H-known-commune | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 83.3 [76.8, 89.1] | 93.5 [89.1, 97.1] | 95.7 [92.0, 98.6] | 87.6 [82.7, 91.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | H-known-departement | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 52.9 [44.9, 61.6] | 73.9 [66.7, 80.4] | 85.5 [79.7, 90.6] | 63.3 [56.9, 70.0] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 37.0 [29.0, 44.9] | 47.8 [40.6, 55.8] | 50.7 [43.5, 58.7] | 42.6 [35.7, 49.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3-fixed | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 37.0 [29.0, 44.9] | 47.8 [40.6, 55.8] | 50.7 [43.5, 58.7] | 42.6 [35.7, 49.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | H-known-museum | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 37.0 [29.0, 44.9] | 47.8 [40.6, 55.8] | 50.7 [43.5, 58.7] | 42.6 [35.7, 49.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | H-known-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 37.0 [29.0, 44.9] | 47.8 [40.6, 55.8] | 50.7 [43.5, 58.7] | 42.6 [35.7, 49.9] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | F-F2-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 36.2 [29.0, 44.2] | 47.1 [39.9, 55.1] | 50.0 [42.8, 58.0] | 41.9 [35.0, 49.1] |
| R2 | T1 | tune | screening-v2-publishable-fetched+F2 | F-F2-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 138 | 20.3 [14.5, 26.8] | 25.4 [18.1, 32.6] | 28.3 [21.0, 35.5] | 22.9 [16.9, 29.6] |
| R2 | T2 | tune | full-fetched | H-H2-soft-1-1km-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 79.6 [73.0, 85.5] | 93.4 [89.5, 96.7] | 97.4 [94.7, 99.3] | 85.5 [80.5, 89.7] |
| R2 | T2 | tune | full-fetched | H-H2-soft-1-1km-noise50m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 77.0 [71.0, 83.6] | 92.8 [88.8, 96.7] | 97.4 [94.7, 99.3] | 83.6 [78.8, 88.3] |
| R2 | T2 | tune | full-fetched | H-H2-soft-1-1km-noise300m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 68.4 [61.2, 75.0] | 82.9 [77.0, 88.8] | 90.1 [84.9, 94.7] | 75.4 [69.5, 80.8] |
| R2 | T2 | tune | full-fetched | H-H2-hard-2km-noise300m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 65.8 [57.9, 73.0] | 78.9 [72.4, 84.9] | 82.9 [77.0, 88.2] | 72.0 [65.4, 78.1] |
| R2 | T2 | tune | full-fetched | H-H2-hard-2km-noise50m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 65.1 [57.9, 73.0] | 78.3 [71.7, 84.2] | 82.9 [77.0, 88.2] | 71.1 [64.6, 77.5] |
| R2 | T2 | tune | full-fetched | H-H2-hard-2km-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 63.8 [55.9, 71.1] | 78.3 [71.7, 84.2] | 82.9 [77.0, 88.2] | 70.5 [64.0, 76.9] |
| R2 | T2 | tune | full-fetched | H-known-commune-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 25.8 [22.3, 29.7] | 31.8 [27.9, 35.9] | 33.5 [29.7, 37.6] | 28.8 [25.3, 32.5] |
| R2 | T2 | tune | full-fetched | H-known-departement-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 23.4 [20.2, 27.1] | 30.4 [26.7, 34.3] | 32.2 [28.5, 36.2] | 26.9 [23.5, 30.6] |
| R2 | T2 | tune | full-fetched | H-H2-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 21.7 [15.8, 27.6] | 28.9 [22.4, 35.5] | 31.6 [24.3, 38.2] | 25.2 [19.0, 31.4] |
| R2 | T2 | tune | full-fetched | H-known-museum-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 19.2 [16.1, 23.1] | 25.4 [21.7, 29.3] | 26.7 [23.3, 30.6] | 22.1 [18.9, 25.7] |
| R2 | T2 | tune | full-fetched | H-known-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 19.2 [16.1, 23.1] | 25.4 [21.7, 29.3] | 26.7 [23.3, 30.6] | 22.1 [18.9, 25.7] |
| R2 | T2 | tune | screening-v2-publishable-fetched | G-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 24.2 [20.7, 28.1] | 29.3 [25.8, 33.3] | 32.4 [28.7, 36.4] | 27.1 [23.7, 30.8] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-F1-query-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 24.2 [20.7, 28.1] | 28.9 [25.2, 32.9] | 32.9 [29.1, 37.0] | 26.9 [23.5, 30.6] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-F1-both-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 24.0 [20.5, 27.9] | 28.7 [25.0, 32.8] | 32.4 [28.7, 36.6] | 26.7 [23.3, 30.4] |
| R2 | T2 | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-dims8448-T2 | gmberton/MegaLoc | 322 | salad | 516 | 23.8 [20.5, 27.7] | 28.9 [25.4, 32.9] | 31.0 [27.3, 35.1] | 26.6 [23.2, 30.3] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-base-A3-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 23.8 [20.5, 27.7] | 28.9 [25.4, 32.9] | 31.0 [27.3, 35.1] | 26.6 [23.2, 30.3] |
| R2 | T2 | tune | screening-v2-publishable-fetched | G-G1-A7+A3-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 20.5 [17.4, 24.4] | 26.9 [23.4, 30.8] | 31.2 [27.5, 35.5] | 24.1 [21.1, 27.8] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-base-A7-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 9.1 [6.8, 11.8] | 18.2 [15.1, 21.7] | 21.9 [18.4, 25.6] | 13.6 [11.3, 16.4] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-F1-query-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 8.7 [6.6, 11.2] | 17.6 [14.7, 21.1] | 20.5 [17.1, 24.0] | 13.1 [10.8, 15.8] |
| R2 | T2 | tune | screening-v2-publishable-fetched | F-F1-both-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 8.3 [6.2, 10.9] | 17.4 [14.5, 20.9] | 20.2 [16.7, 23.6] | 12.7 [10.4, 15.4] |
| R2 | T2 | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-pca1024-T2 | gmberton/MegaLoc | 322 | salad | 516 | 9.3 [7.0, 11.8] | 12.4 [9.7, 15.3] | 13.2 [10.3, 16.1] | 10.6 [8.2, 13.2] |
| R2 | T2 | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-pca512-T2 | gmberton/MegaLoc | 322 | salad | 516 | 4.1 [2.5, 5.6] | 7.0 [4.8, 9.1] | 7.9 [5.8, 10.3] | 5.5 [3.8, 7.2] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 87.5 [82.2, 92.1] | 98.0 [95.4, 100.0] | 100.0 [100.0, 100.0] | 91.8 [88.0, 95.1] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise50m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 84.2 [78.3, 89.5] | 96.1 [92.8, 98.7] | 99.3 [98.0, 100.0] | 89.7 [85.8, 93.2] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise300m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 80.9 [74.3, 86.8] | 94.7 [91.4, 98.0] | 96.1 [92.8, 98.7] | 86.7 [82.0, 91.0] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise300m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 77.0 [69.7, 82.9] | 92.1 [87.5, 96.1] | 94.7 [90.8, 98.0] | 84.1 [78.9, 88.5] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise50m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 76.3 [69.1, 82.9] | 92.1 [87.5, 96.1] | 94.7 [90.8, 98.0] | 83.7 [78.3, 88.3] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 75.7 [68.4, 82.2] | 92.1 [87.5, 96.1] | 94.7 [90.8, 98.0] | 83.4 [78.2, 87.9] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-known-commune | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 46.9 [42.8, 51.6] | 57.6 [53.5, 61.8] | 62.2 [58.1, 66.7] | 52.2 [48.4, 56.2] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-known-departement | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 39.9 [35.9, 44.4] | 53.5 [49.4, 57.9] | 57.6 [53.5, 61.6] | 46.2 [42.6, 50.5] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-H2-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 152 | 37.5 [29.6, 44.7] | 46.7 [38.8, 54.6] | 48.0 [39.5, 55.9] | 41.9 [34.4, 49.4] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 31.6 [28.1, 35.7] | 38.0 [34.1, 42.2] | 40.5 [36.6, 45.0] | 34.9 [31.4, 39.0] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-A3-megaloc-322-T8c | gmberton/MegaLoc | 322 | salad | 516 | 31.6 [28.1, 35.7] | 38.0 [34.1, 42.2] | 40.5 [36.6, 45.0] | 34.9 [31.4, 39.0] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 31.2 [27.7, 35.3] | 38.6 [34.7, 42.8] | 40.5 [36.6, 45.0] | 34.6 [31.2, 38.6] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-known-museum | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 31.2 [27.7, 35.3] | 38.6 [34.7, 42.8] | 40.5 [36.6, 45.0] | 34.6 [31.2, 38.6] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | H-known-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 31.2 [27.7, 35.3] | 38.6 [34.7, 42.8] | 40.5 [36.6, 45.0] | 34.6 [31.2, 38.6] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3-fixed | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 29.8 [26.4, 33.7] | 37.0 [33.1, 41.5] | 38.4 [34.7, 42.6] | 33.1 [29.6, 36.9] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 516 | 14.3 [11.4, 17.4] | 19.4 [16.1, 22.9] | 21.9 [18.4, 25.6] | 17.1 [14.2, 20.1] |
| R2 | T2 | tune | screening-v2-publishable-fetched+F2 | F-F2-A7-embeddinggemma-2-512-T8c | google/embeddinggemma-2 | 512 | head | 516 | 14.3 [11.4, 17.4] | 19.4 [16.1, 22.9] | 21.9 [18.4, 25.6] | 17.1 [14.2, 20.1] |
| R2 | T2b | tune | full-fetched | H-H2-hard-2km-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-hard-2km-noise300m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-hard-2km-noise50m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-soft-1-1km-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-soft-1-1km-noise300m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-H2-soft-1-1km-noise50m-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | full-fetched | H-known-museum-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 75.4 [68.0, 82.8] | 92.6 [87.7, 97.5] | 97.5 [94.3, 100.0] | 82.4 [76.7, 88.3] |
| R2 | T2b | tune | full-fetched | H-known-commune-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 75.4 [68.0, 82.8] | 92.6 [87.7, 97.5] | 97.5 [94.3, 100.0] | 82.4 [76.6, 88.3] |
| R2 | T2b | tune | full-fetched | H-known-departement-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 75.4 [68.0, 82.8] | 92.6 [87.7, 97.5] | 97.5 [94.3, 100.0] | 82.4 [76.6, 88.3] |
| R2 | T2b | tune | full-fetched | H-known-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 72.1 [64.7, 80.3] | 86.1 [79.5, 91.8] | 91.0 [86.0, 95.9] | 78.0 [71.3, 84.5] |
| R2 | T2b | tune | screening-v2-publishable-fetched | G-G1-A7+A3-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 90.2 [85.2, 95.9] | 95.9 [91.8, 99.2] | 98.4 [95.9, 100.0] | 92.5 [88.3, 96.8] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise300m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise50m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise300m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise50m | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 8 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-known-commune | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 90.2 [84.4, 95.9] | 99.2 [97.5, 100.0] | 100.0 [100.0, 100.0] | 94.1 [90.8, 97.5] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-known-departement | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 90.2 [84.4, 95.9] | 99.2 [97.5, 100.0] | 100.0 [100.0, 100.0] | 94.1 [90.8, 97.5] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-known-museum | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 90.2 [84.4, 95.9] | 99.2 [97.5, 100.0] | 100.0 [100.0, 100.0] | 94.1 [90.8, 97.5] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | H-known-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 122 | 86.9 [80.3, 92.6] | 92.6 [87.7, 96.7] | 94.3 [90.2, 98.4] | 89.9 [84.5, 94.5] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | F-F2-A7-embeddinggemma-2-512-T8c | google/embeddinggemma-2 | 512 | head | 122 | 86.1 [79.5, 91.8] | 92.6 [87.7, 96.7] | 97.5 [94.3, 100.0] | 89.5 [84.7, 94.1] |
| R2 | T2b | tune | screening-v2-publishable-fetched+F2 | F-F2-A3-megaloc-322-T8c | gmberton/MegaLoc | 322 | salad | 122 | 82.8 [75.4, 89.3] | 92.6 [87.7, 96.7] | 92.6 [87.7, 96.7] | 87.2 [81.9, 92.3] |
| R2 | T3 | tune | full-fetched | H-known-commune-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 83.8 [76.8, 90.9] | 86.9 [79.8, 92.9] | 67.0 [59.4, 75.1] |
| R2 | T3 | tune | full-fetched | H-known-departement-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 83.8 [76.8, 90.9] | 86.9 [79.8, 92.9] | 67.0 [59.4, 75.1] |
| R2 | T3 | tune | full-fetched | H-known-museum-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 83.8 [76.8, 90.9] | 86.9 [79.8, 92.9] | 67.0 [59.4, 75.1] |
| R2 | T3 | tune | full-fetched | H-known-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 83.8 [76.8, 90.9] | 86.9 [79.8, 92.9] | 67.0 [59.4, 75.1] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-mix | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 99 | 72.7 [63.6, 81.8] | 92.9 [87.9, 98.0] | 92.9 [87.9, 98.0] | 82.0 [75.6, 87.9] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-inliers | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 99 | 71.7 [62.6, 80.8] | 91.9 [85.9, 97.0] | 91.9 [85.9, 97.0] | 80.9 [74.1, 86.8] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-mix | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 99 | 66.7 [57.6, 75.8] | 92.9 [87.9, 97.0] | 92.9 [87.9, 97.0] | 78.7 [72.0, 84.8] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-inliers | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 99 | 67.7 [58.6, 77.8] | 90.9 [84.8, 96.0] | 90.9 [84.8, 96.0] | 78.0 [70.8, 84.6] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 60.6 [51.5, 70.7] | 83.8 [76.8, 90.9] | 89.9 [83.8, 96.0] | 71.5 [64.2, 79.3] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G1-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 99 | 59.6 [50.5, 69.7] | 81.8 [73.7, 89.9] | 88.9 [82.8, 94.9] | 70.0 [62.8, 78.1] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G1-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [46.5, 65.7] | 85.9 [78.8, 92.9] | 88.9 [81.8, 94.9] | 69.0 [62.0, 76.4] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3-alpha3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 59.6 [50.5, 69.7] | 79.8 [71.7, 87.9] | 87.9 [80.8, 93.9] | 69.0 [61.6, 77.1] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.8 [61.4, 76.7] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G4-switch-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3-guessA7A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.5 [61.2, 76.2] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-A3-alpha3 | gmberton/MegaLoc | 322 | salad | 99 | 57.6 [48.5, 67.7] | 83.8 [76.7, 90.9] | 85.9 [78.8, 91.9] | 68.4 [60.5, 76.8] |
| R2 | T3 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-dims8448 | gmberton/MegaLoc | 322 | salad | 99 | 55.6 [46.5, 65.7] | 83.8 [76.7, 90.9] | 85.9 [78.8, 91.9] | 67.5 [59.8, 75.6] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G2-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 80.8 [72.7, 88.9] | 89.9 [83.8, 96.0] | 67.2 [59.9, 75.3] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G2-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 80.8 [72.7, 88.9] | 88.9 [82.8, 94.9] | 67.1 [59.5, 75.5] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G1-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 99 | 55.6 [45.5, 65.7] | 79.8 [71.7, 87.9] | 84.8 [77.8, 91.9] | 66.6 [58.6, 74.8] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G2-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 99 | 51.5 [41.4, 61.6] | 80.8 [72.7, 87.9] | 88.9 [82.8, 94.9] | 64.1 [56.6, 72.0] |
| R2 | T3 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca1024 | gmberton/MegaLoc | 322 | salad | 99 | 52.5 [42.4, 62.6] | 80.8 [72.7, 88.9] | 85.9 [78.8, 92.9] | 64.0 [56.4, 72.1] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 50.5 [40.4, 60.6] | 82.8 [74.7, 89.9] | 84.8 [77.8, 91.9] | 63.8 [56.2, 71.5] |
| R2 | T3 | tune | screening-20k-publishable-fetched | G-G2-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 99 | 52.5 [42.4, 62.6] | 76.8 [67.7, 84.8] | 84.8 [76.8, 91.9] | 63.7 [55.8, 72.0] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-A7-alpha3 | google/embeddinggemma-2 | 512 | head | 99 | 51.5 [42.4, 61.6] | 74.7 [65.7, 83.8] | 78.8 [70.7, 86.9] | 63.1 [55.0, 71.6] |
| R2 | T3 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca512 | gmberton/MegaLoc | 322 | salad | 99 | 48.5 [39.4, 58.6] | 75.8 [66.7, 83.8] | 80.8 [72.7, 88.9] | 59.7 [51.9, 68.1] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-A7 | google/embeddinggemma-2 | 512 | head | 99 | 45.5 [35.4, 55.6] | 74.7 [65.7, 83.8] | 77.8 [69.7, 85.9] | 59.6 [51.7, 68.0] |
| R2 | T3 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-gemini-3.5-flash-lite | google/embeddinggemma-2 + google/gemini-3.5-flash-lite | 512 | fusion | 99 | 45.5 [36.4, 55.6] | 74.7 [65.7, 82.8] | 82.8 [74.7, 89.9] | 58.6 [50.9, 66.6] |
| R2 | T3 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-qwen3-vl-30b-a3b | google/embeddinggemma-2 + qwen/qwen3-vl-30b-a3b-instruct | 512 | fusion | 99 | 42.4 [33.3, 51.5] | 75.8 [67.7, 83.8] | 82.8 [74.7, 90.9] | 57.2 [49.7, 64.8] |
| R2 | T3 | tune | screening-20k-publishable-fetched | E-E5-A3 | gmberton/MegaLoc | 322 | salad | 99 | 30.3 [21.2, 40.4] | 78.8 [70.7, 86.9] | 79.8 [71.7, 87.9] | 51.3 [44.7, 59.0] |
| R2 | T3 | tune | screening-20k-publishable-fetched | H-H1-gemini-3.5-flash-lite | google/gemini-3.5-flash-lite | 512 | bm25 | 99 | 4.0 [1.0, 8.1] | 15.2 [9.1, 22.2] | 22.2 [14.1, 31.3] | 10.0 [6.2, 14.5] |
| R2 | T3 | tune | screening-20k-publishable-fetched | H-H1-qwen3-vl-30b-a3b | qwen/qwen3-vl-30b-a3b-instruct | 512 | bm25 | 99 | 1.0 [0.0, 3.0] | 5.1 [1.0, 9.1] | 9.1 [4.0, 14.1] | 4.6 [2.2, 7.5] |
| R2 | T3 | tune | screening-v2-publishable-fetched | G-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3-fixed | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | H-known-commune | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | H-known-departement | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | H-known-museum | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T3 | tune | screening-v2-publishable-fetched+F2 | H-known-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 99 | 56.6 [47.4, 66.7] | 85.9 [78.8, 91.9] | 89.9 [83.8, 96.0] | 68.7 [61.3, 76.4] |
| R2 | T5 | tune | full-fetched | H-known-departement-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.4 [22.3, 30.5] | 36.1 [31.6, 40.4] | 42.4 [37.7, 47.0] | 32.2 [28.3, 35.9] |
| R2 | T5 | tune | full-fetched | H-known-commune-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.4 [22.3, 30.5] | 36.1 [31.6, 40.4] | 42.2 [37.7, 47.0] | 32.1 [28.3, 35.9] |
| R2 | T5 | tune | full-fetched | H-known-museum-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.4 [22.3, 30.5] | 36.1 [31.6, 40.4] | 42.4 [37.7, 47.0] | 32.1 [28.3, 35.9] |
| R2 | T5 | tune | full-fetched | H-known-none-full | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.4 [22.3, 30.5] | 36.1 [31.6, 40.4] | 42.2 [37.7, 46.7] | 31.9 [28.1, 35.7] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-mix | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 443 | 44.7 [40.2, 49.2] | 56.7 [51.9, 61.2] | 63.2 [58.9, 67.5] | 51.1 [46.9, 55.4] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 40.4 [35.7, 44.7] | 53.0 [48.3, 57.3] | 61.4 [56.9, 65.9] | 47.3 [43.0, 51.2] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G4-switch-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 40.2 [35.4, 44.5] | 53.0 [48.3, 57.3] | 61.4 [56.9, 65.9] | 47.1 [42.8, 51.1] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G1-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 443 | 40.2 [35.7, 44.7] | 54.4 [49.9, 58.9] | 60.5 [56.0, 64.8] | 47.1 [42.9, 50.9] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3-guessA7A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.5 [35.0, 44.0] | 53.7 [49.0, 58.2] | 62.1 [57.8, 66.6] | 46.9 [42.8, 51.1] |
| R2 | T5 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-dims8448 | gmberton/MegaLoc | 322 | salad | 443 | 39.5 [35.0, 44.0] | 53.7 [49.0, 58.2] | 62.5 [58.5, 67.0] | 46.7 [42.5, 50.8] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-A3-alpha3 | gmberton/MegaLoc | 322 | salad | 443 | 38.4 [34.1, 42.7] | 51.7 [47.2, 56.2] | 56.9 [52.1, 61.4] | 45.1 [41.0, 49.3] |
| R2 | T5 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca1024 | gmberton/MegaLoc | 322 | salad | 443 | 37.5 [33.2, 42.0] | 51.2 [46.5, 55.5] | 57.3 [52.8, 61.6] | 44.2 [40.0, 48.3] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 37.9 [33.2, 42.4] | 49.9 [45.4, 54.4] | 54.9 [50.3, 59.1] | 43.8 [39.5, 47.8] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-mix | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 443 | 37.9 [33.4, 42.4] | 47.9 [42.9, 52.4] | 50.3 [45.6, 54.6] | 42.8 [38.4, 47.0] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G2-A9+A3 | google/gemini-embedding-2 + gmberton/MegaLoc | 512 | fusion | 443 | 34.5 [30.2, 38.8] | 50.3 [45.4, 54.9] | 55.8 [51.0, 60.3] | 42.3 [38.3, 46.3] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G1-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 443 | 35.7 [30.9, 40.0] | 47.6 [42.9, 52.2] | 52.8 [48.3, 57.3] | 41.9 [37.7, 46.0] |
| R2 | T5 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322-pca512 | gmberton/MegaLoc | 322 | salad | 443 | 35.4 [31.1, 39.5] | 47.2 [42.4, 51.7] | 54.4 [49.9, 59.1] | 41.6 [37.6, 45.5] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E1-A3-megaloc-322-inliers | gmberton/MegaLoc + ALIKED/LightGlue | 322 | salad | 443 | 35.2 [30.7, 39.7] | 47.2 [42.4, 51.7] | 54.0 [49.2, 58.5] | 41.5 [37.3, 45.6] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G2-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 34.8 [30.5, 39.1] | 47.6 [43.1, 52.1] | 51.9 [47.6, 56.7] | 41.1 [36.9, 45.1] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G2-A7+A3+A5 | google/embeddinggemma-2 + gmberton/MegaLoc + timm/PE-Core-L-14-336 | 512 | fusion | 443 | 35.0 [30.5, 39.3] | 46.3 [41.5, 51.0] | 52.6 [48.1, 57.1] | 41.0 [36.9, 45.2] |
| R2 | T5 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-gemini-3.5-flash-lite | google/embeddinggemma-2 + google/gemini-3.5-flash-lite | 512 | fusion | 443 | 33.2 [28.9, 37.5] | 47.9 [43.1, 52.6] | 53.7 [49.2, 58.5] | 40.7 [36.7, 44.6] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3-alpha3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 35.0 [30.7, 39.1] | 45.8 [40.9, 50.1] | 51.2 [46.5, 55.8] | 40.4 [36.1, 44.3] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-A3 | gmberton/MegaLoc | 322 | salad | 443 | 31.2 [26.9, 35.4] | 50.3 [45.8, 54.9] | 53.7 [49.0, 58.0] | 40.0 [35.9, 43.9] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-G1-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 33.4 [29.1, 37.5] | 45.8 [40.9, 50.1] | 51.0 [46.3, 55.3] | 39.1 [34.8, 42.9] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G1-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 443 | 33.2 [28.9, 37.5] | 45.1 [40.4, 49.7] | 49.0 [44.2, 53.5] | 39.1 [34.9, 43.2] |
| R2 | T5 | tune | screening-20k-publishable-fetched | G-G2-A7+A4 | google/embeddinggemma-2 + google/siglip2-so400m-patch14-384 | 512 | fusion | 443 | 32.5 [28.0, 36.8] | 43.8 [39.3, 48.5] | 48.1 [43.6, 52.6] | 38.1 [33.8, 42.3] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E1-A7-embeddinggemma-2-512-inliers | google/embeddinggemma-2 + ALIKED/LightGlue | 512 | head | 443 | 31.8 [27.5, 36.6] | 41.8 [37.0, 46.3] | 45.4 [40.6, 49.7] | 36.8 [32.5, 41.2] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-A7-alpha3 | google/embeddinggemma-2 | 512 | head | 443 | 26.6 [22.6, 30.7] | 41.8 [37.0, 46.3] | 43.8 [39.1, 48.3] | 33.7 [29.9, 37.6] |
| R2 | T5 | tune | screening-20k-publishable-fetched | H-H3-A7+H1-qwen3-vl-30b-a3b | google/embeddinggemma-2 + qwen/qwen3-vl-30b-a3b-instruct | 512 | fusion | 443 | 25.7 [21.9, 29.6] | 40.2 [35.7, 44.7] | 47.0 [42.2, 51.5] | 33.5 [29.6, 37.2] |
| R2 | T5 | tune | screening-20k-publishable-fetched | E-E5-A7 | google/embeddinggemma-2 | 512 | head | 443 | 22.6 [18.7, 26.4] | 41.5 [36.8, 46.0] | 43.3 [38.6, 47.9] | 31.2 [27.4, 34.9] |
| R2 | T5 | tune | screening-20k-publishable-fetched | H-H1-gemini-3.5-flash-lite | google/gemini-3.5-flash-lite | 512 | bm25 | 443 | 15.8 [12.4, 19.4] | 30.7 [26.4, 35.0] | 38.1 [33.6, 43.1] | 23.4 [20.0, 26.9] |
| R2 | T5 | tune | screening-20k-publishable-fetched | H-H1-qwen3-vl-30b-a3b | qwen/qwen3-vl-30b-a3b-instruct | 512 | bm25 | 443 | 8.8 [6.1, 11.5] | 16.3 [12.9, 19.9] | 20.1 [16.7, 23.9] | 12.5 [9.6, 15.3] |
| R2 | T5 | tune | screening-v2-publishable-fetched | G-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.7 [35.0, 44.0] | 53.0 [48.3, 57.3] | 61.2 [56.4, 65.7] | 46.8 [42.5, 50.8] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-base-A3-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.1 [34.5, 43.6] | 53.7 [49.0, 58.2] | 62.1 [57.8, 66.6] | 46.4 [42.2, 50.5] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-F1-both-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 38.8 [34.3, 43.3] | 49.9 [45.4, 54.2] | 58.0 [53.7, 62.3] | 44.9 [40.9, 49.2] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-F1-query-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 36.1 [31.8, 40.4] | 47.9 [43.6, 52.6] | 55.3 [50.8, 60.0] | 42.4 [38.5, 46.5] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-base-A7-v2 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 33.2 [28.9, 37.5] | 43.1 [38.4, 47.6] | 47.9 [43.1, 52.4] | 38.4 [34.4, 42.5] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-F1-both-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.4 [22.3, 30.5] | 38.6 [33.9, 42.9] | 44.5 [39.7, 49.2] | 32.6 [28.5, 36.6] |
| R2 | T5 | tune | screening-v2-publishable-fetched | F-F1-query-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 26.2 [22.1, 30.7] | 35.4 [31.2, 40.2] | 40.0 [35.4, 44.5] | 31.3 [27.2, 35.3] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | H-known-museum | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.7 [35.0, 44.0] | 54.6 [49.9, 59.4] | 62.1 [57.6, 66.6] | 47.2 [43.0, 51.3] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | H-known-commune | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.5 [35.0, 43.8] | 54.9 [50.1, 59.6] | 62.3 [57.8, 66.6] | 47.2 [43.0, 51.2] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | H-known-departement | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.5 [35.0, 43.8] | 54.9 [50.1, 59.6] | 62.3 [57.8, 66.6] | 47.2 [43.0, 51.2] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.7 [35.0, 44.0] | 53.0 [48.3, 57.3] | 61.2 [56.4, 65.7] | 46.7 [42.5, 50.8] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | F-F2-G5-router3-A7+A3-fixed | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.7 [35.0, 44.0] | 53.0 [48.3, 57.3] | 61.2 [56.4, 65.7] | 46.7 [42.5, 50.8] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | H-known-none | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.7 [35.0, 44.0] | 53.0 [48.3, 57.3] | 61.2 [56.4, 65.7] | 46.7 [42.5, 50.8] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | F-F2-A3 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 39.1 [34.5, 43.6] | 53.5 [48.8, 58.0] | 62.1 [57.8, 66.6] | 46.3 [42.1, 50.4] |
| R2 | T5 | tune | screening-v2-publishable-fetched+F2 | F-F2-A7 | google/embeddinggemma-2 + gmberton/MegaLoc | 512 | fusion | 443 | 33.2 [28.9, 37.5] | 43.1 [38.4, 47.6] | 47.9 [43.1, 52.4] | 38.4 [34.4, 42.5] |
| R2 | T7 | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 500 | 7.6 [5.4, 10.0] | 14.4 [11.6, 17.8] | 17.6 [14.6, 21.0] | 11.1 [8.9, 13.6] |
| R2 | T7 | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 500 | 6.6 [4.6, 9.0] | 14.0 [11.2, 17.2] | 17.2 [14.2, 20.6] | 10.4 [8.4, 12.9] |
| R2 | T7 | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 500 | 2.2 [1.0, 3.8] | 6.4 [4.4, 8.6] | 8.0 [5.8, 10.6] | 4.5 [3.2, 6.1] |
| R2 | T7 | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 500 | 0.8 [0.2, 1.8] | 2.4 [1.2, 3.8] | 4.8 [3.0, 6.8] | 2.0 [1.2, 3.1] |
| R2 | T7-fr-of-en | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 8.6 [3.8, 14.3] | 17.1 [10.5, 24.8] | 21.9 [14.3, 31.4] | 13.3 [8.1, 19.5] |
| R2 | T7-fr-of-en | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 7.6 [2.9, 13.3] | 17.1 [10.5, 24.8] | 21.9 [14.3, 31.4] | 12.7 [7.7, 18.6] |
| R2 | T7-fr-of-en | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 1.9 [0.0, 4.8] | 4.8 [1.0, 9.5] | 6.7 [2.9, 12.4] | 4.0 [1.6, 7.2] |
| R2 | T7-fr-of-en | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 1.0 [0.0, 3.8] | 1.9 [0.0, 4.8] | 2.9 [0.0, 6.7] | 1.7 [0.3, 4.4] |
| R2 | T7-joconde | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 201 | 5.5 [2.5, 9.0] | 10.4 [6.5, 14.9] | 13.4 [9.0, 18.4] | 8.4 [5.3, 11.6] |
| R2 | T7-joconde | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 201 | 4.5 [2.0, 7.5] | 10.9 [7.0, 15.4] | 14.4 [10.0, 19.4] | 7.9 [4.9, 11.1] |
| R2 | T7-joconde | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 201 | 1.5 [0.0, 3.5] | 4.0 [1.5, 7.0] | 5.0 [2.0, 8.0] | 2.8 [1.2, 4.7] |
| R2 | T7-joconde | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 201 | 0.5 [0.0, 1.5] | 1.0 [0.0, 2.5] | 4.0 [1.5, 7.0] | 1.2 [0.4, 2.4] |
| R2 | T7-memoire | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 210 | 1.9 [0.5, 3.8] | 5.7 [2.9, 9.0] | 7.1 [3.8, 11.0] | 3.9 [2.2, 6.0] |
| R2 | T7-memoire | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 210 | 1.0 [0.0, 2.4] | 4.3 [1.9, 7.1] | 5.2 [2.4, 8.6] | 3.0 [1.6, 4.7] |
| R2 | T7-memoire | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 210 | 1.0 [0.0, 2.4] | 2.4 [0.5, 4.8] | 4.3 [1.9, 7.1] | 2.1 [0.9, 3.8] |
| R2 | T7-memoire | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 210 | 1.0 [0.0, 2.4] | 1.0 [0.0, 2.4] | 1.0 [0.0, 2.4] | 1.3 [0.3, 2.9] |
| R2 | T7-rose-valland | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 89 | 25.8 [16.9, 34.8] | 43.8 [33.7, 53.9] | 51.7 [41.5, 61.8] | 34.4 [26.2, 42.9] |
| R2 | T7-rose-valland | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 89 | 24.7 [15.7, 33.7] | 43.8 [33.7, 53.9] | 51.7 [41.6, 61.8] | 33.6 [25.1, 42.2] |
| R2 | T7-rose-valland | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 89 | 6.7 [2.2, 12.4] | 21.3 [13.5, 29.2] | 23.6 [14.6, 32.6] | 13.8 [8.5, 19.2] |
| R2 | T7-rose-valland | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 89 | 1.1 [0.0, 3.4] | 9.0 [3.4, 14.6] | 15.7 [7.9, 23.6] | 5.7 [2.8, 9.0] |
| R2 | T7-sentences | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 330 | 9.1 [6.1, 12.1] | 16.4 [12.7, 20.6] | 19.1 [15.2, 23.6] | 12.6 [9.7, 15.8] |
| R2 | T7-sentences | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 330 | 7.6 [4.8, 10.6] | 16.4 [12.7, 20.3] | 20.0 [15.8, 24.6] | 11.9 [8.9, 15.1] |
| R2 | T7-sentences | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 330 | 1.5 [0.3, 3.0] | 6.1 [3.6, 8.8] | 7.6 [5.1, 10.6] | 3.8 [2.4, 5.4] |
| R2 | T7-sentences | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 330 | 0.6 [0.0, 1.5] | 2.4 [0.9, 4.2] | 3.6 [1.8, 5.8] | 1.8 [0.8, 2.9] |
| R2 | T7-words | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 170 | 4.7 [1.8, 8.2] | 10.6 [6.5, 15.3] | 14.7 [9.4, 20.0] | 8.2 [5.2, 11.8] |
| R2 | T7-words | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 170 | 4.7 [1.8, 8.2] | 9.4 [5.3, 14.1] | 11.8 [7.6, 17.1] | 7.5 [4.7, 11.0] |
| R2 | T7-words | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 170 | 3.5 [1.2, 6.5] | 7.1 [3.5, 11.2] | 8.8 [4.7, 13.5] | 5.7 [3.0, 8.7] |
| R2 | T7-words | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 170 | 1.2 [0.0, 2.9] | 2.4 [0.6, 4.7] | 7.1 [3.5, 11.2] | 2.6 [1.1, 4.5] |
| R2 | T7en | tune | web-full | B-B2+B4-mix0.9 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 7.6 [2.9, 13.3] | 16.2 [9.5, 23.8] | 23.8 [16.2, 32.4] | 12.3 [7.5, 17.9] |
| R2 | T7en | tune | web-full | B-B2-A7-text | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 7.6 [2.9, 13.3] | 16.2 [9.5, 23.8] | 21.9 [14.3, 30.5] | 12.3 [7.5, 17.9] |
| R2 | T7en | tune | web-full | B-B2+B4-mix0.5 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 0.0 [0.0, 0.0] | 1.0 [0.0, 2.9] | 4.8 [1.0, 9.5] | 1.8 [1.2, 2.5] |
| R2 | T7en | tune | web-full | B-B4-bm25 | google/embeddinggemma-2 text + BM25 | 512 | words | 105 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.1] |
| R3 | T1 | tune | full | T1archive-words-2-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 73.2 [65.9, 79.7] | 86.2 [80.4, 92.0] | 87.7 [81.9, 92.8] | 79.1 [72.9, 84.5] |
| R3 | T1 | tune | full | T1archive-words-1-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 70.3 [63.0, 77.5] | 81.9 [75.4, 87.7] | 87.0 [81.2, 92.0] | 75.8 [69.7, 81.5] |
| R3 | T1 | tune | full | T1archive-words-2-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 65.2 [57.2, 73.2] | 79.0 [72.5, 84.8] | 81.9 [75.4, 88.4] | 71.2 [64.3, 77.8] |
| R3 | T1 | tune | full | T1archive-words-1+place-5km-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 63.0 [55.1, 70.3] | 81.2 [74.6, 87.0] | 82.6 [76.1, 88.4] | 70.8 [64.0, 76.6] |
| R3 | T1 | tune | full | T1archive-words-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 63.8 [56.5, 71.0] | 76.1 [69.6, 82.6] | 79.7 [73.2, 86.2] | 69.4 [63.0, 75.9] |
| R3 | T1 | tune | full | T1archive-words-1-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 61.6 [54.3, 68.8] | 77.5 [71.0, 84.1] | 80.4 [73.9, 87.0] | 68.1 [61.6, 74.2] |
| R3 | T1 | tune | full | T1archive-words-1+place-5km-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 58.7 [50.7, 66.7] | 76.8 [69.6, 83.3] | 79.7 [73.2, 86.2] | 66.4 [59.3, 73.1] |
| R3 | T1 | tune | full | T1archive-words-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 58.0 [50.7, 65.9] | 68.8 [61.6, 76.1] | 72.5 [65.2, 79.0] | 63.2 [56.4, 70.2] |
| R3 | T1 | tune | full | T1archive-words-0.5+place-5km-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 52.9 [44.9, 60.9] | 65.9 [58.0, 73.2] | 76.1 [68.8, 82.6] | 59.9 [52.7, 66.8] |
| R3 | T1 | tune | full | T1archive-crop+words-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 36.2 [29.0, 44.2] | 48.6 [41.3, 56.5] | 53.6 [46.4, 61.6] | 41.9 [35.3, 49.3] |
| R3 | T1 | tune | full | T1archive-crop+place+words-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 37.0 [29.0, 44.9] | 45.7 [37.7, 53.6] | 52.2 [43.5, 60.1] | 41.8 [34.6, 49.2] |
| R3 | T1 | tune | full | T1archive-place-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 36.2 [29.0, 44.2] | 44.2 [36.2, 52.2] | 48.6 [40.6, 56.5] | 40.4 [33.0, 47.7] |
| R3 | T1 | tune | full | T1archive-crop+place-5km-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 34.1 [26.8, 42.0] | 43.5 [35.5, 52.2] | 49.3 [41.3, 58.0] | 39.0 [31.8, 46.9] |
| R3 | T1 | tune | full | T1archive-whole-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 34.1 [26.8, 41.3] | 42.8 [34.8, 50.7] | 45.7 [38.4, 54.3] | 37.5 [30.3, 44.9] |
| R3 | T1 | tune | full | T1archive-whole-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 34.1 [26.8, 41.3] | 42.8 [34.8, 50.7] | 45.7 [38.4, 54.3] | 37.5 [30.3, 44.9] |
| R3 | T1 | tune | full | T1archive-crop+place-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 31.2 [23.9, 39.1] | 34.8 [26.8, 43.5] | 39.9 [31.9, 47.8] | 33.9 [26.7, 41.7] |
| R3 | T1 | tune | full | T1archive-crop-qwen3-vl-2b | A7+A3, captions Qwen/Qwen3-VL-2B-Instruct | 512 | site | 138 | 11.6 [6.5, 17.4] | 18.1 [11.6, 24.6] | 21.0 [15.2, 27.5] | 14.6 [9.7, 20.3] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-caption0.1-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 72.5 [65.2, 79.7] | 84.8 [78.3, 90.6] | 88.4 [82.6, 93.5] | 78.2 [72.1, 84.2] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-caption0.3-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 71.0 [63.8, 77.6] | 84.1 [78.3, 89.9] | 89.1 [84.1, 94.2] | 77.6 [71.4, 83.3] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-caption0-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 70.3 [63.0, 77.6] | 84.8 [79.0, 90.6] | 88.4 [82.6, 93.5] | 76.9 [71.0, 83.1] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-caption0.5-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 71.0 [63.8, 77.5] | 82.6 [76.1, 88.4] | 89.1 [83.3, 94.2] | 76.7 [70.5, 82.3] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-caption0.9-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 62.3 [54.3, 69.6] | 76.8 [70.3, 83.3] | 79.7 [73.2, 85.5] | 68.4 [62.1, 74.7] |
| R3 | T1 | tune | full-f2 | T1archive-words-1-qwen3-vl-4b | A7+A3, captions Qwen/Qwen3-VL-4B-Instruct | 512 | site | 138 | 62.3 [54.3, 69.6] | 76.8 [70.3, 83.3] | 79.7 [73.2, 85.5] | 68.4 [62.1, 74.7] |
| R3 | T3 | tune | web-full | C-C0-located-all | located crops (ALIKED + LightGlue) | 1024 | boxes | 99 | 74.7 [65.7, 82.8] | 88.9 [82.8, 94.9] | 93.9 [88.9, 98.0] | 81.6 [75.0, 87.7] |
| R3 | T3 | tune | web-full | C-C2-gdino-tiny-all | IDEA-Research/grounding-dino-tiny | 1024 | boxes | 99 | 74.7 [66.7, 83.8] | 86.9 [79.8, 92.9] | 89.9 [83.8, 94.9] | 80.5 [74.0, 87.3] |
| R3 | T3 | tune | web-full | C-C2-gdino-base-all | IDEA-Research/grounding-dino-base | 1024 | boxes | 99 | 73.7 [65.7, 82.8] | 84.8 [77.8, 91.9] | 87.9 [80.8, 93.9] | 79.1 [72.1, 86.2] |
| R3 | T3 | tune | web-full | E-E1-site-mix | site ranking + ALIKED/LightGlue on objects | 512 | site | 99 | 67.7 [58.6, 76.8] | 90.9 [84.8, 96.0] | 91.9 [85.9, 97.0] | 78.2 [71.7, 84.5] |
| R3 | T3 | tune | web-full | C-C1-owlv2-base-all | google/owlv2-base-patch16-ensemble | 1024 | boxes | 99 | 71.7 [63.6, 80.8] | 84.8 [77.8, 91.9] | 88.9 [82.8, 94.9] | 78.0 [70.6, 84.7] |
| R3 | T3 | tune | web-full | C-C1-owlv2-large-all | google/owlv2-large-patch14-ensemble | 1024 | boxes | 99 | 69.7 [60.6, 78.8] | 84.8 [77.8, 91.9] | 87.9 [80.8, 93.9] | 76.6 [68.8, 83.5] |
| R3 | T3 | tune | web-full | C-C2-gdino-tiny-order | IDEA-Research/grounding-dino-tiny | 1024 | boxes | 99 | 63.6 [54.5, 72.8] | 77.8 [69.7, 84.9] | 80.8 [72.7, 87.9] | 70.4 [62.7, 78.2] |
| R3 | T3 | tune | web-full | C-C0-located | located crops (ALIKED + LightGlue) | 1024 | boxes | 99 | 62.6 [52.5, 71.7] | 71.7 [62.6, 80.8] | 76.8 [68.7, 84.8] | 68.1 [59.1, 76.1] |
| R3 | T3 | tune | web-full | E-E1-site-base | site ranking | 512 | site | 99 | 55.6 [45.5, 65.7] | 83.8 [76.8, 90.9] | 86.9 [79.8, 92.9] | 67.0 [59.4, 75.1] |
| R3 | T3 | tune | web-full | C-C2-gdino-tiny | IDEA-Research/grounding-dino-tiny | 1024 | boxes | 99 | 45.5 [36.4, 54.6] | 52.5 [42.4, 61.6] | 57.6 [47.5, 66.7] | 50.1 [41.3, 59.3] |
| R3 | T3 | tune | web-full | C-C2-gdino-base | IDEA-Research/grounding-dino-base | 1024 | boxes | 99 | 45.5 [35.4, 54.5] | 52.5 [42.4, 61.6] | 55.6 [45.5, 64.6] | 49.9 [40.5, 58.8] |
| R3 | T3 | tune | web-full | C-C1-owlv2-large | google/owlv2-large-patch14-ensemble | 1024 | boxes | 99 | 43.4 [34.3, 52.5] | 51.5 [42.4, 60.6] | 52.5 [43.4, 61.6] | 48.2 [39.8, 57.2] |
| R3 | T3 | tune | web-full | C-C1-owlv2-base | google/owlv2-base-patch16-ensemble | 1024 | boxes | 99 | 42.4 [33.3, 51.5] | 50.5 [40.4, 59.6] | 51.5 [41.4, 60.6] | 47.1 [38.3, 55.8] |
| R3 | T5 | tune | web-full | E-E1-site-mix | site ranking + ALIKED/LightGlue on objects | 512 | site | 299 | 30.4 [25.4, 36.1] | 41.8 [36.1, 47.5] | 44.8 [39.5, 50.5] | 35.8 [31.0, 41.1] |
| R3 | T5 | tune | web-full | E-E1-site-base | site ranking | 512 | site | 299 | 27.1 [22.4, 31.8] | 37.1 [31.8, 42.5] | 43.8 [38.5, 49.8] | 33.0 [28.5, 37.6] |

Not found (T8): confidence is the top entity's score. Lower is better for "wrong but confident", higher for "matched".

| Round | Set | Half | Gallery | Run | In-index sets | In-index | Not found | Wrong but confident, 50% matched | Matched, 5% wrong |
|---|---|---|---|---|---|---|---|---|---|
| R1 | T8c | tune | screening-v2-publishable-fetched | A-A9-v2 | T2 + T2b | 638 | 150 | 26.0 [17.3, 33.3] | 25.1 [21.6, 31.5] |
| R1 | T8c | tune | screening-v2-publishable-fetched | A-A7-embeddinggemma-2-512-v2 | T2 + T2b | 638 | 150 | 36.0 [26.7, 44.0] | 19.6 [16.1, 25.9] |
| R1 | T8c | tune | screening-v2-publishable-fetched | A-A5-pe-core-l-336-v2 | T2 + T2b | 638 | 150 | 38.7 [31.3, 50.0] | 17.2 [14.3, 22.7] |
| R1 | T8c | tune | screening-v2-publishable-fetched | A-A3-megaloc-322-v2 | T2 + T2b | 638 | 150 | 40.0 [32.0, 48.0] | 21.5 [17.1, 25.1] |
| R1 | T8c | tune | screening-v2-publishable-fetched | A-A4-siglip2-so400m-384-v2 | T2 + T2b | 638 | 150 | 45.3 [36.0, 54.7] | 22.3 [18.2, 25.9] |
| R2 | T8 | tune | screening-20k-publishable-fetched | A-A7-embeddinggemma-2-512 | T1 + T5 | 581 | 232 | 25.0 [18.5, 31.5] | 12.4 [8.6, 17.9] |
| R2 | T8 | tune | screening-20k-publishable-fetched | G-G1-A7+A3 | T1 + T5 | 581 | 232 | 27.6 [21.6, 34.1] | 15.0 [10.2, 19.4] |
| R2 | T8 | tune | screening-20k-publishable-fetched | A-A9 | T1 + T5 | 581 | 232 | 29.7 [23.3, 35.8] | 8.8 [3.3, 17.6] |
| R2 | T8 | tune | screening-20k-publishable-fetched | A-A3-megaloc-322 | T1 + T5 | 581 | 232 | 30.2 [23.7, 36.2] | 11.9 [7.1, 20.7] |
| R2 | T8 | tune | screening-20k-publishable-fetched | G-G4-switch-A7+A3 | T1 + T5 | 581 | 232 | 36.2 [30.2, 43.5] | 16.5 [8.6, 22.4] |
| R2 | T8 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3-guessA7A3 | T1 + T5 | 581 | 232 | 40.1 [31.5, 47.8] | 14.8 [9.0, 19.3] |
| R2 | T8 | tune | screening-20k-publishable-fetched | G-G4-router-A7+A3 | T1 + T5 | 581 | 232 | 42.2 [35.3, 50.4] | 14.8 [7.9, 20.0] |
| R2 | T8c | tune | full-fetched | H-H2-hard-2km-full | T2 + T2b | 160 | 45 | 17.8 [8.9, 35.6] | 15.6 [1.9, 35.0] |
| R2 | T8c | tune | full-fetched | H-H2-hard-2km-noise50m-full | T2 + T2b | 160 | 45 | 17.8 [8.9, 35.6] | 15.6 [1.9, 35.0] |
| R2 | T8c | tune | full-fetched | H-H2-hard-2km-noise300m-full | T2 + T2b | 160 | 45 | 24.4 [8.9, 35.6] | 15.6 [1.9, 36.3] |
| R2 | T8c | tune | full-fetched | H-H2-none-full | T2 + T2b | 160 | 45 | 48.9 [31.1, 64.4] | 3.1 [0.6, 11.2] |
| R2 | T8c | tune | full-fetched | H-H2-soft-1-1km-full | T2 + T2b | 160 | 45 | 48.9 [33.3, 64.4] | 6.2 [1.9, 17.5] |
| R2 | T8c | tune | full-fetched | H-H2-soft-1-1km-noise50m-full | T2 + T2b | 160 | 45 | 48.9 [33.3, 64.4] | 6.2 [1.9, 17.5] |
| R2 | T8c | tune | full-fetched | H-H2-soft-1-1km-noise300m-full | T2 + T2b | 160 | 45 | 51.1 [35.6, 66.7] | 6.2 [1.9, 17.5] |
| R2 | T8c | tune | screening-v2-publishable-fetched | G-G1-A7+A3-v2 | T2 + T2b | 638 | 150 | 35.3 [27.3, 43.3] | 21.8 [16.9, 27.6] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise300m | T2 + T2b | 160 | 45 | 4.4 [0.0, 15.6] | 53.1 [18.8, 65.0] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km | T2 + T2b | 160 | 45 | 6.7 [0.0, 15.6] | 48.1 [18.8, 65.0] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-hard-2km-noise50m | T2 + T2b | 160 | 45 | 6.7 [0.0, 15.6] | 48.1 [18.8, 65.0] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | F-F2-A7-embeddinggemma-2-512-T8c | T2 + T2b | 638 | 150 | 11.3 [6.0, 16.7] | 31.5 [26.3, 43.1] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | F-F2-A3-megaloc-322-T8c | T2 + T2b | 638 | 150 | 26.7 [17.3, 34.7] | 35.4 [29.5, 40.1] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-none | T2 + T2b | 160 | 45 | 28.9 [15.6, 42.2] | 25.0 [16.9, 39.4] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km | T2 + T2b | 160 | 45 | 46.7 [19.9, 62.2] | 23.8 [16.9, 40.0] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise300m | T2 + T2b | 160 | 45 | 46.7 [17.8, 60.1] | 23.8 [16.9, 39.4] |
| R2 | T8c | tune | screening-v2-publishable-fetched+F2 | H-H2-soft-1-1km-noise50m | T2 + T2b | 160 | 45 | 46.7 [19.9, 60.1] | 23.8 [16.9, 40.0] |
<!-- summary:end -->
