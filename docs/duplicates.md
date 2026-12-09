# Duplicates in the `pop-all` index

Measured 2026-11-10 over the `pop-all` bundle: 2,247,004 POP index rows (Commons photos left
out), 2,152,949 files with an EmbeddingGemma 2 (A7) vector. Two questions:

1. **Duplicate photos**: the same picture under two file names or two records, byte for byte or
   saved again (re-encoded, cropped).
2. **Objects described twice**: two records of one physical object.

The full list stays local and private: `~/miroir-data/duplicates/doublons.csv` (one row per
record and file in a group: group, class, ref, collection, image URL, cosine to the group's first
file) and `doublons-paires.csv` (one row per pair of records, with the rule that decided). Neither
holds dump fields.

## What counts as what

- **Linking, not a duplicate.** One file (one URL) listed by several records: a Mémoire photo also
  shown on the Mérimée or Palissy record it depicts. 75,622 files: Mémoire + Mérimée 56,318,
  Mémoire + Palissy 15,568, all three 3,736. The index holds one row per file and record, so
  these show twice in results by design.
- **Identical picture** (`identical`): distinct files whose vectors have cosine ≥ 0.9995. Every
  pair checked by eye had the same SHA-1 (15 of 15).
- **Near picture** (`near`): cosine 0.995 to 0.9995. Mostly the same picture saved again or
  cropped; sometimes another take from the same spot.

Each group then gets one verdict about the records, from the ministry dump's object fields
(inventory number and museum, dimensions, links between records, Mémoire photo numbers). The
verdict of a group is its strongest pair: `many_records`, then `same_object`, `unsure`,
`different_objects`, `linked`, `same_record`.

| Verdict | Means | Rule |
|---|---|---|
| `same_record` | one record lists the same picture under two file names | both files on one ref |
| `linked` | the records point to each other, or to an object and its part | `LBASE`, `REFA`, `RENV`, `REFP`, `REFE` |
| `same_object` | one object (or one photo) described twice | same inventory number in the same museum, dimensions not in conflict; Mémoire refs that differ only by leading zeros, an extension or a `NUC`/`NUCA` suffix; same negative number |
| `different_objects` | one picture on records of different objects | different inventory numbers in one museum; same lot number but different dimensions; photos linked to records with different names |
| `unsure` | nothing decides | see the eye check: about one in four is one object twice |
| `many_records` | one picture on more than 40 records | logos, "no image" pictures, photos of a whole set |

## Counts

27,907 groups, 65,849 files. 22,505 groups are identical pictures (52,208 files, so 29,703 extra
copies) and 5,402 are near pictures (13,641 files, 8,239 extra copies).

| Collections in the group | Groups | Files | Identical | Near | Same record | Same object | Unsure | Different objects | Linked | Many records |
|---|---|---|---|---|---|---|---|---|---|---|
| Joconde | 24,283 | 58,146 | 20,874 | 3,409 | 16,635 | 112 | 15 | 7,510 | 0 | 11 |
| Mémoire | 2,992 | 6,114 | 1,395 | 1,597 | 0 | 116 | 2,227 | 530 | 119 | 0 |
| Rose Valland | 225 | 605 | 110 | 115 | 78 | 1 | 13 | 29 | 104 | 0 |
| Mémoire + Mérimée | 209 | 423 | 44 | 165 | 0 | 103 | 90 | 15 | 1 | 0 |
| Mémoire + Palissy | 130 | 326 | 60 | 70 | 0 | 3 | 107 | 14 | 5 | 1 |
| Mémoire + Mérimée + Palissy | 19 | 38 | 2 | 17 | 0 | 0 | 19 | 0 | 0 | 0 |
| Joconde + Mémoire | 19 | 38 | 0 | 19 | 0 | 0 | 19 | 0 | 0 | 0 |
| Muséofile | 15 | 111 | 9 | 6 | 5 | 0 | 9 | 0 | 0 | 1 |
| Palissy | 6 | 29 | 6 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| Other mixes | 9 | 19 | 5 | 4 | 0 | 0 | 7 | 2 | 0 | 0 |
| **All** | **27,907** | **65,849** | **22,505** | **5,402** | **16,718** | **335** | **2,512** | **8,100** | **229** | **13** |

What stands out:

- **Joconde copies inside one record: 16,635 groups.** The bucket keeps the same picture under a
  second name that the `RENAMED_COPY` rule does not catch: `5041_94DE210_P.jpg` beside
  `94de210.jpg`, `S9213_p.jpg` beside `s9213.jpg`, `MZP_993-1-565.jpg` beside `993-1-565.jpg`.
  13,174 of the 14,844 identical pairs have one name inside the other. Dropping them would remove
  about 17,000 index rows and stop the same picture filling two result slots for one record.
- **Joconde: one picture on several records, 7,510 groups** (57,218 record pairs). Photos of a
  set (knives of one service, drawings on one mount, a plate of teeth), each object with its own
  record and inventory number. Not duplicates of objects.
- **Objects described twice: 335 groups found.** Joconde: 112 groups where two records share an
  inventory number in one museum (often a museum re-import under a new producer code). Mémoire:
  220 pairs of records of one photograph whose refs differ only by padding or a suffix
  (`APMH00148344` and `APMH0148344`). Mérimée + Mémoire groups count here when the Mémoire pair does.
- **Unsure: 2,512 groups**, nearly all Mémoire: two photo records of one building or object
  carrying one picture. A duplicate record, one scan of a contact sheet or a mounted card used for
  several prints, or two takes a second apart. 36 groups point to two Palissy records with the
  same name and place: one object twice, or a pair (andirons, chairs of a series).
- **Wrong picture on a record.** Some `different_objects` groups are errors, not group photos:
  `AP80L053698` (a church) shows the file of `AP80L053739` (a castle).

The search reaches a pair only when both records show the same picture. Two records of one object
with different photos are not found here.

## Eye check

26 pairs: 20 drawn across the verdicts, then 6 more after two rules changed (Palissy records
with the same name and place, and Mémoire records of one subject both moved from `same_object`
to `unsure`). Images from the POP bucket, shrunk to 300 px, compared side by side; SHA-1 of the
files compared too.

| Class | Checked | Right | Note |
|---|---|---|---|
| Identical picture | 15 | 15 | all byte-identical |
| Near picture | 11 | 10 | one is another take of the same boat |
| `same_object` | 6 | 6 | one (a plate and a drawing on it under one inventory number) likely |
| `different_objects` | 5 | 5 | one is a wrong picture on a record |
| `linked` | 3 | 3 | |
| `same_record` | 3 | 3 | |
| `unsure` | 9 | – | 2 one object twice, 5 different objects or photos, 2 unclear |

Examples (files under `https://popcorn-prd-perf-assets.s3.gra.io.cloud.ovh.net/`):

| Verdict | Records | Files |
|---|---|---|
| `same_object` | joconde `00000105363`, `50520012220` | `joconde/00000105363/OA-4483-PhotoMD.jpg`, `joconde/50520012220/0bf8bcb567608ac3339e.jpg` |
| `same_object` | joconde `06190006149`, `06190022936` | `joconde/06190006149/0006146.jpg`, `joconde/06190022936/088b6ae09098271216b2.jpg` |
| `same_object` | memoire `APMH00148344`, `APMH0148344` | `memoire/APMH00148344/sap01_mh00148344_p.jpg`, `memoire/APMH0148344/sap01_mh0148344_p.jpg` |
| `different_objects` | joconde `50520013841`, `50520013849` | both `…/0bf487fd661c98ed521e.jpg` (a service of knives) |
| `different_objects` | joconde `06070037333`, `06070037345` | `joconde/06070037333/0021185E.jpg`, `joconde/06070037345/0021185K.jpg` (drawings on one mount) |
| `different_objects` | memoire `AP80L053698`, `AP80L053739` | both `…/80L053739.jpg` (wrong file on the first) |
| `same_record` | joconde `M0923000565` | `993-1-565.jpg`, `MZP_993-1-565.jpg` |
| `same_record` | joconde `M0923004162` | `993-1-4162.jpg`, `MZD_993-1-4162.jpg` |
| `same_record` | joconde `06770010888` | `0e47b84355ccd00a942d.jpg`, `0eced572b365b612d1a2.jpg` |
| `unsure` | memoire `OA060_20206000599`, `OA060_20246000890` | one statue photo on two Palissy records: likely one object twice |
| `unsure` | memoire `OA037_20223700272`, `OA037_20223700274` | one photo on the two andirons of a pair |
| `unsure` | memoire `MHR75_20251701357`, `MHR75_20251701359` | two takes of one boat |

## How it was measured

No model ran, and no Scaleway machine: the work is NumPy over stored vectors on the Mac,
peak about 2.3 GB of memory, 3 minutes.

1. The `pop-all` A7 vectors (`a7.npy`, 3.5 GB float16) and `ids.txt` from the index bucket.
   Rows mapped to files with `scaleway/image-files.parquet` and to records with the `pop-all`
   tables.
2. Identical vectors grouped by a hash of their bytes: 2,122,507 distinct vectors. 196 groups mix
   a July (Modal) vector and a Scaleway one, so the two sources agree to the bit on the same
   file; among pairs at cosine ≥ 0.9995 that are not bit-identical, 9 of 642 cross the sources.
3. Neighbours above cosine 0.995 for every distinct vector: 2,048 cells centred on random
   vectors, each vector listed in its 4 nearest cells and searched against its nearest cell,
   at most 10 neighbours per vector and cell. 12,220 pairs. Checked against an exact search
   for 8,000 random vectors: 76 of 76 pairs found.
4. Union of the pairs and identical vectors into groups; files under one URL left out
   (linking).
5. Object fields read from the ministry's dump zip for the records in groups (and the records
   they link to), kept in a local file; verdicts by the rules above.

The scripts are in `~/miroir-data/duplicates/scripts/` (not in the package: a one-off measure).
