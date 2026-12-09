# MIROIR: développement

How to set up the repository, run the checks and use the `miroir` command. Rules for contributors:
[CLAUDE.md](../CLAUDE.md) (working rules) and [CODING_STANDARDS.md](../CODING_STANDARDS.md)
(code rules).

## Setup

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync                  # base, dev tools and the api, fetch, index, scaleway extras (no torch)
cp .env.example .env     # then set the two directories below
make check               # ruff format check, ruff lint, pyright strict, pytest
make ui                  # the site's page (web-ui/, needs Node 20+): built into src/miroir/web/ui/
```

Outside the dev setup, a base install runs `records` and `testsets build`; the `fetch` extra
(httpx, Pillow) adds Commons, `geo`, image fetches, OpenRouter, Mistral and `eval`; `api` the
website; `scaleway` its machines. `tests/test_extras.py` checks those bounds.

`make check` is what CI runs (`.github/workflows/check.yml`) and must pass before every commit.
`make fmt` formats and applies automatic lint fixes.

## Settings

Every setting is read by `src/miroir/config.py`, from the environment or from `.env`: see
[.env.example](../.env.example) and `config.py` for the names. Three rules a setting cannot say:

- `MIROIR_DATA_DIR` (builds, test sets, vectors, indexes; default `~/miroir-data`) is never inside
  the repository.
- The spending caps are constants in `config.py`; a variable may only lower one. Set above it,
  every command stops.
- Bucket names are shared by every Scaleway customer, so a taken name needs another
  `MIROIR_SCW_BUCKET_PREFIX` (default `miroir`).

Data and images are never stored in the repository. Secrets are never committed.

## The `miroir` command

Every entry point is a subcommand: `uv run miroir --help` lists the groups (`records`, `testsets`,
`embed`, `eval`, `web`, …). Models never run on the development machine: embedding and captioning
run on a Scaleway GPU machine or on OpenRouter (on Modal before 2026-11-03).

```sh
uv run miroir records build      # exports -> records.parquet + images.parquet (about 6 s)
uv run miroir web dev            # the website at http://localhost:8000 with fake models
```

To put the website online: see [prototype.md](prototype.md), section Hosting.

Paid runs (`embed`, `vlm ask`, `vlm h4`, `words ask`) start with a probe and stop at a cost
limit (`--probe`, `--max-usd`).
Start any run longer than a minute detached and follow its log:

```sh
nohup uv run miroir records build-full > build-full.log 2>&1 &
```

## Scaleway

Since 2026-11-03 the ministry's Scaleway project ("Miroir") runs every GPU job (before, they
ran on Modal): GPU machines and Object Storage. The keys and project id go in `.env` (Settings
above). A job, or `web dev --scw`'s search, runs on one GPU machine (an L4 in Paris; in Warsaw, then an L40S, when
Paris has none). Each command starts a machine, builds the job image on it from
`docker/Dockerfile` with this checkout's code (about 4 minutes), runs, and deletes the machine
with its volume and IP: on success, on error and on Ctrl-C. The machine also deletes itself at
`--max-hours`, even if the Mac is gone. Every machine carries the `miroir` tag, so
`miroir scw ps` finds anything left behind and `miroir scw cleanup` deletes it. The
machine that lives on is the website's demo machine (`miroir demo`, prototype.md, section
Hosting): `scw ps` lists it as `demo`, and `scw cleanup` leaves it alone. The old wake machine
was removed on 2026-11-16. The wake page itself is a Serverless Function, not a
machine: `miroir demo wake` deploys it, and `make check` tests it with no network.

The buckets the machines and the website read are listed in `src/miroir/jobs/objects.py`.

```sh
uv run miroir scw buckets        # create the buckets (once)
uv run miroir scw smoke          # A7 and A3 on 32 images, checked against the stored vectors
uv run miroir embed scw --option A7-embeddinggemma-2-512 --gallery <name> --probe
uv run miroir scw up             # a machine with the worker, until Ctrl-C
uv run miroir web upload         # the site's bundle to the index bucket, then:
uv run miroir web dev --scw      # the local page searching on a Scaleway GPU
uv run miroir scw ps             # machines, loose volumes and IPs left behind; money spent
uv run miroir scw cleanup        # delete them (asks first; --yes does not)
```

**Money.** Each machine's life goes to its own ledger, `~/miroir-data/scaleway/spend.jsonl`,
in euros, rounded up to the minute. It is kept apart from the dollar budget (`MIROIR_BUDGET_USD`):
another account pays. Before it starts a machine, the command adds the dearest offer's price
for the whole of `--max-hours` to the ledger's total and to what machines alive in other
runs hold, and refuses when that passes `MIROIR_SCW_BUDGET_EUR` (default €500). Its own longest
life stays held in the ledger until it is deleted and written down. The plan allows €100 in all
(search-levels.md); raising the cap is a project decision: `SCW_BUDGET_EUR` in `config.py`.

The prices are typed by hand into `OFFERS` in `src/miroir/jobs/scaleway.py` (euros an hour
without VAT, rounded up): the Instance API gives none. Scaleway's public catalogue does,
with no key: `https://api.scaleway.com/product-catalog/v2alpha1/public-catalog/products`. The
table had the L4 at €0.75 an hour until 2026-11-03, so earlier L4 lines of the ledger are 5% low. `OFFERS` still holds POP2-HM-16C-128G at €1.05
an hour, above the catalogue's €0.824 of that day.

Smoke test, 2026-11-02, L4-1-24G in fr-par-2: every A7 and A3 vector matched the July Modal
vectors (cosine 1.0000); 6 minutes of machine, €0.08.

All of POP (docs/search-levels.md, "Indexing") runs on machines that need the Mac only to
start and watch them: each writes its progress and failures to the images bucket, and a
rerun skips what is done (`src/miroir/jobs/bulk.py`). Start each one detached.

```sh
uv run miroir scw pop-download --shards 0,1,2,3 --of 8 --upload-list   # images, CPU machine
uv run miroir scw pop-download --shards 4,5,6,7 --of 8                 # a second one
uv run miroir scw pop-embed --first 0 --last 40 --check 64 --upload-list --l40s  # A7 + A3
uv run miroir scw pop-index      # the pop-all bundle, on a machine with 128 GB of memory
uv run miroir scw pop-coverage   # which records have vectors, and why the others do not
```

`uv run miroir scw stock-run` starts GPU jobs as stock appears, each range of pieces on its own
machine, and starts nothing past `--stop-eur`. A job with no process left is marked failed, and
`failures/<job>-death.txt` in the images bucket keeps its exit code and the kernel's log.

How the first full build ran (2026-11-03), and how to run it again:

```sh
nohup caffeinate -ims uv run miroir scw pop-embed \
  --first 41 --last 1053 --a7-batch 64 --a7-streams 2 --l40s --max-hours 8 > embed-41-1053.log 2>&1 &
# the same for 1054-2067, 2068-3081 and 3082-4095 (`miroir.jobs.bulk.piece_ranges`)
nohup caffeinate -ims uv run miroir scw pop-index --max-hours 4 > pop-index.log 2>&1 &
uv run miroir scw pop-coverage   # writes ~/miroir-data/index/coverage-pop-all.json
```

- An L40S embeds 23 images a second with A7 and A3 together; four machines side by side took
  6 h 10 min for 2.0M images, €35 in all. An L4 does about 10 a second for about half the
  price an hour, so it costs more per image.
- `pop-index` runs on a machine with 128 GB of memory (POP2-HM-16C-128G, €1.05 an hour) for
  about 65 minutes: 10 to gather the vectors, 50 to build and score the bundle, 2 to send it.
  The bundle, `pop-all`, lands in the `miroir-index` bucket under `pop-all/` (27.4 GB), and
  the list of files with vectors under `coverage/pop-all.json`.
- Large files go up in parts of at least 8 MB and at most 1,000 parts
  (`miroir.jobs.objects.part_bytes`): Scaleway refuses more, which first stopped the 19 GB
  int8 file.
- Keep the Mac on mains power and awake (`caffeinate -ims`): while it sleeps, finished
  machines wait to be deleted and keep costing.

Crops of every POP image (docs/search-levels.md, "Crops of all of POP"), and the bundle that
serves them:

```sh
uv run miroir scw crop-short-slice            # crops of the slice kept, for `eval crop-short`
uv run miroir eval crop-short                 # eval/results/R3/SL-crop-short.json
uv run miroir scw crop-embed-spec --dims 256 --precision fp16   # the spec of the full run
nohup caffeinate -ims uv run miroir scw crop-embed \
  --first 0 --last 1023 --max-hours 6 > crops-a.log 2>&1 &
# the same for 1024-2047, 2048-3071, 3072-4095; `--reverse` puts a second machine on a
# range from its other end
uv run miroir scw crop-bundle                 # pop-all-crops in the index bucket (no model)
uv run miroir scw crop-measure                # tune sets, crops off and on, on a GPU machine
uv run miroir scw cpu-forms --index <bundle>  # <bundle>-cpu, served without a GPU (no model)
uv run miroir scw crop-measure --index <bundle>-cpu --cpu  # the same on the serving machine
```

- `crop-embed` cuts each stored file into 3×3 windows and embeds them with MegaLoc in
  float16 (three times float32's speed, same vectors to a cosine of 0.9996). Each of the
  4,096 pieces is written once, to `crops/pop-3x3/` in the images bucket: PCA coordinates
  (`pieces/`) and the whole vectors in int8 (`whole/`, 164 GB in all). A machine first lists
  the pieces written and checks each again before starting it, so ranges can be rerun, or
  shared, at any time.
- Files are read on 64 threads (Object Storage answers each in about half a second) and cut
  on 7 processes (cutting holds Python's lock: on threads it ran on one core).
- Speeds on all of POP: an L40S about 370 crops a second, an L4 about 190 (reading the files,
  not the GPU, held them back). The whole run: 3 h 50 min on one L40S and six L4, €23.39.
- `crop-measure` mounts a 200 GB volume for the whole vectors on the job machine, as the
  demo machine needs one (`miroir demo crops`).

The full POP export comes from public sources with a standalone script:
`python3 scripts/pop_full_export.py all` (resumable; `--help` for the steps). It writes to
`$MIROIR_DATA_DIR/exports-full`, where `miroir records build-full` reads, and takes
`MIROIR_DATA_DIR` and `MIROIR_EXPORTS_DIR` (the July exports, for their field labels) from the
environment or `.env`, as `miroir.config` does. It stops when a Mémoire CSV maps no column to
`DIFF`: without it rights are unknown.

## Where to read next

- [Functional specification](functional-spec.md): who it is for, what it does, how we judge it
- [Technical specification](technical-spec.md): data, models, indexes, API, evaluation
- [Experiments](experiments.md): the options tested at each step, and the rounds
- [Results](results.md): every run and what we learned
- [Prototype website](prototype.md): what it does, how it is built and hosted, its scores
