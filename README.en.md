# Who changed my mix? (short version)

[Polski](README.md) | English

The program keeps the history of a song's versions, proves who made each one, and says what was changed between two of them. A blockchain keeps the proofs, and an AI worker listens to the sound.

This is the **short version** of the project: only the code that runs, written as simply as we could. The [full version](https://github.com/ArseniMokhau/Who-Changed-My-Mix) (tag `v1.0-submission`) also has the training of the model, all experiments and the long guides. On the same test files both give the same results.

Developed as a Team Research Project at the Gdańsk University of Technology. It is a proof of concept that runs on one computer.

## Start it

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/).

1. Run in this folder:

   ```bash
   docker compose up -d --build
   ```

2. Open http://localhost:3001.

The first build takes several minutes. `docker compose logs -f api ai-worker` shows what is happening, and `docker compose down` stops everything.

Next time `docker compose up -d` is enough. Use `--build` only after a change to the code: it also replaces the chain container, and the chain starts empty.

Two things are optional:

- **[Ollama](https://ollama.com)** words the comparisons. Install it, run `ollama pull qwen3.5:4b` once and leave it running. Without it you get fixed sentences.
- **A browser wallet** such as MetaMask signs new versions. You can also sign from the command line, see below.

## How it works

```text
 Dashboard (:3001) ──► API (:3000) ──► PostgreSQL   lists of songs, versions and results
                         │   ▲    ├──► SeaweedFS    the files themselves
                         │   │    ├──► blockchain   proofs: hash, author, parents, time
                         ▼   │    └──► Ollama       optional, words the comparisons
                       Redis │
                         │   │ results
                         ▼   │
                       AI worker
```

- **Register a version.** The API stores the file. The author signs its hash with a wallet, and the API sends the signature to the contract, which checks it.
- **Check a file.** The API looks its hash up on the chain and says which version it is, who signed it and where it stands in the history. It also says whether the stored files and the texts in the database are still what the author signed.
- **Compare two versions.** The worker lines the sounds up, separates the instruments, measures each one and names the changes. A language model may word the result, but the worker checks every sentence against the measurements.
- **Verify a file.** The API looks the file up among the registered originals, and a neural network listens for changed speed or pitch.

## Which file does what

**`BLOCKCHAIN/`**: `contracts/AudioRegistry.sol` is the contract, `scripts/deploy.ts` puts it on the chain.

**`API/main-api/src/`** (NestJS). In every folder the `controller` answers requests, the `service` does the work, the `entity` is a database table and the `dto` is the answer.

| Folder | What it does |
|---|---|
| `versions/` | Tracks, versions, their history, signatures and the check of a file |
| `comparisons/` | Comparisons, and the question to the language model |
| `songs/` | Registered originals |
| `audio/` | "Verify a file" |
| `worker/` | Whether the AI worker is running |
| `blockchain/` | Everything that talks to the chain |
| `storage/` | Everything that talks to the file storage |

**`AI/ai-worker/`** (Python)

| File | What it does |
|---|---|
| `main.py` | Waits for jobs and sends the answers to the API |
| `heartbeat.py` | Tells every few seconds that the worker is running |
| `comparison_job.py` | One comparison from start to end |
| `alignment.py`, `compare.py` | Line two sounds up; find cuts, tempo and pitch |
| `stems.py` | Separates drums, bass, vocals and the rest |
| `measures.py`, `loudness.py` | Measure volume, tone, compression and echo |
| `clues.py`, `classify.py`, `rules.json` | Turn the measurements into names of changes |
| `report.py` | Puts the result together |
| `facts.py`, `describe.py`, `check_text.py` | Turn the result into sentences and check the language model |
| `detection_job.py`, `detector.py`, `model.py` | The neural network behind "Verify a file" |

**`FRONTEND/frontend/src/`** (Next.js): `app/` has the pages, `components/` what is on them, `api/` all requests to the API, `lib/` the rules without a screen.

## Command line

With the project running, Node.js 22.13 or newer, and after `npm install` in `API/main-api`:

```bash
cd API/main-api
npm run wcmm -- tracks
npm run wcmm -- history <track id>
npm run wcmm -- check <file>
npm run wcmm -- compare <version id> <version id or file>
npm run wcmm -- register <file> --track "My song" --type mix --author "Ann"
```

`register` signs with the private key in `WCMM_PRIVATE_KEY`. The key never leaves your computer.

## Tests

| Folder | Commands |
|---|---|
| `BLOCKCHAIN` | `npm install` · `npm test` |
| `API/main-api` | `npm install` · `npm test` · `npm run lint` (some tests need [FFmpeg](https://ffmpeg.org)) |
| `AI/ai-worker` | `pip install -r requirements.txt -r requirements-dev.txt` · `python -m pytest` · `python -m ruff check .` (Python 3.14) |
| `FRONTEND/frontend` | `npm install` · `npm test` · `npm run lint` · `npm run build` |

Run the frontend tests from PowerShell or cmd. In Git Bash they can fail because of the lower-case drive letter in the path.

## What it cannot do

- **The program can be wrong.** On 25 songs kept for the last test it gave the exact list of changes for 81% of the pairs with one change. When several things were changed at once, it named only about 64% of them. These versions were made by a computer, not in a studio. A cut of 0.1 s is often called a change of tempo.
- **A copy that was only saved again can look changed.** On 25 MUSDB18 songs the comparison flagged 2.5% of such copies (5 of 200), but on 100 RWC songs 19.7% of 700, mostly MP3 and Opus.
- **"Verify a file" misses many edits.** In the last test on 100 new songs it found between 18% and 76% of them, depending on the tool that made the edit. "No signs found" does not prove that a file is original.
- **A signature proves an account, not a person.** The author's name is only text.
- **The chain is a local test chain.** It lives in memory and forgets everything when it restarts, for example with the computer. Older versions then show `CHAIN_MISMATCH`. To start again with an empty system, run `docker compose down -v` and `docker compose up -d`. This deletes all registered songs and versions. The keys of the chain are public, so never use this setup for anything real.

## Data

The model was trained on [MUSDB18](https://sigsep.github.io/datasets/musdb.html) (Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis, R. Bittner, 2017, [doi:10.5281/zenodo.1117372](https://doi.org/10.5281/zenodo.1117372)), for educational use only. There are no songs in this repository. The trained weights are in [AI/ai-worker/weights](AI/ai-worker/weights/README.md) and are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for educational, non-commercial use only.
