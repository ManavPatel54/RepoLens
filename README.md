# RepoLens

RepoLens searches a GitHub repository using a natural-language question. It returns
ranked source passages with file paths, line numbers and cosine similarity scores.
For example, the default question about HTTP Basic authentication in Requests
finds both the authentication code and a usage example in the README.

**Status — Phases 1–4 complete.** This is the retrieval portion of a
retrieval-augmented generation (RAG) project. Development is paused after semantic
search. There is no generated answer, persistent vector index or Phase 5 integration.

## Run from Windows PowerShell

With the existing environment, run these commands from the project folder.
Activation and package reinstallation are unnecessary.

```powershell
Set-Location E:\RepoLens
.\venv\Scripts\python.exe main.py
```

The defaults are `https://github.com/psf/requests` and
“How does Requests add HTTP Basic authentication to a request?”.
To supply the repository URL and question explicitly, use

```powershell
.\venv\Scripts\python.exe main.py https://github.com/psf/requests --query "How are redirects handled?"
.\venv\Scripts\python.exe main.py --help
```

Use an HTTPS repository URL without a branch, file path, query or fragment.
The first run needs internet access for any missing repository or model.
A valid cached clone is reused without fetching updates. With both caches
available, you can set `$env:HF_HUB_OFFLINE = "1"` for offline model loading
in the current PowerShell session.

### Fresh installation only

Use Git on PATH and Python 3.13 or later on Windows. The project uses
`os.path.isreserved` for Windows path checks and was tested on Python 3.14.
From the root of a **fresh checkout** with no existing virtual environment, run

```powershell
git --version
python --version
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip check
```

For GPU use, install a compatible CUDA build of PyTorch in the new environment
before installing the remaining requirements. Keep a working PyTorch installation.
RepoLens selects CUDA when PyTorch reports it available and otherwise uses CPU.

## Architecture and technology

```text
GitHub HTTPS URL
    → GitPython shallow clone or verified local cache
    → filtered UTF-8 files with relative paths
    → token-aware chunks with line ranges, IDs and SHA-256 hashes
    → Sentence Transformers on PyTorch → normalized NumPy matrix
Question → same encoder → query vector
Matrix × query vector → cosine scores → Top-K source previews
```

1. **File loading.** The loader visits supported source, documentation and text
   files in stable order. It skips ignored directories, links, unreadable files
   and invalid UTF-8. Empty files count as loaded but produce no chunks.
2. **Repository access.** The GitHub loader validates the owner and name before
   using them in a path. It clones at depth one on a cache miss. A cached directory
   must contain a non-bare repository with a valid HEAD and matching HTTPS origin.
   A conflicting folder raises an error and is left in place.
3. **Chunking.** Character windows and line windows are available for study.
   The CLI uses whole lines and the actual `model.max_seq_length` of
   `all-MiniLM-L6-v2`. Counts include special tokens, with truncation disabled.
   The chunker doubles the candidate span and then uses binary search to locate
   the last fitting line. This relies on MiniLM separating words at line breaks.
   It reduces overlap when necessary to include fresh text. A line too large
   by itself is split into verified fragments sharing its original line number.
4. **Retrieval.** The encoder loads on first use and is shared within the process.
   The application checks lengths before encoding, then checks the output shape,
   finite values and unit norms. Row `i` corresponds to chunk `i`. The dot
   product of two unit vectors is their cosine similarity. NumPy's
   `argpartition` selects candidates before the final sort. Equal scores prefer
   earlier source rows. Each result is a copy with its own query score.

The defaults in [src/config.py](src/config.py) include five lines of overlap,
a batch size of 32 and three results. It also lists supported extensions,
ignored directories, the cache folder, model name and default example.

### Reading chunk metadata

Line numbers are one-based and inclusive. The file-local chunk index and optional
fragment index start at zero. A chunk ID such as `psf/requests/src/requests/auth.py#0`
identifies a position. Its SHA-256 hash identifies the exact UTF-8 text, including
indentation and line endings. Changing a checkout from LF to CRLF changes hashes
even when its line ranges and token counts stay the same.

## Project layout

```text
RepoLens/
├── main.py                       CLI and pipeline coordination
├── src/
│   ├── __init__.py
│   ├── config.py                 Shared defaults and filters
│   ├── github_loader.py          URL validation, clone and cache checks
│   ├── loader.py                 Local file traversal
│   ├── chunker.py                Character and line windows, boundary search
│   ├── token_chunker.py          Adaptive overlap and line fragmentation
│   ├── embeddings.py             Lazy model loading and token analysis
│   ├── vector_search.py          Batch encoding and cosine retrieval
│   └── utils.py                  Metadata, hashes and result display
├── experiments/
│   ├── __init__.py
│   ├── embeddings_demo.py        Manual vector math and Top-K exercises
│   └── requests_demo.py          Cached Requests validation and retrieval
├── tests/                        Offline unittest suite
├── sample_repo/                  Local file-filtering fixture
├── repositories/                 Downloaded clones, ignored by Git
├── venv/                         Local Python environment, ignored by Git
├── requirements.txt
├── .gitignore
└── README.md
```

## Tests and experiments

The unit tests use the standard library's `unittest`, temporary files, a temporary
Git repository and lightweight model doubles. They require Git and the project
dependencies, with no internet connection, GPU or downloaded model required.

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run the experiments as modules from the project root. Both use the real model.

```powershell
.\venv\Scripts\python.exe -m experiments.embeddings_demo
.\venv\Scripts\python.exe -m experiments.requests_demo
```

The first compares manual cosine, L2 normalization, matrix multiplication, full
sorting and partial selection. The second requires an existing Requests checkout
from the default CLI run. It compares the original linear boundary search with
the optimized search on `HISTORY.md`, forces an oversized line, prints token and
matrix statistics, and runs the default query.

### Observed Requests regression

On the cached `psf/requests` revision `411597aec6a58dd07c89e27edfd3c092fc5a9cb8`,
the default configuration produced the following results. Other snapshots can
produce different counts and rankings.

| Measurement | Observed |
| --- | ---: |
| Supported files | 54 |
| Chunks / unique IDs | 760 / 760 |
| Total tokens including overlap and special tokens | 181,945 |
| Minimum / average / maximum tokens | 28 / 239.40 / 256 |
| Oversized chunks | 0 |
| Embedding matrix | 760 × 384 float32 |
| Matrix memory | 1.11 MiB |

The top three passages were `src/requests/auth.py` lines 1–36, `README.md`
lines 7–25 and `src/requests/auth.py` lines 76–103.

## Current limitations

- Search covers one local snapshot. Cached clones may be behind GitHub.
- All files, chunks and embeddings are held in memory. Each CLI run embeds
  the repository again and scores every row for the question.
- The general-purpose sentence model can miss code-specific relationships.
  Chunks follow source lines and can split functions or classes.
- Questions above the model's token limit are rejected. A similarity score
  measures vector alignment and cannot guarantee that the passage answers the question.
- Results are source previews. Further RAG stages remain outside the implemented scope.
