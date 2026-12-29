"""Build balanced, resumable FIM shards from BigCode's The Stack Dedup."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
import re
import sqlite3

from tokenizers import Tokenizer

from fim_training_state import exclusive_run
from run_moe_fim import DEFAULT_CHECKPOINT, FIM_TOKENS


DATASET = "bigcode/the-stack-dedup"
CUDA_SOURCE_BATCH = 250
COMMIT_INTERVAL = 1000
LANGUAGES = {
    "java": (".java",),
    "python": (".py",),
    "javascript": (".js", ".mjs", ".cjs"),
    "typescript": (".ts", ".tsx"),
}
LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"}
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp_|github_pat_|AKIA)[A-Za-z0-9_]{16,}")


class LocalRows:
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def __iter__(self):
        with open(self.path, "rb") as file:
            file.seek(self.offset)
            while raw := file.readline():
                self.offset = file.tell()
                if raw.strip():
                    yield json.loads(raw)

    def state_dict(self):
        return {"offset": self.offset}

    def load_state_dict(self, state):
        self.offset = state["offset"]


def digest(text):
    return sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def repository_split(repository, seed):
    key = digest(f"{seed}:{repository.strip().lower()}")
    return "validation" if int(key[:16], 16) % 100 < 2 else "train"


def candidate_windows(content, seed):
    lines = content.splitlines(keepends=True)
    if len(lines) < 9 or any(marker in content for marker in FIM_TOKENS):
        return
    randomizer = random.Random(seed)
    positions = [
        i for i in range(3, len(lines) - 3)
        if 8 <= len(lines[i].strip()) <= 300
        and not lines[i].lstrip().startswith(("#", "//", "/*", "*"))
        and any(char.isalpha() for char in lines[i])
    ]
    randomizer.shuffle(positions)
    pre, suf, mid = FIM_TOKENS
    for start in positions[:8]:
        stop = start + randomizer.randint(1, min(4, len(lines) - start - 3))
        middle = "".join(lines[start:stop])
        for size in (24, 12, 6, 3):
            left, right = max(0, start - size), min(len(lines), stop + size)
            prefix = "".join(lines[left:start])
            suffix = "".join(lines[stop:right])
            if not prefix.strip() or not suffix.strip() or SECRET.search(prefix + middle + suffix):
                continue
            sample = dict(prefix=prefix, middle=middle, suffix=suffix,
                          source_excerpt_start_line=left + 1, source_gap_start_line=start + 1,
                          source_gap_end_line=stop)
            yield sample, f"{pre}{prefix}{suf}{suffix}{mid}{middle}"


def window(content, seed, tokenizer, max_tokens):
    for sample, prompt in candidate_windows(content, seed):
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids) + 1
        if tokens <= max_tokens:
            return dict(sample, token_count_with_eos=tokens)
    return None


def cuda_windows(candidates, seed, cuda_counter, max_tokens):
    """Score the next window from each unfinished source row in one CUDA batch."""
    samples = [None] * len(candidates)
    pending = [
        (index, candidate_windows(content, f"{seed}:{blob}"))
        for index, (blob, content, _, _) in enumerate(candidates)
    ]
    while pending:
        batch = []
        for index, windows in pending:
            candidate = next(windows, None)
            if candidate is not None:
                sample, prompt = candidate
                batch.append((index, windows, sample, prompt))
        if not batch:
            break
        counts = cuda_counter.count([prompt for _, _, _, prompt in batch])
        pending = []
        for (index, windows, sample, _), count in zip(batch, counts, strict=True):
            tokens = count + 1
            if tokens <= max_tokens:
                samples[index] = dict(sample, token_count_with_eos=tokens)
            else:
                pending.append((index, windows))
    return samples


def provenance(row, language):
    repository = row.get("max_stars_repo_name")
    path = row.get("max_stars_repo_path")
    revision = row.get("max_stars_repo_head_hexsha")
    licenses = row.get("max_stars_repo_licenses") or []
    if not all(isinstance(value, str) and value for value in (repository, path, revision)):
        return None
    if not licenses or not set(licenses) <= LICENSES:
        return None
    path_lower = path.lower()
    if not path_lower.endswith(LANGUAGES[language]) or path_lower.endswith((".min.js", ".d.ts")):
        return None
    return dict(source_repo=repository, source_path=path, source_commit=revision,
                source_blob=row.get("hexsha"), source_licenses=licenses)


def metadata(db):
    saved = db.execute("SELECT value FROM settings WHERE key='run'").fetchone()
    return json.loads(saved[0]) if saved else None


def source_description(args, saved):
    if args.local_source:
        root = args.local_source.resolve()
        sources = {}
        for language in LANGUAGES:
            path = root / f"{language}.jsonl"
            stat = path.stat()
            sources[language] = [str(path), stat.st_size, stat.st_mtime_ns]
        return {"dataset": "local", "revision": None, "files": sources}
    if saved and saved["source"]["dataset"] == DATASET:
        revision = saved["source"]["revision"]
        if args.revision != "main" and args.revision != revision:
            raise ValueError("Use the pinned revision or a new output directory.")
    else:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(DATASET, revision=args.revision, token=True).sha
    return {"dataset": DATASET, "revision": revision}


def stream(source, language):
    if source["dataset"] == "local":
        return LocalRows(source["files"][language][0])

    from datasets import load_dataset

    return load_dataset(DATASET, data_dir=f"data/{language}", revision=source["revision"],
                        split="train", streaming=True, token=True)


def ingest(db, settings, language, tokenizer, cuda_counter=None):
    quotas = settings["quotas"]
    counts = Counter(dict(db.execute(
        "SELECT split, COUNT(*) FROM records WHERE language=? GROUP BY split", (language,),
    )))
    if all(counts[split] == quota for split, quota in quotas.items()):
        return
    source = settings["source"]
    dataset = stream(source, language)
    previous = db.execute("SELECT state, scanned FROM cursors WHERE language=?", (language,)).fetchone()
    scanned = previous[1] if previous else 0
    if previous:
        dataset.load_state_dict(json.loads(previous[0]))

    def commit():
        db.execute("INSERT OR REPLACE INTO cursors VALUES (?, ?, ?)",
                   (language, json.dumps(dataset.state_dict()), scanned))
        db.commit()

    def candidate_for(row):
        origin = provenance(row, language)
        content = row.get("content")
        if not origin or not isinstance(content, str) or not 0 < len(content) <= 100_000:
            return None
        split = repository_split(origin["source_repo"], settings["seed"])
        if counts[split] >= quotas[split]:
            return None
        blob = digest(content)
        if db.execute("SELECT 1 FROM records WHERE blob=?", (blob,)).fetchone():
            return None
        return blob, content, split, origin

    rows = iter(dataset)
    batch_size = CUDA_SOURCE_BATCH if cuda_counter is not None else 1
    while True:
        # Never read ahead across a committed resume boundary.
        limit = min(batch_size, COMMIT_INTERVAL - scanned % COMMIT_INTERVAL)
        batch = list(islice(rows, limit))
        if not batch:
            break
        candidates = [candidate for row in batch if (candidate := candidate_for(row)) is not None]
        if cuda_counter is None:
            samples = (
                window(content, f"{settings['seed']}:{blob}", tokenizer, settings["max_tokens"])
                for blob, content, _, _ in candidates
            )
        else:
            samples = cuda_windows(candidates, settings["seed"], cuda_counter, settings["max_tokens"])

        for (blob, _, split, origin), sample in zip(candidates, samples, strict=True):
            # Earlier rows in this batch may have filled the quota or added the same blob.
            if sample is None or counts[split] >= quotas[split]:
                continue
            excerpt = digest(sample["prefix"] + sample["middle"] + sample["suffix"])
            record = dict(language=language, **sample, **origin,
                          source_dataset=source["dataset"], source_dataset_revision=source["revision"])
            result = db.execute(
                "INSERT OR IGNORE INTO records (blob, excerpt, language, split, record) VALUES (?, ?, ?, ?, ?)",
                (blob, excerpt, language, split, json.dumps(record, ensure_ascii=True)),
            )
            counts[split] += result.rowcount

        scanned += len(batch)
        if scanned % COMMIT_INTERVAL == 0:
            commit()
        if scanned % 10000 == 0:
            print(f"{language}: scanned {scanned:,}, accepted {dict(counts)}.", flush=True)
        if all(counts[split] == quota for split, quota in quotas.items()):
            break
    commit()
    print(f"{language}: accepted {dict(counts)}.", flush=True)
    if any(counts[split] != quota for split, quota in quotas.items()):
        raise ValueError(f"{language} ended before reaching {quotas}. The conversion state is saved.")


def export(db, output, settings):
    manifest = output / "manifest.json"
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["settings"] == settings and all(
            (output / name).is_file() and (output / name).stat().st_size == size
            for split in saved["shards"].values() for name, size in split["bytes"].items()
        ):
            print(f"Verified the finished export at {manifest}.", flush=True)
            return

    shards = {}
    for split, quota in settings["quotas"].items():
        directory = output / split
        directory.mkdir(exist_ok=True)
        cursors = [
            db.execute("SELECT record FROM records WHERE language=? AND split=? ORDER BY id", (language, split))
            for language in LANGUAGES
        ]
        records = (row[0] for group in zip(*cursors, strict=True) for row in group)
        names = []
        sizes = {}
        total = quota * len(LANGUAGES)
        for start in range(0, total, settings["shard_size"]):
            path = directory / f"part-{len(names):05d}.jsonl"
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8", newline="\n") as file:
                for _ in range(min(settings["shard_size"], total - start)):
                    file.write(next(records) + "\n")
            temporary.replace(path)
            name = path.relative_to(output).as_posix()
            names.append(name)
            sizes[name] = path.stat().st_size
        shards[split] = {"records": total, "files": names, "bytes": sizes}
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(settings=settings, shards=shards), indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    print(f"Prepared {shards['train']['records']:,} training records in {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--per-language", type=int, default=500_000)
    parser.add_argument("--valid-per-language", type=int, default=1_000)
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use CUDA for candidate BPE token counts. Defaults to CPU.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--local-source", type=Path, help="Directory with one source JSONL per language.")
    args = parser.parse_args()
    if min(args.per_language, args.valid_per_language, args.shard_size, args.max_tokens) < 1:
        parser.error("Quotas, shard size, and token limit must be positive.")
    tokenizer_path = args.checkpoint / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    cuda_counter = None
    if args.device == "cuda":
        from cuda_bpe import CudaBpeCounter

        try:
            cuda_counter = CudaBpeCounter(tokenizer, tokenizer_path)
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(f"Could not start CUDA token counting: {error}")
        print(f"CUDA BPE token counting enabled, up to {CUDA_SOURCE_BATCH} source rows per batch. "
              "Dataset streaming and export use CPU.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    database = args.output / "conversion.sqlite3"
    if not database.exists() and any(path.name != "conversion.lock" for path in args.output.iterdir()):
        parser.error("Use a new output directory or resume an existing conversion.")
    with exclusive_run(args.output / "conversion.lock"), closing(sqlite3.connect(database)) as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS cursors (language TEXT PRIMARY KEY, state TEXT NOT NULL, scanned INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY, blob TEXT UNIQUE, excerpt TEXT UNIQUE,
                language TEXT NOT NULL, split TEXT NOT NULL, record TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS records_by_language_split ON records (language, split, id);
        """)
        saved = metadata(db)
        settings = dict(source=source_description(args, saved), seed=args.seed, max_tokens=args.max_tokens,
                        shard_size=args.shard_size, tokenizer=sha256(tokenizer_path.read_bytes()).hexdigest(),
                        quotas={"train": args.per_language, "validation": args.valid_per_language})
        if saved and saved != settings:
            parser.error("Conversion settings changed. Use the original settings or a new output directory.")
        db.execute("INSERT OR IGNORE INTO settings VALUES ('run', ?)", (json.dumps(settings),))
        db.commit()
        for language in LANGUAGES:
            ingest(db, settings, language, tokenizer, cuda_counter)
        export(db, args.output, settings)


if __name__ == "__main__":
    main()
