"""Read FIM shards by byte offset and save resumable router training state."""

from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def exclusive_run(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another process is already using {path}.") from error
        yield


class FIMShards:
    def __init__(self, path):
        path = Path(path).resolve()
        self.paths = sorted(path.glob("part-*.jsonl")) if path.is_dir() else [path]
        if path.is_dir() and (path.parent / "conversion.sqlite3").is_file():
            manifest = path.parent / "manifest.json"
            if not manifest.is_file():
                raise ValueError(f"Corpus export is incomplete: {manifest}")
        if not self.paths or not all(file.is_file() for file in self.paths):
            raise ValueError(f"No training JSONL or part-*.jsonl files found at {path}")
        self.identity = [file_identity(file) for file in self.paths]

    def rows(self, cursor=(0, 0, 0)):
        first, offset, line_number = cursor
        for index in range(first, len(self.paths)):
            path = self.paths[index]
            with path.open("rb") as file:
                file.seek(offset)
                while raw := file.readline():
                    line_number += 1
                    if raw.strip():
                        yield path, line_number, raw, (index, file.tell(), line_number)
            offset, line_number = 0, 0


def file_identity(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def checkpoint_identity(checkpoint):
    root = Path(checkpoint).resolve()
    return [
        file_identity(path) for path in
        [root / "config.json", root / "tokenizer.json", *sorted(root.glob("*.safetensors"))]
    ]


def save_resume(path, trainer, step, cursor, run):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    gpu = trainer.model.device.type == "cuda"
    state = {
        "format": 1, "run": run, "step": step, "cursor": cursor,
        "parameters": {name: p.detach().cpu() for name, p in trainer.parameters.items()},
        "optimizer": trainer.optimizer.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(trainer.model.device) if gpu else None,
    }
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_resume(path, trainer, run):
    import torch

    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["format"] != 1 or state["run"] != run:
        raise ValueError("Resume state requires the original Base checkpoint, data, device, token limit, and attention layout.")
    parameters = state["parameters"]
    if parameters.keys() != trainer.parameters.keys() or any(
        parameters[name].shape != p.shape for name, p in trainer.parameters.items()
    ):
        raise ValueError("Resume state does not match the trainer's parameters.")
    with torch.no_grad():
        for name, parameter in trainer.parameters.items():
            parameter.copy_(parameters[name])
    optimizer_state = state["optimizer"]
    # Preserve the runtime backend when resuming older runs. PyTorch uses
    # this setting to put fused AdamW step counters on the right device.
    for saved_group, current_group in zip(
        optimizer_state["param_groups"], trainer.optimizer.param_groups, strict=True,
    ):
        saved_group["fused"] = current_group["fused"]
    trainer.optimizer.load_state_dict(optimizer_state)
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], trainer.model.device)
    return state["step"], state["cursor"]
