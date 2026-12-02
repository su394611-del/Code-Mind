"""Count Qwen byte-level BPE tokens using a CUDA merge kernel."""

from array import array
import json
from pathlib import Path
import re


MAX_CUDA_PIECE = 2048
MAX_CACHED_PIECES = 65536
MAX_CACHED_PIECE_LENGTH = 128
KERNEL = r"""
extern "C" __global__ void count_bpe_pieces(
    int* tokens, const int* offsets, const long long* keys,
    const int* ranks, const int* merged, int mask, int* counts, int pieces
) {
    int piece = blockIdx.x * blockDim.x + threadIdx.x;
    if (piece >= pieces) return;

    int start = offsets[piece];
    int size = offsets[piece + 1] - start;
    int* ids = tokens + start;
    while (size > 1) {
        int best_rank = 2147483647;
        int best_pos = -1;
        int best_token = 0;
        for (int i = 0; i < size - 1; ++i) {
            unsigned long long key =
                (static_cast<unsigned long long>(ids[i]) << 32) + ids[i + 1] + 1;
            unsigned int slot = (
                static_cast<unsigned int>(key >> 32) * 2654435761u
                ^ static_cast<unsigned int>(key) * 2246822519u
            ) & mask;
            while (keys[slot] != 0 && keys[slot] != key) {
                slot = (slot + 1) & mask;
            }
            if (keys[slot] != 0 && ranks[slot] < best_rank) {
                best_rank = ranks[slot];
                best_pos = i;
                best_token = merged[slot];
            }
        }
        if (best_pos == -1) break;
        ids[best_pos] = best_token;
        for (int i = best_pos + 1; i < size - 1; ++i) {
            ids[i] = ids[i + 1];
        }
        --size;
    }
    counts[piece] = size;
}
"""


class CudaBpeCounter:
    """Keep Qwen's text preprocessing and count independent BPE pieces on CUDA."""

    def __init__(self, tokenizer, tokenizer_path):
        import torch
        from torch.utils import cpp_extension

        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError("--device cuda requires a working CUDA-enabled PyTorch installation.")
        compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
        if compile_kernel is None:
            raise RuntimeError("--device cuda requires PyTorch with NVRTC kernel compilation support.")

        specification = json.loads(tokenizer_path.read_bytes())
        model = specification["model"]
        added = specification["added_tokens"]
        pretokenizer = specification["pre_tokenizer"]
        kinds = [part["type"] for part in pretokenizer.get("pretokenizers", [])]
        if (
            model["type"] != "BPE" or kinds != ["Split", "ByteLevel"]
            or any(model.get(key) for key in (
                "dropout", "unk_token", "continuing_subword_prefix",
                "end_of_word_suffix", "fuse_unk", "byte_fallback", "ignore_merges",
            ))
            or any(token.get(flag) for token in added
                   for flag in ("normalized", "lstrip", "rstrip", "single_word"))
        ):
            raise ValueError("--device cuda needs a Qwen byte-level BPE tokenizer with literal added tokens.")

        self.torch = torch
        self.tokenizer = tokenizer
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.vocab = model["vocab"]
        self.piece_counts = {}
        self.added = {token["content"] for token in added}
        ordered = sorted(self.added, key=lambda token: (-len(token), token))
        self.split_added = re.compile("(" + "|".join(map(re.escape, ordered)) + ")") if ordered else None
        merges = model["merges"]
        self.mask = (1 << (2 * len(merges)).bit_length()) - 1
        keys = array("q", [0]) * (self.mask + 1)
        ranks = array("i", [0]) * (self.mask + 1)
        merged = array("i", [0]) * (self.mask + 1)
        for rank, pair in enumerate(merges):
            left, right = pair.split(" ", 1) if isinstance(pair, str) else pair
            key = (self.vocab[left] << 32) + self.vocab[right] + 1
            slot = ((key >> 32) * 2654435761 ^ (key & 0xFFFFFFFF) * 2246822519) & self.mask
            while keys[slot]:
                slot = (slot + 1) & self.mask
            keys[slot], ranks[slot], merged[slot] = key, rank, self.vocab[left + right]

        self.keys = torch.frombuffer(keys, dtype=torch.int64).to(self.device)
        self.ranks = torch.frombuffer(ranks, dtype=torch.int32).to(self.device)
        self.merged = torch.frombuffer(merged, dtype=torch.int32).to(self.device)

        # PyTorch searches for CUDA headers even for this header-free NVRTC kernel.
        # Its bundled include directory is enough when the full toolkit is absent.
        previous_cuda_home = cpp_extension.CUDA_HOME
        try:
            if previous_cuda_home is None:
                cpp_extension.CUDA_HOME = str(Path(torch.__file__).resolve().parent)
            self.kernel = compile_kernel(KERNEL, "count_bpe_pieces")
        finally:
            cpp_extension.CUDA_HOME = previous_cuda_home

    def count(self, prompts):
        pieces = {}
        offsets = [0]
        token_ids = []
        groups = []
        base_counts = []
        for text in prompts:
            groups.append([])
            base_counts.append(0)
            spans = self.split_added.split(text) if self.split_added else [text]
            for span in spans:
                if not span:
                    continue
                if span in self.added:
                    base_counts[-1] += 1
                    continue
                if self.tokenizer.normalizer is not None:
                    span = self.tokenizer.normalizer.normalize_str(span)
                for piece, _ in self.tokenizer.pre_tokenizer.pre_tokenize_str(span):
                    cached = self.piece_counts.get(piece)
                    if cached is not None:
                        base_counts[-1] += cached
                    elif len(piece) <= 1:
                        base_counts[-1] += len(piece)
                    elif len(piece) > MAX_CUDA_PIECE:
                        # Bound CUDA kernel latency for unusually long single pieces.
                        base_counts[-1] += len(self.tokenizer.model.tokenize(piece))
                    else:
                        index = pieces.get(piece)
                        if index is None:
                            index = pieces[piece] = len(pieces)
                            token_ids.extend(self.vocab[character] for character in piece)
                            offsets.append(len(token_ids))
                        groups[-1].append(index)

        if not pieces:
            return base_counts
        torch = self.torch
        ids = torch.tensor(token_ids, dtype=torch.int32, device=self.device)
        boundaries = torch.tensor(offsets, dtype=torch.int32, device=self.device)
        counts = torch.empty(len(pieces), dtype=torch.int32, device=self.device)
        block = 128
        self.kernel(
            grid=((len(pieces) + block - 1) // block, 1, 1), block=(block, 1, 1),
            args=[ids, boundaries, self.keys, self.ranks, self.merged, self.mask, counts, len(pieces)],
        )
        lengths = counts.tolist()
        for piece, length in zip(pieces, lengths, strict=True):
            if len(self.piece_counts) >= MAX_CACHED_PIECES:
                break
            if len(piece) <= MAX_CACHED_PIECE_LENGTH:
                self.piece_counts[piece] = length
        return [
            base + sum(lengths[index] for index in group)
            for base, group in zip(base_counts, groups, strict=True)
        ]
