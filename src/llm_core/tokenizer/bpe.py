from collections import Counter
import regex as re
from pathlib import Path

class BPETokenizer:
    # That's a split pattern we will use for pre-tokenization process.
    # Using it in ``train`` function.
    # GPT-4 style regex: splits contractions, letter sequences, 1-3 digit numbers,
    # punctuation runs, newlines, and trailing/leading whitespace before BPE merges.
    _SPLIT_PATTERN = (
        r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{M}\p{N}]?+[\p{L}\p{M}]+|\p{N}{1,3}|"""
        r""" ?[^\s\p{L}\p{M}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )
    _COMPILED_PATTERN = re.compile(_SPLIT_PATTERN)

    def __init__(self):
        # Maps token_id to token_bytes (starts with all 256 raw byte values: 0..255)
        self.vocab: dict[int, bytes] = {b : bytes([b]) for b in range(256)}

        # Maps token_bytes to token_id (reverse lookup of self.vocab)
        self.inverse_vocab: dict[bytes, int] = {v:k for k , v in self.vocab.items()}

        # Dictionary of learned BPE merges ---> {(token_id_1, token_id_2): token_merged_id}
        self.bpe_merges: dict[tuple[int, int], int] = {}

        # Merge priority table used by BPE to combine characters into subwords.
        # Maps (token1, token2) -> rank, where lower numbers have higher priority:
        #   rank 0: ('e', 'r')  -> merged first
        #   rank 1: ('in', 'g') -> merged second
        # Pairs not in this dict are never merged.
        self.bpe_ranks: dict[tuple[int, int], int] = {}

        # Encoding special tokens: {"<|endoftext|>": 50256} - for example
        self.special_tokens: dict[str, int] = {}

        # Decoding special tokens: {50256: "<|endoftext|>"} - for example
        self.inverse_special_tokens: dict[int, str] = {}

    @classmethod
    def _pre_tokenize(cls, text: str):
        # Yield regex match objects for each pre-tokenized chunk in the input text.
        return cls._COMPILED_PATTERN.finditer(text)

    @staticmethod
    def _merge_pair(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
      """ Replace pair token ids with the combined new_id.
          Args:
            ids: Sequence of integer token IDs.
            pair: The two adjacent token IDs to merge.
            new_id: The new token ID that replaces the merged pair.

          Returns:
            A new tuple of token IDs with the pairs merged.
      """
      merged = []
      i = 0
      # Walk left-to-right; skip ahead by 2 whenever an adjacent match is merged.
      while i < len(ids):
          if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
              merged.append(new_id)
              i += 2
          else:
              merged.append(ids[i])
              i += 1
      return tuple(merged)

    def train(self, file_path: str | Path, vocab_size: int, special_tokens: list[str] | None = None):

      # Load the full training corpus from disk as UTF-8 text.
      with open(file_path, 'r', encoding="utf-8") as f:
          txt = f.read()

      #True if special_token exist , False if not
      special_tokens = special_tokens or []

      #number of merging steps that we walk through
      #to fill in the exit places in vocab size
      #that each place refer to one merge step and one new token_id
      num_merges = vocab_size - 256 - len(special_tokens)


      # Pre-tokenize text into chunks and count frequency of each unique byte-tuple chunk.
      pretoken = self._pre_tokenize(txt)

      word_freq = Counter(
          tuple(match.group().encode("utf-8"))
          for match in pretoken
      )

      # Iteratively find and merge the most frequent adjacent token pair.
      for idx in range (num_merges):
        pair_stats = Counter()
        for word, freq in word_freq.items():
          for i in range(len(word) - 1):
              pair_stats[(word[i], word[i + 1])] += freq

        # Stop early if no adjacent pairs remain to merge.
        if not pair_stats:
          break
        best_pair = max(pair_stats, key=pair_stats.get)
        new_token_id = 256 + idx

        # Record the merge rule, its priority rank, and the new combined byte sequence.
        self.bpe_merges[best_pair] = new_token_id
        self.bpe_ranks[best_pair] = idx
        merged_bytes = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
        self.vocab[new_token_id] = merged_bytes
        self.inverse_vocab[merged_bytes] = new_token_id

        # Apply the new merge across all unique word chunks in the frequency table.
        word_freq = Counter({
            self._merge_pair(word, best_pair, new_token_id): freq
            for word, freq in word_freq.items()
        })

      #Adding special token into vocab
      next_id = len(self.vocab)
      for sptoken in special_tokens:
          token_byte = sptoken.encode("utf-8")
          self.vocab[next_id] = token_byte
          self.inverse_special_tokens[token_byte] = next_id
          next_id += 1

    def encode(self, text: str) -> list[int]:
        ids = []
        # Pre-tokenize text, then merge pairs inside each chunk by lowest BPE rank.
        for match in self._pre_tokenize(text):
          word = tuple(match.group().encode("utf-8"))
          while len(word) >= 2:
              pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
              # Pick the pair that was learned earliest (lowest rank); stop if none are in bpe_ranks.
              best_pair = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
              if best_pair not in self.bpe_ranks:
                  break
              word = self._merge_pair(word, best_pair, self.bpe_merges[best_pair])
          ids.extend(word)
        return ids

    def decode(self, ids: list[int]) -> str:
        # Concatenate raw bytes for all token IDs and decode UTF-8 safely.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, token_model: str | Path) -> None:
        # Serialize learned merge rules (in merge order) and special tokens to JSON.
        data = {
            "merges": [[p[0], p[1], merged_id] for p, merged_id in self.bpe_merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(token_model, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, token_model: str | Path) -> "BPETokenizer":
        # Reconstruct vocabulary, merge table, ranks, and special tokens from a saved JSON file.
        with open(token_model, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls()
        for rank, (id1, id2, merged_id) in enumerate(data["merges"]):
            pair = (id1, id2)
            tokenizer.bpe_merges[pair] = merged_id
            tokenizer.bpe_ranks[pair] = rank
            merged_bytes = tokenizer.vocab[id1] + tokenizer.vocab[id2]
            tokenizer.vocab[merged_id] = merged_bytes
            tokenizer.inverse_vocab[merged_bytes] = merged_id

        for sptoken, token_id in data["special_tokens"].items():
            sp_bytes = sptoken.encode("utf-8")
            tokenizer.vocab[token_id] = sp_bytes
            tokenizer.inverse_vocab[sp_bytes] = token_id
            tokenizer.special_tokens[sptoken] = token_id

        return tokenizer
