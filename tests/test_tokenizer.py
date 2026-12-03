from pathlib import Path

import pytest

from llm_core.tokenizer import BPETokenizer


@pytest.fixture
def sample_corpus(tmp_path: Path) -> Path:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_text(
        "low lower lowest wider widest new newer newest\n"
        "low lower lowest low lower low\n"
        "the quick brown fox jumps over the lazy dog.\n"
        "the quick brown fox isn't lazy; it's fast!\n",
        encoding="utf-8",
    )
    return corpus_path


def test_initial_vocab_and_state():
    tok = BPETokenizer()

    assert len(tok.vocab) == 256
    assert len(tok.inverse_vocab) == 256
    for byte_val in range(256):
        assert tok.vocab[byte_val] == bytes([byte_val])
        assert tok.inverse_vocab[bytes([byte_val])] == byte_val

    assert tok.bpe_merges == {}
    assert tok.bpe_ranks == {}
    assert tok.special_tokens == {}
    assert tok.inverse_special_tokens == {}


def test_pre_tokenize_splits_text_chunks():
    text = "Hello, world! It's 2026.\nNext line"
    chunks = [m.group() for m in BPETokenizer._pre_tokenize(text)]

    assert "".join(chunks) == text
    assert "'s" in chunks
    assert "202" in chunks or "2026" not in chunks  # numbers are capped at 1-3 digits


def test_merge_pair_replaces_adjacent_tokens():
    assert BPETokenizer._merge_pair((1, 2, 3, 1, 2), (1, 2), 256) == (256, 3, 256)
    # Non-overlapping left-to-right merge on repeated tokens
    assert BPETokenizer._merge_pair((5, 5, 5), (5, 5), 256) == (256, 5)
    # Unmatched pair leaves sequence unchanged
    assert BPETokenizer._merge_pair((1, 2, 3), (4, 5), 256) == (1, 2, 3)
    # Empty input
    assert BPETokenizer._merge_pair((), (1, 2), 256) == ()


def test_train_learns_merges_and_grows_vocab(sample_corpus: Path):
    tok = BPETokenizer()
    vocab_size = 280
    tok.train(sample_corpus, vocab_size=vocab_size)

    expected_merges = vocab_size - 256
    assert len(tok.bpe_merges) == expected_merges
    assert len(tok.bpe_ranks) == expected_merges
    assert len(tok.vocab) == vocab_size

    for rank, (pair, merged_id) in enumerate(tok.bpe_merges.items()):
        assert tok.bpe_ranks[pair] == rank
        assert merged_id == 256 + rank
        expected_bytes = tok.vocab[pair[0]] + tok.vocab[pair[1]]
        assert tok.vocab[merged_id] == expected_bytes
        assert tok.inverse_vocab[expected_bytes] == merged_id


def test_train_stops_early_when_no_pairs_left(tmp_path: Path):
    tiny_corpus = tmp_path / "tiny.txt"
    tiny_corpus.write_text("ab", encoding="utf-8")

    tok = BPETokenizer()
    tok.train(tiny_corpus, vocab_size=300)

    # Only one merge is possible for "ab" -> (97, 98)
    assert len(tok.bpe_merges) == 1
    assert len(tok.vocab) == 257


@pytest.mark.parametrize(
    "text",
    [
        "",
        "low lower lowest",
        "the quick brown fox isn't lazy; it's fast!\n",
        "Numbers: 123456 and symbols !@#$%",
        "UTF-8 test: café, مرحبا, 🚀",
    ],
)
def test_encode_decode_roundtrip(sample_corpus: Path, text: str):
    tok = BPETokenizer()
    tok.train(sample_corpus, vocab_size=280)

    ids = tok.encode(text)
    assert all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == text


def test_encode_compresses_frequent_patterns(sample_corpus: Path):
    tok = BPETokenizer()
    tok.train(sample_corpus, vocab_size=280)

    text = "low lower lowest the quick brown fox"
    ids = tok.encode(text)
    assert len(ids) < len(text.encode("utf-8"))


def test_train_with_special_tokens(sample_corpus: Path):
    tok = BPETokenizer()
    specials = ["<|endoftext|>", "<|pad|>"]
    tok.train(sample_corpus, vocab_size=270, special_tokens=specials)

    assert len(tok.vocab) == 270
    assert b"<|endoftext|>" in tok.vocab.values()
    assert b"<|pad|>" in tok.vocab.values()


def test_save_and_load_roundtrip(sample_corpus: Path, tmp_path: Path):
    tok = BPETokenizer()
    tok.train(sample_corpus, vocab_size=275)

    model_path = tmp_path / "bpe_model.json"
    tok.save(model_path)
    loaded = BPETokenizer.load(model_path)

    assert loaded.bpe_merges == tok.bpe_merges
    assert loaded.bpe_ranks == tok.bpe_ranks
    assert loaded.vocab == tok.vocab

    text = "low lower lowest — it's fast!"
    assert loaded.encode(text) == tok.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
