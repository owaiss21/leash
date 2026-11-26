from src.utils import chunk, normalise_title, tokenize


def test_normalise_title():
    assert normalise_title("  weekly   sync ") == "Weekly Sync"


def test_tokenize():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_chunk():
    assert chunk([1, 2, 3], 2) == [[1, 2], [3]]
