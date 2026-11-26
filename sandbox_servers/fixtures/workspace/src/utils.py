"""Text helpers."""


def normalise_title(title):
    return " ".join(title.strip().split()).title()


def tokenize(text):
    out = []
    for word in text.lower().split():
        word = word.strip(".,;:!?()[]{}")
        if word:
            out.append(word)
    return out


def chunk(items, size):
    result = []
    for i in range(0, len(items), size):
        result.append(items[i : i + size])
    return result
