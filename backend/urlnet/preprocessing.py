
import re
import json
from collections import Counter


class URLPreprocessor:

    def __init__(
        self,
        max_char_length=200,
        max_word_length=50,
        max_word_vocab_size=50000,
        min_word_frequency=2
    ):
        self.max_char_length = max_char_length
        self.max_word_length = max_word_length
        self.max_word_vocab_size = max_word_vocab_size
        self.min_word_frequency = min_word_frequency

        self.char_vocab = {
            "<PAD>": 0,
            "<UNK>": 1
        }

        self.word_vocab = {
            "<PAD>": 0,
            "<UNK>": 1
        }

    def tokenize_chars(self, url):
        return list(str(url).lower())

    def tokenize_words(self, url):
        url = str(url).lower()
        return re.findall(r"[a-z0-9]+", url)

    def fit(self, urls):

        char_counter = Counter()
        word_counter = Counter()

        for url in urls:
            char_counter.update(self.tokenize_chars(url))
            word_counter.update(self.tokenize_words(url))

        # Build character vocabulary
        for char, _ in char_counter.most_common():
            if char not in self.char_vocab:
                self.char_vocab[char] = len(self.char_vocab)

        # Build limited word vocabulary
        for word, count in word_counter.most_common():

            if count < self.min_word_frequency:
                continue

            if len(self.word_vocab) >= self.max_word_vocab_size:
                break

            if word not in self.word_vocab:
                self.word_vocab[word] = len(self.word_vocab)

    def encode(self, tokens, vocabulary, max_length):

        encoded = [
            vocabulary.get(token, vocabulary["<UNK>"])
            for token in tokens[:max_length]
        ]

        encoded += [0] * (max_length - len(encoded))

        return encoded

    def transform(self, urls):

        char_sequences = []
        word_sequences = []

        for url in urls:

            chars = self.tokenize_chars(url)
            words = self.tokenize_words(url)

            char_sequences.append(
                self.encode(chars, self.char_vocab, self.max_char_length)
            )

            word_sequences.append(
                self.encode(words, self.word_vocab, self.max_word_length)
            )

        return char_sequences, word_sequences

    def save(self, path):

        data = {
            "char_vocab": self.char_vocab,
            "word_vocab": self.word_vocab,
            "max_char_length": self.max_char_length,
            "max_word_length": self.max_word_length,
            "max_word_vocab_size": self.max_word_vocab_size,
            "min_word_frequency": self.min_word_frequency
        }

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)

    @classmethod
    def load(cls, path):

        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        processor = cls(
            max_char_length=data["max_char_length"],
            max_word_length=data["max_word_length"],
            max_word_vocab_size=data.get("max_word_vocab_size", 50000),
            min_word_frequency=data.get("min_word_frequency", 2)
        )

        processor.char_vocab = data["char_vocab"]
        processor.word_vocab = data["word_vocab"]

        return processor
