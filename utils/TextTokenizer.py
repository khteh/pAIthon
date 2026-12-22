import numpy
import tensorflow as tf # TextVectorization runs its string operations on TensorFlow, whatever the Keras backend
from keras.layers import TextVectorization
from keras.utils import pad_sequences
from keras import ops
from utils.TermColour import bcolors

class TextTokenizer():
    """
    Word-level tokenizer: builds a vocabulary from texts, and turns texts into padded token ids.
    It is built on keras.layers.TextVectorization.

    Token ids:
        0                padding
        1                [UNK]: any word that is not in the vocabulary
        2, 3, ...        the words, the most frequent first

    Standardization, applied to every text before it is split into words on whitespace: by default, the text is converted to lowercase, and each punctuation
    character (all but the apostrophe), tab and newline is replaced by a space, so "end.Start" becomes two words and "don't" stays one.
    Both can be changed: lowercase=False keeps the case, and filters sets the characters to replace by a space.

    Where it runs: TextVectorization runs on TensorFlow even when Keras uses JAX or PyTorch. That suits preparing the data (before fit(), or
    inside a tf.data pipeline), but it can't run inside a compiled training step: tokenize the data first, and give the model the token ids.
    """
    _FILTERS: str = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
    _vectorizer: TextVectorization = None
    _vocabulary: list = None
    _ids: dict = None

    def __init__(self, max_tokens: int = None, filters: str = None, lowercase: bool = True):
        """
        Arguments:
            max_tokens (int): the largest vocabulary to keep, padding and [UNK] included: the max_tokens - 2 most frequent words get their own ids,
                              and the rarer words become [UNK]. None: keep every word.
            filters (str): the characters to replace by a space before splitting. None: all punctuation but the apostrophe, tab and newline.
                           Leave out characters that are part of words, such as [ and ] in tokens like [SOS].
            lowercase (bool): convert the texts to lowercase first. False keeps tokens like [SOS] uppercase.
        """
        # filters="" (an empty string) is still a valid choice of its own: "don't remove any characters". 
        # That's why the code checks is None rather than writing filters or self._FILTERS, which would treat an empty string like None and quietly bring back the default filters.
        filters = self._FILTERS if filters is None else filters
        # The characters to remove, as a character class of a TensorFlow (RE2) regular expression: every punctuation character escaped with a backslash
        pattern = "[" + "".join({"\t": "\\t", "\n": "\\n"}.get(c, "\\" + c) for c in filters) + "]"
        def standardize(texts):
            if lowercase:
                texts = tf.strings.lower(texts)
            return tf.strings.regex_replace(texts, pattern, " ") if filters else texts
        self._vectorizer = TextVectorization(max_tokens=max_tokens, standardize=standardize, split="whitespace", output_mode="int")

    @staticmethod
    def _Strings(texts) -> tf.Tensor:
        """
        The texts as a TensorFlow string tensor, encoded as UTF-8.
        Not a NumPy array: with a NumPy array, and Keras on a backend other than TensorFlow, TextVectorization converts the texts to ASCII bytes first,
        and fails on any other character ("RuntimeError: ascii" on "café"). A TensorFlow string tensor keeps it on TensorFlow's UTF-8 string operations.
        """
        return tf.constant([str(text) for text in texts], dtype=tf.string)

    def BuildVocabulary(self, texts):
        """
        Builds the vocabulary from texts: the words get ids in order of frequency, the most frequent first.
        Build it from the training texts only: words that only the validation or test texts have become [UNK], as they would in any new text.
        Arguments:
            texts: a list, NumPy array or pandas Series of strings
        """
        self._vectorizer.adapt(self._Strings(texts))
        self._vocabulary = [str(word) for word in self._vectorizer.get_vocabulary()]
        self._ids = {word: i for i, word in enumerate(self._vocabulary)}

    @property
    def VocabularySize(self) -> int:
        """
        The number of token ids, padding and [UNK] included: the input_dim of an Embedding layer
        """
        return len(self._vocabulary)

    def TokenId(self, word: str) -> int:
        """
        The token id of a word, as Encode() gives it: 1 ([UNK]) for a word that is not in the vocabulary
        """
        return self._ids.get(word, 1)

    def Encode(self, texts, length: int) -> numpy.ndarray:
        """
        Turns texts into token ids, padded or cut to length at the end ("post").
        Arguments:
            texts: a list, NumPy array or pandas Series of strings
            length (int): the number of token ids per text
        Returns:
            numpy.ndarray of int32, shape (number of texts, length): the token ids, 0 for padding
        """
        ids = ops.convert_to_numpy(self._vectorizer(self._Strings(texts))) # padded to the longest text
        return pad_sequences([row[row != 0] for row in ids], maxlen=length, padding="post", truncating="post").astype("int32")

    def Decode(self, ids) -> list:
        """
        Turns rows of token ids back into texts: the words of each row, joined by spaces, with the padding (0) left out.
        The text is the standardized one: lowercase (unless lowercase=False) and without the filtered characters.
        Arguments:
            ids: a 2-D array or list of token ids, one row per text
        Returns:
            list of str, one per row
        """
        return [" ".join(self._vocabulary[i] for i in row if i != 0) for row in numpy.asarray(ids)]

def TextTokenizerTests():
    print(f"\n=== {TextTokenizerTests.__name__} ===")
    texts = ["The cat sat on the mat.", "The dog sat, the cat ran!", "A bird flew.", "Don't run."]
    tokenizer = TextTokenizer()
    tokenizer.BuildVocabulary(texts)
    vocabulary = tokenizer._vocabulary
    words = lambda ids: [vocabulary[i] for i in ids if i != 0] # the words of a row of token ids, for the checks below
    print(f"Vocabulary ({tokenizer.VocabularySize}): {vocabulary}")
    assert vocabulary[:2] == ["", "[UNK]"], f"{bcolors.FAIL}Ids 0 and 1 should be padding and [UNK]: {vocabulary[:2]}{bcolors.DEFAULT}"
    assert vocabulary[2] == "the", f"{bcolors.FAIL}The most frequent word should get id 2: {vocabulary[2]}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}Ids 0 and 1 are padding and [UNK], and the most frequent word ('the', 4 times) gets id 2{bcolors.DEFAULT}")

    # Standardization: lowercase, punctuation removed, the apostrophe kept
    ids = tokenizer.Encode(["The CAT sat on the mat.", "Don't run."], length=6)
    print(f"Encode: {ids.tolist()}")
    assert words(ids[0]) == ["the", "cat", "sat", "on", "the", "mat"], f"{bcolors.FAIL}The text should be lowercase, without the punctuation: {words(ids[0])}{bcolors.DEFAULT}"
    assert words(ids[1]) == ["don't", "run"], f"{bcolors.FAIL}The apostrophe should be kept: {words(ids[1])}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}The texts are encoded lowercase, without the punctuation, and with the apostrophe kept: {words(ids[0])}, {words(ids[1])}{bcolors.DEFAULT}")

    # Non-ASCII characters
    accented = TextTokenizer()
    accented.BuildVocabulary(["Café crème was great.", "A naïve plot"])
    ids = accented.Encode(["Café crème was great."], length=4)[0]
    accented_words = [accented._vocabulary[i] for i in ids]
    assert accented_words == ["café", "crème", "was", "great"], f"{bcolors.FAIL}Non-ASCII words should be encoded: {accented_words}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}Non-ASCII words are encoded, lowercase: {accented_words}{bcolors.DEFAULT}")

    # A word that is not in the vocabulary
    ids = tokenizer.Encode(["The zebra sat"], length=3)[0]
    assert list(ids) == [2, 1, vocabulary.index("sat")], f"{bcolors.FAIL}An unknown word should be [UNK] (1): {ids}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}An unknown word ('zebra') becomes [UNK]: {ids}{bcolors.DEFAULT}")

    # Padding and cutting to the length, at the end
    ids = tokenizer.Encode(["the cat", "the cat sat on the mat"], length=4)
    print(f"Encode(length=4): {ids.tolist()}")
    assert ids.shape == (2, 4) and ids.dtype == numpy.int32, f"{bcolors.FAIL}Wrong shape or dtype: {ids.shape}, {ids.dtype}{bcolors.DEFAULT}"
    assert list(ids[0][2:]) == [0, 0], f"{bcolors.FAIL}The short text should be padded at the end: {ids[0]}{bcolors.DEFAULT}"
    assert words(ids[1]) == ["the", "cat", "sat", "on"], f"{bcolors.FAIL}The long text should be cut at the end: {words(ids[1])}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}Encode(length=4) pads the short text and cuts the long one, at the end{bcolors.DEFAULT}")

    # max_tokens: padding, [UNK] and the 2 most frequent words. One more "cat", so that it is the second most frequent word (3 times), ahead of "sat" (2)
    small = TextTokenizer(max_tokens=4)
    small.BuildVocabulary(texts + ["cat"])
    ids = small.Encode(["the cat ran"], length=3)[0]
    assert small.VocabularySize == 4 and list(ids) == [2, 3, 1], f"{bcolors.FAIL}max_tokens=4 should keep the 2 most frequent words: {small._vocabulary}, {ids}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}max_tokens=4 keeps padding, [UNK] and the 2 most frequent words: {small._vocabulary}; 'ran' becomes [UNK]: {ids}{bcolors.DEFAULT}")

    # Decode: ids back to words, without the padding
    ids = tokenizer.Encode(["The cat sat", "A zebra ran"], length=5)
    decoded = tokenizer.Decode(ids)
    assert decoded == ["the cat sat", "a [UNK] ran"], f"{bcolors.FAIL}Decode should give the words without the padding: {decoded}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}Decode turns the ids back into words, without the padding: {decoded}{bcolors.DEFAULT}")

    # TokenId: the id that Encode gives a word, 1 ([UNK]) for an unknown one
    assert tokenizer.TokenId("the") == 2 and tokenizer.TokenId("zebra") == 1, f"{bcolors.FAIL}TokenId should match Encode: {tokenizer.TokenId('the')}, {tokenizer.TokenId('zebra')}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}TokenId gives the same id as Encode: 'the' {tokenizer.TokenId('the')}, 'zebra' {tokenizer.TokenId('zebra')} ([UNK]){bcolors.DEFAULT}")

    # filters and lowercase: keep [ and ], and the case, so that tokens like [SOS] and [EOS] stay whole
    marked = TextTokenizer(filters='!"#$%&()*+,-./:;<=>?@\\^_`{|}~\t\n', lowercase=False)
    marked.BuildVocabulary(["[SOS] hello, world [EOS]", "[SOS] hello again [EOS]"])
    ids = marked.Encode(["[SOS] hello world [EOS]"], length=4)[0]
    assert marked.Decode([ids]) == ["[SOS] hello world [EOS]"] and marked.TokenId("[SOS]") == ids[0] and marked.TokenId("[EOS]") == ids[3], \
        f"{bcolors.FAIL}[SOS] and [EOS] should stay whole and uppercase: {marked._vocabulary}, {ids}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}With filters that keep [ and ], and lowercase=False, [SOS] and [EOS] stay whole: {marked.Decode([ids])}{bcolors.DEFAULT}")

if __name__ == "__main__":
    TextTokenizerTests()
