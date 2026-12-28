import json, numpy, re, string
from collections import Counter
from typing import NamedTuple

class SQuADExample(NamedTuple):
    question: str
    context: str # The paragraph which has the answer
    answers: list # The accepted answers. Training questions have one, test questions often several, from different people
    start: int # Where the first answer starts: context[start:start + len(answers[0])] == answers[0]

class SQuAD():
    """
    The [SQuAD 2.0 dataset](https://rajpurkar.github.io/SQuAD-explorer/), and the two scores used with it. Shared by the question answering modules, so that they
    train and are tested on exactly the same questions, and their scores can be compared.

    SQuAD, short for Stanford Question Answering Dataset, consists of real questions posed by humans on a set of Wikipedia articles, where the answer to each question
    is a part of the text of the article. SQuAD 2.0 adds 50,000 questions which have no answer in the text. They are left out here.

    SQuAD publishes only train-v2.0.json and dev-v2.0.json: its own test set is hidden. So 5% of the train-v2.0.json articles are the validation set,
    split by article so the same paragraph never appears in both, and dev-v2.0.json is the test set:

    Part        Articles  Questions with an answer
    train       420       82,229
    validation  22        4,592
    test        35        5,928
    """
    train: list = None
    validation: list = None
    test: list = None
    def __init__(self, path:str, validation_fraction:float = 0.05):
        articles = self._ReadArticles(f"{path}/train-v2.0.json")
        order = numpy.random.default_rng(0).permutation(len(articles)) # A fixed seed: the same split in every run and every module
        count = max(1, int(len(order) * validation_fraction))
        self.validation = self._Examples([articles[i] for i in order[:count]])
        self.train = self._Examples([articles[i] for i in order[count:]])
        self.test = self._Examples(self._ReadArticles(f"{path}/dev-v2.0.json"))
        print(f"SQuAD: {len(self.train)} training, {len(self.validation)} validation and {len(self.test)} test questions")

    @staticmethod
    def PrintScores(name:str, predictions: list, examples: list) -> tuple:
        """
        Prints and returns the two standard SQuAD scores of the predicted answers, as the mean over all the questions:
        - Exact match: 1 if the answer is right, 0 if not.
        - F1: also gives a part of the points if only some of the words are right. For "in September" instead of "September": precision 1/2, recall 1/1, F1 0.67.
        Where a question has several accepted answers, the one that gives the best score counts.
        """
        assert len(predictions) == len(examples), f"{len(predictions)} predictions for {len(examples)} questions"
        exact = numpy.mean([max(SQuAD._ExactMatch(prediction, answer) for answer in example.answers) for prediction, example in zip(predictions, examples)])
        f1 = numpy.mean([max(SQuAD._F1(prediction, answer) for answer in example.answers) for prediction, example in zip(predictions, examples)])
        print(f"{name}: {len(examples)} questions, exact match: {exact:.1%}, F1: {f1:.1%}")
        return exact, f1

    @staticmethod
    def _Words(text:str) -> list:
        """
        The words of an answer, without what the scores ignore: capitals, punctuation and the articles a, an and the. The same rules as SQuAD's official evaluation script.
        """
        text = "".join(c for c in text.lower() if c not in string.punctuation)
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    @staticmethod
    def _ExactMatch(prediction:str, answer:str) -> float:
        return float(SQuAD._Words(prediction) == SQuAD._Words(answer))

    @staticmethod
    def _F1(prediction:str, answer:str) -> float:
        predicted_words, answer_words = SQuAD._Words(prediction), SQuAD._Words(answer)
        if not predicted_words or not answer_words: # Nothing left of an answer such as "A"
            return float(predicted_words == answer_words)
        true_positives = sum((Counter(predicted_words) & Counter(answer_words)).values()) # The words in both, counted as often as they are in both
        if true_positives == 0:
            return 0.0
        # Precision = #True positives / (#True + #False positives) = #True positives / (#Total predicted positives)
        # Recall (TPR) = #True positives / (#True positives + #False negatives) = #True positives / (#Total actual positives) 
        precision = true_positives / len(predicted_words) # TP / (TP + FP)
        recall = true_positives / len(answer_words) # TP / (TP + FN)
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def _ReadArticles(path:str) -> list:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["data"]

    @staticmethod
    def _Examples(articles: list) -> list:
        return [SQuADExample(qa["question"], paragraph["context"], [answer["text"] for answer in qa["answers"]], qa["answers"][0]["answer_start"])
                for article in articles for paragraph in article["paragraphs"] for qa in paragraph["qas"] if qa["answers"] and not qa["is_impossible"]]
