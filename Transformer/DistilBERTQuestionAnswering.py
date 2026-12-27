import argparse, numpy, os
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
# The share of the GPU memory that JAX reserves. A training step with batch size 12 needs about 3.3 GB, more than the 3 GB that InitializeGPU's default of 0.75 gives on a 4 GB GPU.
# If it runs out of memory, use batch size 8, which needs about 2.5 GB.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
import keras_hub
from keras.callbacks import LambdaCallback
from keras.layers import Dense, Dropout, Flatten
from keras.losses import SparseCategoricalCrossentropy
from keras.models import Model, load_model
from keras.optimizers import Adam
from keras.utils import plot_model
from transformers import DistilBertTokenizerFast
from utils.GPU import InitializeGPU
from utils.SQuAD import SQuAD
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateTensorBoardCallback
PRESET = "distil_bert_base_en_uncased" # KerasHub's copy of distilbert-base-uncased. Downloaded on first use, then read from the cache.
"""
	                    QuestionAnswering.py	                        DistilBERTQuestionAnswering.py on SQuAD
How it answers	        writes the answer, one word piece after another	points to the first and last token of the answer in the text
What its loss measures	how well it predicts the next word piece	    how well it finds the two positions
Model	                your own Transformer, about 16 million weights	DistilBERT, about 66 million weights
Pretraining	            Custom 9,500 web texts	                        Wikipedia and thousands of books
Encoder 	            yes, 4 layers	                                yes, 6 layers
(reads the text and the question)
Decoder             	yes, 4 layers	                                none: two small layers point to the start and the end
(writes the answer, piece by piece)
Attention	            yes, 4 heads	                                yes, 12 heads
Position of each word	yes, calculated	                                yes, learned

The two scores:
These are the standard SQuAD scores. Both ignore capitals, punctuation and "a/an/the":
1. Exact match: the share of answers that are exactly right.
2. F1: gives part of the points if some of the words are right.

For example, if the right answer is "September":

Model's answer	Exact match	F1
"September"	    1	        1.00
"in September"	0	        0.67
"Africa"	    0	        0.00

Many test questions have several accepted answers. The best match counts.

                                            Exact match	F1	    Right answers
QuestionAnswering (from scratch)	        0.8%	    2.9%	about 47
DistilBERTQuestionAnswering (pretrained)	76.0%	    84.5%	about 4,505

Both example questions show the difference:
Question	                                                Right answer	From scratch	    DistilBERT
In what year did Lavoisier publish his work on combustion?	1777	        17th century	    1777
Who refused to act until Loudoun approved plans?	        Abercrombie	    The Great Britain	Abercrombie

DistilBERT:
Jane and Africa: "September" is right. The example in the class docstring now really works.
The garden puzzle: "The garden" is right too, although this model never trained on the puzzles. One example doesn't show that it can solve them in general.
"""
class DistilBERTQuestionAnswering():
    """
    The goal of *extractive* QA is to identify the portion of the text that contains the answer to a question. 
    For example, when tasked with answering the question 'When will Jane go to Africa?' given the text data 'Jane visits Africa in September', the question answering model will highlight 'September'.
    The model is a pretrained DistilBERT with two new Dense layers on top. They give every token two scores: one for being the first token of the answer, one for being the last.
    """
    _model_path: str = None
    _maxlen: int = None
    _overlap: int = 64 # Tokens that two neighbouring windows of a long text share: an answer cut by the end of one window is whole in the next
    _max_answer: int = 30 # The longest answer in tokens. 99.8% of the training answers are not longer
    _learning_rate: float = None
    _batch_size: int = None
    _tokenizer: DistilBertTokenizerFast = None
    _squad: SQuAD = None
    _circuit_breaker = None
    _model: Model = None
    def __init__(self, model_path:str, path:str, maxlen:int, learning_rate:float, batchsize:int):
        self._model_path = model_path
        self._maxlen = maxlen
        self._learning_rate = learning_rate
        self._batch_size = batchsize
        # The tokenizer must match the model. tokenizer/ holds the vocabulary of distilbert-base-uncased. This tokenizer only runs Python and Rust code, no PyTorch or TensorFlow.
        self._tokenizer = DistilBertTokenizerFast.from_pretrained("tokenizer/")
        self._squad = SQuAD(path)
        # val_f1 rather than val_loss: val_loss rises as soon as the model gets overconfident, even if its answers still get better. See NameEntityRecognition
        self._circuit_breaker = CreateCircuitBreakerCallback("val_f1", "max", 1)
        if self._model_path and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._model = load_model(self._model_path)

    def BuildTrainModel(self, epochs:int, retrain: bool = False):
        """
        Fine-tunes the pretrained DistilBERT, and saves the model. Uses the saved model instead if there is one, unless retrain is True.
        """
        print(f"\n=== {self.BuildTrainModel.__name__} ===")
        new_model: bool = retrain or not self._model # retrain: start again from the pretrained weights, not from the saved model
        if new_model:
            backbone = keras_hub.models.DistilBertBackbone.from_preset(PRESET)
            assert backbone.vocabulary_size == self._tokenizer.vocab_size, f"The model has {backbone.vocabulary_size} tokens, the tokenizer {self._tokenizer.vocab_size}"
            x = Dropout(0.1)(backbone.output) # (batch, #tokens, 768)
            # Flatten: (batch, #tokens, 1) -> (batch, #tokens). The "classes" of each output are the positions of the tokens
            start = Flatten(name="start")(Dense(1, dtype="float32", name="start_scores")(x))
            end = Flatten(name="end")(Dense(1, dtype="float32", name="end_scores")(x))
            self._model = Model(backbone.input, {"start": start, "end": end}, name="DistilBERTQuestionAnswering")
            self._model.compile(optimizer=Adam(self._learning_rate), loss={name: SparseCategoricalCrossentropy(from_logits=True) for name in ("start", "end")},
                                loss_weights={"start": 0.5, "end": 0.5}, metrics={"start": ["accuracy"], "end": ["accuracy"]})
            history = self._model.fit(*self._Encode(self._squad.train), validation_data=self._Encode(self._squad.validation), epochs=epochs, batch_size=self._batch_size,
                                      callbacks=[LambdaCallback(on_epoch_end=self._AddF1), CreateTensorBoardCallback("DistilBERTQuestionAnswering"), self._circuit_breaker]) # _AddF1 first: the others read its result
            PlotModelHistory("DistilBERT Question Answering", history)
            self._model = Model(self._model.input, self._model.output, name="DistilBERTQuestionAnswering") # The same layers, without Adam's state, which would make the file 3 times larger
            if self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")
        self._model.summary()
        plot_model(self._model, to_file="output/DistilBERTQuestionAnswering.png", show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=True, show_layer_activations=True)

    def _AddF1(self, epoch:int, logs:dict):
        """
        Runs after each epoch: adds val_exact_match and val_f1, the two SQuAD scores of the validation questions.
        """
        print() # Ends the line of the progress bar
        logs["val_exact_match"], logs["val_f1"] = self._Score("Validation", self._squad.validation)

    def Evaluate(self):
        """
        The two standard SQuAD scores of the answers to all the test questions. See SQuAD.PrintScores(). QuestionAnswering answers the same questions.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        self._Score("DistilBERTQuestionAnswering, pretrained", self._squad.test)
        for example in (self._squad.test[1234], self._squad.test[5678]): # QuestionAnswering prints its answers to these two as well
            self.Predict(example.context, example.question)
            print(f"Right: {example.answers[0]}")

    def _Score(self, name:str, examples:list):
        return SQuAD.PrintScores(name, self._FindAnswers([example.context for example in examples], [example.question for example in examples]), examples)

    def Predict(self, text:str, question:str) -> str:
        answer = self._FindAnswers([text], [question])[0]
        print(f"\nText: {text}\nQuestion: {question}\nAnswer: {answer}")
        return answer

    def _FindAnswers(self, texts, questions) -> list:
        """
        Returns the answer to each question: the part of its text from token i to token j with the highest start score of i + end score of j,
        where j is not before i, and the answer has at most _max_answer tokens. For a text in several windows, the best answer of all its windows.
        """
        x, encoding = self._Tokenize(texts, questions)
        scores = self._model.predict(x, batch_size=self._batch_size, verbose=0)
        allowed = numpy.triu(numpy.ones((self._maxlen, self._maxlen), dtype=bool)) & ~numpy.triu(numpy.ones((self._maxlen, self._maxlen), dtype=bool), self._max_answer) # [i, j]: i <= j < i + _max_answer
        best = numpy.full(len(texts), -numpy.inf)
        answers = [""] * len(texts)
        for window, n in enumerate(encoding["overflow_to_sample_mapping"]):
            in_text = numpy.array([sequence == 0 for sequence in encoding.sequence_ids(window)]) # Not the question, [CLS], [SEP] or the padding
            total = numpy.where(allowed & in_text[:, None] & in_text[None, :], scores["start"][window][:, None] + scores["end"][window][None, :], -numpy.inf) # total[i, j]: the answer goes from token i to token j
            i, j = numpy.unravel_index(total.argmax(), total.shape)
            if total[i, j] > best[n]:
                best[n] = total[i, j]
                answers[n] = texts[n][encoding["offset_mapping"][window][i][0]:encoding["offset_mapping"][window][j][1]]
        return answers

    def _Tokenize(self, texts, questions):
        """
        Joins each text and its question: [CLS] text [SEP] question [SEP]. A text that makes this longer than maxlen tokens is cut into several overlapping windows, each with the whole question.
        Returns the model's input, and the tokenizer's output.
        """
        encoding = self._tokenizer(list(texts), list(questions), truncation="only_first", padding="max_length", max_length=self._maxlen, stride=self._overlap,
                                   return_overflowing_tokens=True, return_offsets_mapping=True)
        # padding_mask: 1 for the tokens, 0 for the padding, which the attention layers then ignore
        return {"token_ids": numpy.array(encoding["input_ids"], "int32"), "padding_mask": numpy.array(encoding["attention_mask"], "int32")}, encoding

    def _Encode(self, examples: list):
        """
        Returns the model's input, and the positions of the first and the last token of each answer. Only the windows which have the whole answer.
        """
        inputs, starts, ends = {"token_ids": [], "padding_mask": []}, [], []
        for i in range(0, len(examples), 5000): # In parts: the tokenizer's output for all the training questions at once takes several GB of memory
            part = examples[i:i + 5000]
            x, encoding = self._Tokenize([example.context for example in part], [example.question for example in part])
            windows = []
            for window, n in enumerate(encoding["overflow_to_sample_mapping"]):
                first = part[n].start # The first and the last character of the answer
                last = first + len(part[n].answers[0]) - 1
                start, end = (encoding.char_to_token(window, place, sequence_index=0) for place in (first, last)) # None: not in this window
                if start is not None and end is not None:
                    windows.append(window)
                    starts.append(start)
                    ends.append(end)
            for name, value in x.items():
                inputs[name].append(value[windows])
        print(f"{len(examples)} questions: {len(starts)} windows of {self._maxlen} tokens with the answer")
        return {name: numpy.concatenate(values) for name, values in inputs.items()}, {"start": numpy.array(starts, "int32"), "end": numpy.array(ends, "int32")}

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Extractive question answering with DistilBERT')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    InitializeGPU()
    qa = DistilBERTQuestionAnswering("models/DistilBERTQuestionAnswering.keras", "data/SQuAD", 256, 3e-5, 12)
    qa.BuildTrainModel(5, args.retrain)
    qa.Evaluate()
    qa.Predict('Jane visits Africa in September', 'When will Jane go to Africa?')
    qa.Predict('The hallway is south of the garden. The garden is south of the bedroom.', 'What is south of the bedroom?')
    qa.Predict('The arctic is north of Singapore. Singapore is north of the antarctica. Japan is east of Singapore. Hawaii is west of Singapore', 'What is in the middle?')
