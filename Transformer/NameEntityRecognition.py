import argparse, json, numpy, os
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
# The share of the GPU memory that JAX reserves. A training step with batch size 4 needs about 3.1 GB, more than the 3 GB that InitializeGPU's default of 0.75 gives on a 4 GB GPU.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
import keras_hub, pandas as pd
from keras.callbacks import LambdaCallback
from keras.layers import Dense, Dropout
from keras.losses import SparseCategoricalCrossentropy
from keras.models import Model, load_model
from keras.optimizers import Adam
from keras.utils import plot_model
from sklearn.metrics import classification_report, f1_score
from transformers import DistilBertTokenizerFast
from utils.GPU import InitializeGPU
from utils.Plots import PlotClassFrequency
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateTensorBoardCallback

"""
The two name entity recognition modules compared (Dec 2026):

                                        Sequence/LSTM_NameEntityRecognition.py                   Transformer/NameEntityRecognition.py
--------------------------------------  -------------------------------------------------------  ----------------------------------------------
Data                                    Kaggle: 47,958 separate sentences, mostly news           219 résumés
Training data                           33,570 sentences, 734,364 words                          177 résumés, 135,372 tokens
Training entities                       78,271                                                   2,706
Tags                                    8 types, as B- (begins) and I- (continues): 16 tags + O  10 types, 1 tag each: 10 tags + Empty
Neighbouring entities of the same type  Stay separate: B- marks where the next one begins        Come out as one
Outside any entity (test)               84.6% (O)                                                83.5% (Empty)
Model                                   Word embedding + bidirectional LSTM                      DistilBERT (6 transformer layers) + Dense
Weights                                 1.5 million, trained from scratch                        66.4 million, pretrained, then fine-tuned
Saved model                             18 MB, with Adam's state                                 266 MB, without Adam's state
Reads                                   Whole words split at spaces, case-sensitive              Word pieces and punctuation, lowercase only
Words not seen in training              All become the same unknown word                         Cut into known pieces, e.g. accent ##ure
Learning rate, batch size               0.001, 64                                                0.00001, 4
Early stopping, best epoch              Validation macro F1, patience 10                         Validation macro F1, patience 10
Best epoch / epochs run                 16 / 26                                                  35 / 45
Test accuracy                           96.2%                                                    93.1%
Test macro F1                           0.60 (0.46 when stopping by val_loss)                    0.67 (0.54 when stopping by val_loss)
Test micro F1                           0.82 (0.82 when stopping by val_loss)                    0.78 (0.77 when stopping by val_loss)
Weakest tags (F1)                       I-art 0.07, B-art 0.08, I-eve 0.16                       Years of Experience 0.15, Graduation Year 0.39

The scores can't show which model is better: the data and the tags are different. A fair test would train both on the same data.

The differences that matter
1. Pretraining: DistilBERT already knows a lot about English before it sees a résumé, which is why 177 are enough to reach 0.70. The LSTM learns every word from zero, so it needs its large dataset.
2. Unknown words: 
   - The LSTM turns every word it never saw in training into the same "unknown" token. That's 2.2% of the test words, but 6.7% of the words inside entities, because names are often rare.
     Of the test words that are part of an entity (their true tag isn't O), 6.7% never appeared in the training data. The LSTM turns each of those into the same "unknown" word.
   - DistilBERT cuts such a word into known pieces (accent + ##ure).
3. Neighbouring entities: here the LSTM module is better. Its tags mark where an entity begins (B-per) and continues (I-per), so two people in a row stay separate. In the résumé module they come out as one.
4. Punctuation: the LSTM module splits only at spaces, so your text must have them around punctuation: Miami , and not Miami,. DistilBERT's tokenizer handles this itself.
5. Label quality: the résumé annotations are inconsistent, as we saw with "Years of Experience". I haven't checked the quality of the Kaggle labels.

Which one is better?
Their scores can't answer that, because the data and the tags are different. A fair test would train DistilBERT on the Kaggle sentences and compare both on the same test set. I'd expect DistilBERT to win, at the cost of a slower and much larger model, but I haven't tested it.
As a rule: with little labelled data, use the pretrained model. With lots of data and a need for a small, fast model, the LSTM is reasonable.

Take "Sharon Floyd flew to Miami on Friday":

Words inside an entity: Sharon, Floyd, Miami, Friday
Words outside any entity (O): flew, to, on

These are the numbers for the test sentences:

Test words	How many	Never seen in training	Share
Inside an entity	24,061	about 1,600	6.7%
Outside any entity (O)	132,173	about 1,780	1.3%
All words	156,234	about 3,380	2.2%

So an entity word is about 5 times as likely to be unknown as an O word. That makes sense: O words are mostly common ones like "to", "on" and "said", which the training data is full of. Entity words are often names, and there are always names that the training data doesn't have.

Why it matters: the entity words are exactly the ones the model has to find. Suppose "Floyd" isn't in the training data. The LSTM then sees:

Sharon [unknown] flew to Miami on Friday

It can still guess the tag from the words around it, since "Sharon" before and "flew" after suggest a person. But the word itself no longer tells it anything.

DistilBERT doesn't have this problem to the same degree. It cuts a word it doesn't know into smaller pieces that it does know, so some information about the word remains.
"""

PRESET = "distil_bert_base_en_uncased" # KerasHub's copy of distilbert-base-uncased. Downloaded on first use, then read from the cache.
EMPTY = "Empty" # The tag of the tokens outside every entity

class NameEntityRecognition():
    """
    Finds the entities (name, companies, skills, ...) in a résumé: a pretrained DistilBERT with a new Dense layer on top, which gives every token one tag.

    Entity: a piece of the text that means something specific, such as a person's name or a company. It can be one word or several. A person marked these by hand in the file. 
            This text has three: "Abhishek Jha", "Application Development Associate" and "Accenture".
    Tag: the category of an entity. There are 10: Name, Designation (job title), Companies worked at, Skills, Degree, College Name, Graduation Year, Location, Email Address and Years of Experience. 
         The module adds an 11th, "Empty", for text that isn't in any entity.
    Token: the small pieces that the tokenizer cuts the text into, because DistilBERT reads tokens, not words. A common word is one token. 
           A rarer word is cut into several, where ## means "continues the previous token". A punctuation mark is a token too.

    Here is how the three fit together with the first example in data/ner.json ("Abhishek Jha Application Development Associate - Accenture"):

    Entity                             Its tokens                         Tag of each token
    Abhishek Jha                       ab ##his ##he ##k j ##ha           Name
    Application Development Associate  application development associate  Designation
    (none)                             -                                  Empty
    Accenture                          accent ##ure                       Companies worked at

    So this text has 3 entities, but 12 tokens, and each token has exactly one tag.    
    """
    _path: str = None
    _model_path: str = None
    _maxlen: int = None
    _learning_rate: float = None
    _batch_size: int = None
    _tokenizer: DistilBertTokenizerFast = None
    _tags: list = None # The tag of each id
    _train = None
    _validation = None
    _test = None
    _circuit_breaker = None
    _model: Model = None
    def __init__(self, model_path:str, path:str, maxlen:int, learning_rate:float, batchsize:int):
        self._path = path
        self._model_path = model_path
        self._maxlen = maxlen
        self._learning_rate = learning_rate
        self._batch_size = batchsize
        # The tokenizer must match the model. tokenizer/ holds the vocabulary of distilbert-base-uncased. This tokenizer only runs Python and Rust code, no PyTorch or TensorFlow.
        self._tokenizer = DistilBertTokenizerFast.from_pretrained("tokenizer/")
        self._PrepareData()
        # val_macro_f1 rather than val_loss: the loss is mostly about the frequent Empty and Skills tokens, and rises as soon as the model gets overconfident, even if its answers stay as good.
        self._circuit_breaker = CreateCircuitBreakerCallback("val_macro_f1", "max", 10)
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._model = load_model(self._model_path) # https://github.com/tensorflow/tensorflow/issues/102475

    def BuildTrainModel(self, epochs:int, retrain: bool = False):
        """
        Fine-tunes the pretrained DistilBERT, and saves the model. Loads the saved model instead if there is one, unless retrain is True.
        """
        print(f"\n=== {self.BuildTrainModel.__name__} ===")
        new_model: bool = retrain or not self._model # retrain: start again from the pretrained weights, not from the saved model
        if new_model:
            backbone = keras_hub.models.DistilBertBackbone.from_preset(PRESET)
            assert backbone.vocabulary_size == self._tokenizer.vocab_size, f"The model has {backbone.vocabulary_size} tokens, the tokenizer {self._tokenizer.vocab_size}"
            x = Dropout(0.1)(backbone.output) # (batch, maxlen, 768)
            logits = Dense(len(self._tags), dtype="float32", name="tags")(x) # (batch, maxlen, #tags)
            self._model = Model(backbone.input, logits, name="NameEntityRecognition")
            # "mean_with_sample_weight": the mean over the real tokens only. The weights in _Encode are 0 for [CLS], [SEP] and the padding.
            self._model.compile(optimizer=Adam(self._learning_rate), loss=SparseCategoricalCrossentropy(from_logits=True, reduction="mean_with_sample_weight"), weighted_metrics=["accuracy"])
            history = self._model.fit(*self._train[:2], sample_weight=self._train[2], validation_data=self._validation, epochs=epochs, batch_size=self._batch_size,
                                    callbacks=[LambdaCallback(on_epoch_end=self._AddMacroF1), CreateTensorBoardCallback("NameEntityRecognition"), self._circuit_breaker]) # _AddMacroF1 first: the others read its result
            PlotModelHistory("Name Entity Recognition", history)
            self._model = Model(self._model.input, self._model.output, name="NameEntityRecognition")
            if self._model_path:
                self._model.save(self._model_path) # The same layers, without Adam's state, which would make the file 3 times larger
            print(f"Model saved to {self._model_path}.")
        # The model learns to predict the tag of each token. It never sees entities directly.
        self._model.summary()
        plot_model(self._model, to_file="output/NameEntityRecognition.png", show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=True, show_layer_activations=True)

    def Evaluate(self):
        """
        Counts correct tokens, not entities. That's why support is in tokens: "Abhishek Jha" adds 6 to the support of "Name", not 1.
        Precision, recall and F1 score of each tag, over the tokens of the test résumés. Most tokens are Empty, so accuracy alone says little:
        a model which answers Empty for every token already reaches the accuracy printed first.
        
        Accuracy: 93.1%. Always answering Empty: 83.5%
                            precision    recall  f1-score   support

               College Name      0.88      0.85      0.87       190
        Companies worked at      0.58      0.39      0.47       204
                     Degree      0.81      0.90      0.85       160
                Designation      0.82      0.69      0.75       176
              Email Address      0.71      0.84      0.77       618
            Graduation Year      0.44      0.35      0.39        40
                   Location      0.85      0.70      0.77        71
                       Name      0.84      1.00      0.91       102
                     Skills      0.83      0.81      0.82      1504
        Years of Experience      0.18      0.13      0.15        15

                  micro avg      0.79      0.78      0.78      3080
                  macro avg      0.69      0.67      0.67      3080
               weighted avg      0.78      0.78      0.78      3080

        support is the number of test tokens whose true tag is the one in that row. It comes from the annotations, so it says nothing about how well the model did, and it's the same whatever the model predicts.
        "Empty" tag is left out of the "support" count.
        For example, the row for "Years of Experience" has a support of 15: only 15 tokens in the 21 test résumés really have that tag.
        It tells you two things:
        1. How far to trust the row: with a support of 15, one token more or less changes the recall by 1/15, almost 7 percentage points. 
           With "Skills" and its support of 1,504, one token changes almost nothing.
        2. What recall is a share of: recall = correctly tagged tokens / support. If the model finds 12 of those 15 tokens, recall is 12/15 = 0.80.

        Row           How it's calculated
        micro avg     counts all the tokens together, so "Skills" (about half of the 3,080) dominates
        macro avg     the plain mean of the 10 tags, so the rare "Years of Experience" counts as much as "Skills"
        weighted avg  the mean of the 10 tags, each weighted by its support

        macro avg: every tag counts the same, however rare it is.
        weighted avg: every tag counts in proportion to its support, so tags with many tokens count more.

        Here is an example with only two tags and made-up F1 scores:

        Tag                  F1 score  Support
        Skills               0.90        1,504
        Years of Experience  0.20           15

        macro avg = (0.90 + 0.20) / 2 = 0.55
        weighted avg = (0.90 × 1,504 + 0.20 × 15) / (1,504 + 15) = 1,356.6 / 1,519 = 0.89

        The model is good at Skills and bad at Years of Experience. The weighted average hardly shows the problem, because Years of Experience has only 15 of the 1,519 tokens. 
        The macro average drops to 0.55, because that tag is half of the average.

        So they answer different questions:
        1. weighted avg: how well does the model do on a typical entity token? Mostly the frequent tags decide this.
        2. macro avg: how well does the model do on a typical tag, including the rare ones?

        Comparing them is useful too. If macro is much lower than weighted, the model is weak on the rare tags. If they are close, rare and frequent tags do about equally well.
        For this module, look at macro avg first, since we want all 10 tags found, not only Skills. But it's also the less steady number: a few tokens of a rare tag can move it noticeably, as with the 15 of Years of Experience.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        truth, predictions = self._PredictTags(self._test)
        print(f"Accuracy: {(predictions == truth).mean():.1%}. Always answering {EMPTY}: {(truth == 0).mean():.1%}")
        print(classification_report(truth, predictions, labels=range(1, len(self._tags)), target_names=self._tags[1:], zero_division=0))

    def Predict(self, text:str) -> list:
        """
        Goes back from tokens to entities: neighbouring words with the same tag are joined, so you see Name: Abhishek Jha instead of six pieces.
        Returns the entities in the text, as a list of (tag, words). Neighbouring words with the same tag make one entity.
        """
        print(f"\n=== {self.Predict.__name__} ===")
        print(f"text: {text}")
        x, encoding = self._Tokenize([text])
        predictions = self._model.predict(x, batch_size=self._batch_size, verbose=0).argmax(axis=-1)
        entities = [] # [tag, start, end]
        previous = EMPTY
        for window, offsets in enumerate(encoding["offset_mapping"]):
            word = None
            for token, word_id in enumerate(encoding.word_ids(window)):
                if word_id is None: # [CLS], [SEP] and padding
                    continue
                start, end = offsets[token]
                if word_id == word: # Another piece of the same word: it follows the tag of the first piece
                    if previous != EMPTY:
                        entities[-1][2] = end
                    continue
                word = word_id
                tag = self._tags[predictions[window, token]]
                if tag != EMPTY and tag == previous:
                    entities[-1][2] = end
                elif tag != EMPTY:
                    entities.append([tag, start, end])
                previous = tag
        entities = [(tag, text[start:end]) for tag, start, end in entities]
        for tag, words in entities:
            print(f"{tag}: {words}")
        return entities

    def _PredictTags(self, data):
        """
        Returns the true and the predicted tag ids of the real tokens, i.e. without [CLS], [SEP] and the padding.
        """
        x, y, weights = data
        real = weights > 0
        return y[real], self._model.predict(x, batch_size=self._batch_size, verbose=0).argmax(axis=-1)[real]

    def _AddMacroF1(self, epoch:int, logs:dict):
        """
        Runs after each epoch: adds val_macro_f1, the mean F1 score of the tags over the validation tokens, without Empty. Every tag counts the same, however rare it is.
        val_macro_f1 rather than val_loss: the loss is mostly about the frequent Empty and Skills tokens, and rises as soon as the model gets overconfident, even if its answers stay as good.

        Accuracy and F1 only look at which tag the model picks. The loss also looks at how sure it is, and it punishes being sure and wrong very heavily.
        For each token, the loss is -ln(p), where p is the probability the model gives to the true tag.

        Now take 10 validation tokens, with made-up numbers. In both epochs, the model gets the same 9 right and the same 1 wrong:
                                                         Epoch 4                        Epoch 14
        The 9 right tokens: probability of the true tag  0.80                           0.99
        The 1 wrong token: probability of the true tag   0.20                           0.001
        Accuracy                                         9/10 = 90%                     9/10 = 90%
        Loss                                             (9 × 0.22 + 1.61) / 10 = 0.36  (9 × 0.01 + 6.91) / 10 = 0.70

        The answers are identical, but the loss has almost doubled. The model became surer of everything, including its mistake. 
        The 9 right tokens gain only about 0.2 each, while the wrong one costs 5.3 more.

        Why it becomes overconfident: by then, the model gets nearly all the training tokens right. The only way left to lower the training loss is to push those probabilities closer to 1. 
                                      It then gives equally extreme probabilities on résumés it has never seen, even where it's wrong.

        Predict() only uses the tag with the highest probability, so for this module the answers matter more. That's why I switched to the macro F1. 
        If really want to use the probabilities themselves, e.g. to show only entities the model is at least 90% sure of, then val_loss would be the better choice.

        probability of the true tag: For every token, the model doesn't output one tag. It outputs a probability for each of the 11 tags, and they add up to 1. The tag with the highest probability is its answer.
                                    The true tag is the correct one, from the annotations. So "probability of the true tag" means: how much probability did the model give to the correct tag?
        The loss calculations in the table:
                                   p      -ln(p)
        Epoch 4, a right token     0.80   0.22
        Epoch 4, the wrong token   0.20   1.61
        Epoch 14, a right token    0.99   0.01
        Epoch 14, the wrong token  0.001  6.91

        If p is 1, the loss is 0: the model was completely sure of the correct tag. The closer p gets to 0, the larger the loss.

        the average of the 10 tokens:
        Epoch 4:
        (9 × 0.22  +  1 × 1.61) / 10
        = (1.98 + 1.61) / 10
        = 3.59 / 10
        = 0.36

        Epoch 14:
        (9 × 0.01  +  1 × 6.91) / 10
        = (0.09 + 6.91) / 10
        = 7.00 / 10
        = 0.70

                         Loss at epoch 4  Loss at epoch 14  Change
        One right token  0.22             0.01              0.22 - 0.01 = 0.21 lower
        The wrong token  1.61             6.91              6.91 - 1.61 = 5.30 higher

        So one very confident mistake can outweigh many right answers. Here it cancels the improvement of about 25 right tokens (5.30 / 0.21).
        """
        truth, predictions = self._PredictTags(self._validation)
        logs["val_macro_f1"] = f1_score(truth, predictions, labels=range(1, len(self._tags)), average="macro", zero_division=0)

    def _PrepareData(self):
        """
        Splits the résumés into 80% training, 10% validation and 10% test, the same way in every run:

        Part        Résumés  Windows of 512 tokens  Real tokens  Used for
        Training    177      354                    135,372      fit
        Validation  21       49                     20,693       val_macro_f1 after each epoch: early stopping, and picking the best epoch
        Test        21       46                     18,707       only Evaluate(), after training

        Total: this adds up to 219 résumés, not 220, because one résumé is in the file twice and only one copy is kept.
        No overlap: the split is made by résumé before cutting them into windows. Otherwise, one part of a résumé could be in training and another part in test, and the test score would look better than it really is.
        Small test set: with only 21 test résumés, the scores of the rare tags are rough. For example, "Years of Experience" has only 15 test tokens and "Graduation Year" 40, so a few tokens right or wrong change their F1 score a lot.
        """
        print(f"\n=== {self._PrepareData.__name__} ===")
        data = self._ReadAnnotations()
        self._tags = [EMPTY] + sorted({tag for _, entities in data for _, _, tag in entities}) # Sorted: the same tag has the same id in every run, which a saved model needs
        print(f"{len(data)} résumés, {sum(len(entities) for _, entities in data)} entities, tags: {self._tags}")
        order = numpy.random.default_rng(0).permutation(len(data))
        n = len(data) // 10
        self._test, self._validation, self._train = (self._Encode([data[i] for i in part]) for part in (order[:n], order[n:2 * n], order[2 * n:]))
        for name, (x, _, weights) in (("Training", self._train), ("Validation", self._validation), ("Test", self._test)):
            print(f"{name}: {len(weights)} windows of {self._maxlen} tokens, {int(weights.sum())} real tokens")
        _, y, weights = self._train
        tags = pd.Categorical.from_codes(y[weights > 0], self._tags)
        PlotClassFrequency(pd.get_dummies(tags), "Name Entity Recognition: tags of the training tokens", "Tokens with the tag", path="output/NameEntityRecognition_tags.png")

    def _ReadAnnotations(self) -> list:
        """
        Reads the entities: where each one starts and ends in the text, and its tag.
        Entity: a piece of the text that means something specific, such as a person's name or a company. It can be one word or several. A person marked these by hand in the file. 
                This text has three: "Abhishek Jha", "Application Development Associate" and "Accenture".
        Returns a list of (text, entities), with a (start, end, tag) for each entity: its characters are text[start:end].
        """
        data = {} # By text: one résumé is in the file twice, and must not be in both the training and the test data
        moved = 0
        for line in Path(self._path).read_text(encoding="utf-8").splitlines():
            resume = json.loads(line)
            text = resume["content"]
            entities = []
            for annotation in resume["annotation"]:
                point = annotation["points"][0]
                start, words = point["start"], point["text"]
                if not text.startswith(words, start):
                    # In 45 résumés, some positions are a few characters off. Take the nearest place that has the annotated words.
                    places = [i for i in range(len(text)) if text.startswith(words, i)]
                    if places:
                        start = min(places, key=lambda i: abs(i - start))
                        moved += 1
                end = start + len(words.rstrip())
                start += len(words) - len(words.lstrip())
                entities += [(start, end, tag) for tag in annotation["label"] if tag != "UNKNOWN"] # Only 2 entities are UNKNOWN
            data[text] = entities
        print(f"Corrected the position of {moved} entities")
        return list(data.items())

    def _Tokenize(self, texts: list):
        """
        Cuts the text into tokens.
        Token: the small pieces that the tokenizer cuts the text into, because DistilBERT reads tokens, not words. A common word is one token. 
               A rarer word is cut into several, where ## means "continues the previous token". A punctuation mark is a token too.
        Cuts each text into windows of maxlen tokens, the most that DistilBERT takes. More than half of the résumés are longer than one window.
        Returns the model's input, and the tokenizer's output.
        """
        encoding = self._tokenizer(texts, truncation=True, padding="max_length", max_length=self._maxlen, return_overflowing_tokens=True, return_offsets_mapping=True)
        # padding_mask: 1 for the tokens, 0 for the padding, which the attention layers then ignore
        return {"token_ids": numpy.array(encoding["input_ids"], "int32"), "padding_mask": numpy.array(encoding["attention_mask"], "int32")}, encoding

    def _Encode(self, data: list):
        """
        Gives each token the tag of the entity it lies in, or "Empty".

        Returns the model's input, the tag id of each token, and the weight of each token in the loss: 0 for [CLS], [SEP] and the padding, 1 for the others.

        The tokenizer cuts words into pieces, e.g. 'Bengaluru' into 'bengal' and '##uru', and splits off punctuation, so tokens can't be matched to tags by counting words.
        It also gives each token's position in the text: a token gets the tag of the entity whose characters it lies in.
        """
        x, encoding = self._Tokenize([text for text, _ in data])
        y = numpy.zeros_like(x["token_ids"]) # 0: Empty
        starts, ends = numpy.moveaxis(numpy.array(encoding["offset_mapping"]), -1, 0)
        weights = (ends > starts).astype("float32") # [CLS], [SEP] and the padding have the position (0, 0)
        for window, resume in enumerate(encoding["overflow_to_sample_mapping"]):
            for start, end, tag in data[resume][1]: # Where two entities overlap, the later one in the list wins
                y[window, (starts[window] >= start) & (ends[window] <= end) & (weights[window] > 0)] = self._tags.index(tag)
        return x, y, weights

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Name Entity Recognition in résumés with DistilBERT')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    InitializeGPU()
    ner = NameEntityRecognition("models/name_entity_recognition.keras", "data/ner.json", 512, 1e-5, 4)
    ner.BuildTrainModel(100, args.retrain)
    ner.Evaluate()
    ner.Predict("Manisha Bharti. 3.5 years of professional IT experience in Banking and Finance domain")
