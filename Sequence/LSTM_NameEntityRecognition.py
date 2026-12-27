import argparse, os, numpy
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data, and the string tensors that TextVectorization reads
from keras import ops, saving
from keras.callbacks import LambdaCallback
from keras.utils import plot_model, pad_sequences
from keras.models import Sequential, load_model
from keras.layers import Bidirectional, Dense, Input, LSTM, Embedding, TextVectorization, SpatialDropout1D
from keras.losses import SparseCategoricalCrossentropy
from keras.optimizers import Adam
from sklearn.metrics import classification_report, f1_score
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback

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

@saving.register_keras_serializable()
def masked_loss(y_true, y_pred):
    """
    Built-in accuracy metrics do not handle values which are to be ignored. For instance, the padded values.
    The model's prediction has 3 axes - (batch, #words, #classes)
    #words include padding to the longest sentence in the batch.
    #classes are the name entity tags.

    Calculate the masked sparse categorical cross-entropy loss.

    Parameters:
    y_true (tensor): True labels.
    y_pred (tensor): Predicted logits.
    
    Returns:
    loss (tensor): Calculated loss.
    """
    # Calculate the loss for each item in the batch. Remember to pass the right arguments, as discussed above!
    # The last layer of the model has no activation: it outputs raw logits, not probabilities, so from_logits=True. The loss applies log_softmax to them itself.
    loss_fn = SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)
    # Use the previous defined function to compute the loss
    print(f"y_true: {y_true.shape}, pred: {y_pred.shape}")
    return loss_fn(y_true,y_pred)

@saving.register_keras_serializable()
def masked_accuracy(y_true, y_pred):
    """
    Calculate masked accuracy for predicted labels.

    Parameters:
    y_true (tensor): True labels.
    y_pred (tensor): Predicted logits.

    Returns:
    accuracy (tensor): Masked accuracy.
    """
    # Calculate the loss for each item in the batch.
    # You must always cast the tensors to the same type in order to use them in training. Since you will make divisions, it is safe to use float32 data type.
    y_true = ops.cast(y_true, "float32")
    # Create the mask, i.e., the values that will be ignored
    mask = ops.not_equal(y_true, -1)
    mask = ops.cast(mask, "float32") 
    #print(f"y_true: {y_true}, y_pred: {y_pred}, mask: {mask}")   
    
    # Perform argmax to get the predicted values
    y_pred_class = ops.argmax(y_pred, axis=-1)
    y_pred_class = ops.cast(y_pred_class, "float32")
    #print(f"y_pred_class: {y_pred_class}")
    # Compare the true values with the predicted ones
    matches_true_pred  = ops.equal(y_true, y_pred_class)
    matches_true_pred = ops.cast(matches_true_pred , "float32") 
    #print(f"matches_true_pred: {matches_true_pred}")
    # Multiply the acc tensor with the masks
    matches_true_pred *= mask
    #print(f"matches_true_pred unmasked: {matches_true_pred}")
    # Compute masked accuracy (quotient between the total matches and the total valid values, i.e., the amount of non-masked values)
    masked_acc = ops.divide(ops.sum(matches_true_pred), ops.sum(mask))
    #print(f"accuracy: {masked_acc}\n")
    return masked_acc

class LSTM_NameEntityRecognition():
    """
    LSTM Name Entity Recognition using dataset from Kaggle. It has been preprocessed. The original data consists of 4 columns: the sentence number, the word, the part-of-speech of the word (not used in this module), and the tags.
    A few tags expected to be used in this module:
    * geo: geographical entity
    * org: organization
    * per: person 
    * gpe: geopolitical entity
    * tim: time indicator
    * art: artifact
    * eve: event
    * nat: natural phenomenon
    * O: filler word

    The `tag_map` is a dictionary that maps the tags to numbers. The prepositions in the tags mean:
    * I: Token is inside an entity.
    * B: Token begins an entity.

    Example:

    **"Sharon flew to Miami on Friday"**

    The tags would look like:

    Sharon B-per
    flew   O
    to     O
    Miami  B-geo
    on     O
    Friday B-tim

    There are three tokens beginning with B-, since there are no multi-token entities in the sequence. But Sharon's last name is added to the sentence:

    **"Sharon Floyd flew to Miami on Friday"**

    Sharon B-per
    Floyd  I-per
    flew   O
    to     O
    Miami  B-geo
    on     O
    Friday B-tim

    Output tags would change to show first "Sharon" as B-per, and "Floyd" as I-per, where I- indicates an inner token in a multi-token sequence.
    """
    _path:str = None
    _model_path:str = None
    _embedding_dim: int = None
    _train_sentences = None
    _train_labels = None
    _train_label_vector = None
    _train_dataset = None

    _val_sentences = None
    _val_labels = None
    _val_label_vector = None
    _val_dataset = None

    _test_sentences = None
    _test_labels = None
    _test_label_vector = None
    _test_dataset = None

    _sentence_vectorizer = None
    _vocab = None
    _tags = None
    _tag_map = None
    model = None
    _circuit_breaker = None
    _batch_size:int = None
    _learning_rate: float = None
    def __init__(self, path, model_path:str, embedding_dimension: int, learning_rate:float, batch_size:int):
        self._path = path
        self._model_path = model_path
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._embedding_dim = embedding_dimension
        self._PrepareData()
        # val_macro_f1 rather than val_loss: val_loss is lowest around epoch 6, before the model has learned the rare tags (artifacts, events, natural phenomena).
        # Not val_masked_accuracy either: it's mostly about the "O" tags, and barely moves
        self._circuit_breaker = CreateCircuitBreakerCallback("val_macro_f1", "max", 10)
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...") 
            self.model = load_model(self._model_path)
    
    def BuildTrainModel(self, epochs: int, retrain: bool = False):
        new_model = not self.model
        if not self.model:
            self.model = Sequential([
                Input(shape=(None,), dtype="int32"), # A sentence of any length: one token id per word. Not len(self._vocab), the vocabulary size
                Embedding(len(self._vocab)+1, self._embedding_dim, mask_zero = True),
                # During training, zeroes 30% of the embedding dimensions, the same ones at every word of a sentence, so the LSTM can't rely on any single dimension.
                # It passes the padding mask of mask_zero on to the LSTM. Not the LSTM's own recurrent_dropout: it makes Keras give up the fast cuDNN LSTM on the GPU
                SpatialDropout1D(0.3),
                # Reads each sentence both ways: one LSTM from the first word, one from the last, their outputs joined (2 x embedding_dim per word).
                # A word's tag often depends on the words after it: "White" is an organisation because "House" follows. A one-way LSTM only sees the words before.
                Bidirectional(LSTM(self._embedding_dim, return_sequences=True), name="BiLSTM"),
                Dense(len(self._tag_map)) # No activation: raw logits. masked_loss() applies log_softmax (from_logits=True); masked_accuracy() and Predict() only take the argmax, which the logits give directly
            ], name = 'NameEntityRecognition')
            self.model.compile(optimizer=Adam(self._learning_rate), 
                        loss = masked_loss,
                        metrics = [masked_accuracy])
            self.model.summary()
            plot_model(
                self.model,
                to_file="output/LSTM_NameEntityRecognition.png",
                show_shapes=True,
                show_dtype=True,
                show_layer_names=True,
                rankdir="TB",
                expand_nested=True,
                show_layer_activations=True)
        if new_model or retrain:
            tensorboard = CreateTensorBoardCallback("LSTM_NameEntityRecognition") # Create a new folder with current timestamp
            # https://github.com/tensorflow/tensorflow/issues/103397
            # The training sentences were never shuffled: fit(shuffle=True) is ignored for a tf.data.Dataset. Shuffle them here, with a new order every epoch.
            history = self.model.fit(self._train_dataset.shuffle(len(self._train_sentences), reshuffle_each_iteration=True).batch(self._batch_size),
                                        validation_data = self._val_dataset.batch(self._batch_size), shuffle=False, epochs = epochs, validation_freq=1, callbacks=[LambdaCallback(on_epoch_end=self._AddMacroF1), tensorboard, self._circuit_breaker]) # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
            PlotModelHistory("LSTM Name Entity Recognition", history)
            if self._model_path:
                self.model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")

    def Evaluate(self):
        """
        Accuracy, and the precision, recall and F1 score of each tag, over the words of the test sentences. Most words are O, so accuracy alone says little:
        a model which answers O for every word already reaches the accuracy printed next to the model's.

        The model's accuracy in test set is: 0.9622. Always answering O: 0.8460
                     precision    recall  f1-score   support

               B-art      0.12      0.06      0.08        66
               B-eve      0.42      0.27      0.33        37
               B-geo      0.86      0.83      0.85      5567
               B-gpe      0.96      0.95      0.95      2492
               B-nat      0.62      0.45      0.53        33
               B-org      0.71      0.71      0.71      3058
               B-per      0.80      0.75      0.77      2478
               B-tim      0.89      0.88      0.89      3105
               I-art      0.10      0.06      0.07        35
               I-eve      0.24      0.12      0.16        33
               I-geo      0.78      0.77      0.77      1022
               I-gpe      0.88      0.76      0.82        38
               I-nat      0.50      0.30      0.38        10
               I-org      0.79      0.75      0.77      2579
               I-per      0.88      0.78      0.83      2521
               I-tim      0.75      0.78      0.76       987

           micro avg      0.83      0.80      0.82     24061
           macro avg      0.64      0.58      0.60     24061
        weighted avg      0.83      0.80      0.82     24061

        support is the number of words in the test sentences whose true tag is the one in that row. It's the same column as in the résumé module, but this module counts whole words instead of tokens.
        For example:
        B-geo 5,567: in the 7,194 test sentences, 5,567 words are annotated as the beginning of a place.
        I-nat 10: only 10 words are annotated as the continuation of a natural phenomenon.
        24,061 in the average rows: all the words with a tag other than O. The test sentences have 156,234 words in total, and the other 132,173 are O, which the table leaves out.

        It comes from the annotations, not from the model. That's why the support column is identical in your two runs, although the model changed.
        It's useful in two ways:
        1. To see how many words were found: recall × support. For B-geo, 0.83 × 5,567 is about 4,620 words found. For I-nat, 0.30 × 10 = 3 words found.
        2. To see how far to trust a row: one more I-nat word found would raise its recall from 0.30 to 0.40. One more B-geo word would change nothing you can see. 
           So the scores of the rare tags are only rough.
        """
        # Convert the sentences into ids
        test_sentences_id = self._Vectorize(self._test_sentences)
        # Rename to prettify next function call
        y_true = self._test_label_vector
        y_pred = self.model.predict(test_sentences_id)
        real = y_true != -1 # -1: padding
        truth = y_true[real]
        predictions = y_pred.argmax(axis=-1)[real]
        print(f"The model's accuracy in test set is: {float(ops.convert_to_numpy(masked_accuracy(y_true,y_pred))):.4f}. Always answering O: {(truth == self._tag_map['O']).mean():.4f}")
        tags = [tag for tag in self._tags if tag != "O"]
        print(classification_report(truth, predictions, labels=[self._tag_map[tag] for tag in tags], target_names=tags, zero_division=0))

    def _AddMacroF1(self, epoch:int, logs:dict):
        """
        Runs after each epoch: adds val_macro_f1, the mean F1 score of the tags over the validation words, without O. Every tag counts the same, however rare it is.
        """
        predictions = self.model.predict(self._Vectorize(self._val_sentences), batch_size=self._batch_size, verbose=0).argmax(axis=-1)
        real = self._val_label_vector != -1 # -1: padding
        labels = [id for tag, id in self._tag_map.items() if tag != "O"]
        logs["val_macro_f1"] = f1_score(self._val_label_vector[real], predictions[real], labels=labels, average="macro", zero_division=0)

    def Predict(self, sentence:str):
        """
        Predict NER labels for a given sentence using a trained model.

        Parameters:
        sentence (str): Input sentence.
        model (keras.Model): Trained NER model.
        sentence_vectorizer (keras.layers.TextVectorization): Sentence vectorization layer.
        tag_map (dict): Dictionary mapping tag IDs to labels.

        Returns:
        predictions (list): Predicted NER labels for the sentence.
        """
        # Convert the sentence into ids: a batch of one sentence, shape (1, number of words), as the model expects batches
        sentence_vectorized = self._Vectorize([sentence])
        #print(f"sentence_vectorized: {sentence_vectorized.shape}")
        # Get the model output
        output = self.model.predict(sentence_vectorized)
        #print(f"output: {output.shape}")
        # Get the predicted labels for each token, using argmax function and specifying the correct axis to perform the argmax
        outputs = numpy.argmax(output, axis = -1)
        #print(f"outputs: {outputs.shape} {outputs}")
        # Next line is just to adjust outputs dimension. Since this function expects only one input to get a prediction, outputs will be something like [[1,2,3]]
        # so to avoid heavy notation below, let's transform it into [1,2,3]
        outputs = outputs[0] 
        #print(f"outputs: {outputs.shape} {outputs}")
        # Get a list of all keys, remember that the tag_map was built in a way that each label id matches its index in a list
        labels = list(self._tag_map.keys())
        #print(f"labels: {labels}")
        pred = [] 
        # Iterating over every predicted token in outputs list
        for tag_idx in outputs:
            #print(f"tag_idx: {tag_idx}")
            pred_label = labels[tag_idx]
            #print(f"pred_label: {pred_label}")
            pred.append(pred_label)
        #print(f"pred: {pred}")
        return pred
       
    def _PrepareData(self):
        """
        Frequent tags                  Words    Rare tags                    Words
        B-geo (place)                 26,343    B-art (artifact)               299
        B-tim (time)                  14,219    B-eve (event)                  240
        B-org (organization)          13,950    I-art                          232
        I-per                         12,220    I-eve                          185
        B-per (person)                11,980    B-nat (natural phenomenon)     137
        I-org                         11,540    I-gpe                          137
        B-gpe (geopolitical entity)   11,103    I-nat                           35
        I-geo                          5,236
        I-tim                          4,632
        Total                        111,223    Total                        1,265
                                     (98.9%)                                (1.1%)
        """
        self._train_sentences = self._load_data(f'{self._path}/large/train/sentences.txt')
        self._train_labels = self._load_data(f'{self._path}/large/train/labels.txt')

        self._val_sentences = self._load_data(f'{self._path}/large/val/sentences.txt')
        self._val_labels = self._load_data(f'{self._path}/large/val/labels.txt')

        self._test_sentences = self._load_data(f'{self._path}/large/test/sentences.txt')
        self._test_labels = self._load_data(f'{self._path}/large/test/labels.txt')
        self._get_sentence_vectorizer(self._train_sentences)
        self._tags = self._get_tags(self._train_labels)
        self._tag_map = self._make_tag_map(self._tags)
        self._train_label_vector = self._label_vectorizer(self._train_labels, self._tag_map)
        self._val_label_vector = self._label_vectorizer(self._val_labels, self._tag_map)
        self._test_label_vector = self._label_vectorizer(self._test_labels, self._tag_map)
        self._train_dataset = self._generate_dataset(self._train_sentences, self._train_labels, self._sentence_vectorizer)
        self._val_dataset = self._generate_dataset(self._val_sentences, self._val_labels,  self._sentence_vectorizer)
        self._test_dataset = self._generate_dataset(self._test_sentences, self._test_labels,  self._sentence_vectorizer)

    def _generate_dataset(self, sentences, labels, sentence_vectorizer):
        sentences_ids = self._Vectorize(sentences)
        labels_ids = self._label_vectorizer(labels, tag_map = self._tag_map)
        dataset = tf.data.Dataset.from_tensor_slices((sentences_ids, labels_ids))
        print(f"_tag_map: {len(self._tag_map)}, labels_ids: {labels_ids.shape}")
        return dataset
    
    def _get_sentence_vectorizer(self, sentences):
        """
        Create a TextVectorization layer for sentence tokenization and adapt it to the provided sentences.
        standardize parameter tells how the parser splits the sentences. By default, standardize = 'lower_and_strip_punctuation'. This may influence the NER task, since an upper case in the middle of a sentence may indicate an entity.
        Since the punctuations are also labelled, set standardize = None so everything will just be split into single tokens and mapped to a positive integer.

        Parameters:
        sentences (list of str): Sentences for vocabulary adaptation.

        Returns:
        sentence_vectorizer (keras.layers.TextVectorization): TextVectorization layer for sentence tokenization.
        vocab (list of str): Extracted vocabulary.
        """
        # Define TextVectorization object with the appropriate standardize parameter
        self._sentence_vectorizer = TextVectorization(standardize=None)
        # Adapt the sentence vectorization object to the given sentences
        self._sentence_vectorizer.adapt(self._Strings(sentences))
        # Get the vocabulary
        self._vocab = self._sentence_vectorizer.get_vocabulary()

    @staticmethod
    def _Strings(sentences) -> tf.Tensor:
        """
        The sentences as a TensorFlow string tensor, encoded as UTF-8.
        Not a NumPy array: with a NumPy array, and Keras on a backend other than TensorFlow, TextVectorization converts the sentences to ASCII bytes first,
        and fails on any other character, such as the "’" in "wouldn ’t". See utils/TextTokenizer.py
        """
        return tf.constant([str(sentence) for sentence in sentences], dtype=tf.string)

    def _Vectorize(self, sentences) -> numpy.ndarray:
        """
        The token ids of the sentences, padded with 0 to the longest one, as an int32 NumPy array
        """
        return ops.convert_to_numpy(self._sentence_vectorizer(self._Strings(sentences))).astype("int32")

    def _label_vectorizer(self, labels, tag_map):
        """
        Convert list of label strings to padded label IDs using a tag mapping.

        Parameters:
        labels (list of str): List of label strings.
        tag_map (dict): Dictionary mapping tags to IDs.
        Returns:
        label_ids (numpy.ndarray): Padded array of label IDs.
        """
        label_ids = [] # It can't be a numpy array yet, since each sentence has a different size

        ### START CODE HERE ### 
        #print(f"labels: {labels}")
        # Each element in labels is a string of tags so for each of them:
        for element in labels:
            #print(f"element: {element}")
            # Split it into single tokens. You may use .split function for strings. Be aware to split it by a blank space!
            tokens = element.strip().split()
            #print(f"tokens: {tokens}")
            # Use the dictionaty tag_map passed as an argument to the label_vectorizer function
            # to make the correspondence between tags and numbers. 
            element_ids = []

            for token in tokens:
                element_ids.append(tag_map[token])

            # Append the found ids to corresponding to the current element to label_ids list
            label_ids.append(element_ids)
            
        # Pad the elements
        label_ids = pad_sequences(label_ids, padding="post", value=-1)
        print(f"label_ids: {label_ids}")
        return label_ids
    
    def _get_tags(self, labels):
        tag_set = set() # Define an empty set
        for el in labels:
            for tag in el.split(" "):
                tag_set.add(tag)
        tag_list = list(tag_set) 
        tag_list.sort()
        return tag_list
    
    def _make_tag_map(self, tags):
        tag_map = {}
        for i,tag in enumerate(tags):
            tag_map[tag] = i 
        return tag_map    
    
    def _load_data(self, path:str):
        with open(path,'r') as file:
            data = numpy.array([line.strip() for line in file.readlines()])
        return data

def VerifyPaddingDoesNOTAffectAccuracy(ner: LSTM_NameEntityRecognition):
    """
    You will check now how padding does not affect the model's output. Of course the output dimension will change. If ten zeros are added at the end of the tensor, then the resulting output dimension will have 10 more elements (more specifically, 10 more arrays of length 17 each). 
    However, those are removed from any calculation further on, so it won't impact at all the model's performance and training.
    """
    print(f"\n=== {VerifyPaddingDoesNOTAffectAccuracy.__name__} ===")
    x = numpy.array([[545, 467, 896]]) # A batch of one sentence: the model expects batches and not single prediction arrays
    x_padded = numpy.array([[545, 467, 896, 0, 0, 0]])
    pred_x = ner.model(x)
    pred_x_padded = ner.model(x_padded)
    print(f'x shape: {pred_x.shape}\nx_padded shape: {pred_x_padded.shape}')
    assert numpy.allclose(pred_x, pred_x_padded[:,:3,:])
    # Verify both return the same loss and accuracy
    y_true = numpy.array([[16, 6, 12]])
    y_true_padded = numpy.array([[16,6,12,-1,-1,-1]]) # Remember you mapped the padded values to -1 in the labels
    assert numpy.allclose(masked_loss(y_true,pred_x), masked_loss(y_true_padded,pred_x_padded))
    assert numpy.allclose(masked_accuracy(y_true,pred_x), masked_accuracy(y_true_padded,pred_x_padded))
    print(f"masked_loss is the same: {numpy.allclose(masked_loss(y_true,pred_x), masked_loss(y_true_padded,pred_x_padded))}")
    print(f"masked_accuracy is the same: {numpy.allclose(masked_accuracy(y_true,pred_x), masked_accuracy(y_true_padded,pred_x_padded))}")    

def ModelValidationAndTest(ner: LSTM_NameEntityRecognition):
    print(f"\n=== {ModelValidationAndTest.__name__} ===")
    ner.Evaluate()
    sentence = "Peter Parker , the White House director of trade and manufacturing policy of U.S , said in an interview on Sunday morning that the White House was working to prepare for the possibility of a second wave of the coronavirus in the fall , though he said it wouldn ’t necessarily come"
    predictions = ner.Predict(sentence)
    for x,y in zip(sentence.split(' '), predictions):
        if y != 'O':
            print(f"{x}: {y}")

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='LSTM Name Entity Recognition')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()
    InitializeGPU()
    # def __init__(self, path, model_path:str, embedding_dimension: int, learning_rate:float, batch_size:int):
    ner = LSTM_NameEntityRecognition("data/NameEntityRecognition", "models/LSTM_NameEntityRecognition.keras", 50, 0.001, 64)
    ner.BuildTrainModel(100, args.retrain)
    VerifyPaddingDoesNOTAffectAccuracy(ner)
    ModelValidationAndTest(ner)