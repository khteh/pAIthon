import argparse, os, numpy
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data, and the string tensors that TextVectorization reads
from keras import ops, saving
from keras.utils import plot_model, pad_sequences
from keras.models import Sequential, load_model
from keras.layers import Bidirectional, Dense, Input, LSTM, Embedding, TextVectorization, SpatialDropout1D
from keras.losses import SparseCategoricalCrossentropy
from keras.optimizers import Adam
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback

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
        # val_loss rather than val_masked_accuracy: the loss rises as soon as the model gets overconfident, while the accuracy, mostly "O" tags, barely moves
        self._circuit_breaker = CreateCircuitBreakerCallback("val_loss", "min", 10)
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
                                        validation_data = self._val_dataset.batch(self._batch_size), shuffle=False, epochs = epochs, validation_freq=1, callbacks=[tensorboard, self._circuit_breaker]) # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
            PlotModelHistory("LSTM Name Entity Recognition", history)
            if self._model_path:
                self.model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")

    def Evaluate(self):
        # Convert the sentences into ids
        test_sentences_id = self._Vectorize(self._test_sentences)
        # Rename to prettify next function call
        y_true = self._test_label_vector
        y_pred = self.model.predict(test_sentences_id)
        print(f"The model's accuracy in test set is: {float(ops.convert_to_numpy(masked_accuracy(y_true,y_pred))):.4f}")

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