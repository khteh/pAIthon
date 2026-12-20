import argparse, os, numpy, pandas as pd
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data, and the string tensors that TextVectorization reads
from keras import ops, saving
from keras.utils import plot_model
from keras.models import Model
from keras.layers import Bidirectional, Concatenate, Input, LSTM, Embedding, TextVectorization, GlobalAveragePooling1D, UnitNormalization
from keras.optimizers import Adam
from sklearn.metrics import confusion_matrix
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.ConfusionMatrix import ConfusionMatrix
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback
@saving.register_keras_serializable()
def TripletLoss(labels, out, margin=0.25):
    """
    The loss for compile(): splits the model's output into the two questions' vectors, and returns TripletLossFn() of them. labels is unused: every training pair is a duplicate.
    A module-level function registered with Keras, not a method: save() must serialize the loss, and Keras can't serialize a bound method
    ("TypeError: Cannot serialize object <bound method SiameseNN._TripletLoss ...>").
    """
    _, embedding_size = out.shape # get embedding size
    v1 = out[:,:int(embedding_size/2)] # Extract v1 from out
    v2 = out[:,int(embedding_size/2):] # Extract v2 from out
    return TripletLossFn(v1, v2, margin=margin)

def TripletLossFn(v1, v2,  margin=0.25):
    """Custom Loss function.

    Args:
        v1 (numpy.ndarray or Tensor): Array with dimension (batch_size, model_dimension) associated to Q1.
        v2 (numpy.ndarray or Tensor): Array with dimension (batch_size, model_dimension) associated to Q2.
        margin (float, optional): Desired margin. Defaults to 0.25.

    Returns:
        triplet_loss (numpy.ndarray or Tensor)
    """
    #print(f"\nv1: {v1.shape}")
    #print(f"\nv2: {v2.shape}")
    # take the dot product of the two batches: scores[i, j] is the cosine similarity of question 2 of pair i with question 1 of pair j
    scores = ops.matmul(v2, ops.transpose(v1))
    # calculate new batch size and cast it as the same datatype as scores. 
    batch_size = ops.cast(ops.shape(v1)[0], scores.dtype)
    # grab the cosine similarity of all positive examples: the diagonal, the pairs that are duplicates
    positive = ops.diagonal(scores)
    # subtract the diagonal from scores. You can do this by creating a diagonal matrix with the values of all positive examples using `ops.diag`
    negative_zero_on_duplicate = ops.subtract(scores, ops.diag(positive))
    # sum `negative_zero_on_duplicate` for `axis=1` and divide it by `(batch_size - 1)`: the mean similarity to the other questions of the batch
    mean_negative = ops.divide(ops.sum(negative_zero_on_duplicate, axis=1), (batch_size - 1))
    # create a composition of two masks: 
    # the first mask to extract the diagonal elements, 
    # the second mask to extract elements in the negative_zero_on_duplicate matrix that are larger than the elements in the diagonal 
    diagonal_mask = ops.eye(ops.shape(v1)[0]) == 1
    larger_than_diagonal = negative_zero_on_duplicate > ops.expand_dims(positive, 1)
    mask_exclude_positives = ops.cast(ops.logical_or(diagonal_mask, larger_than_diagonal), scores.dtype)
    # multiply `mask_exclude_positives` with 2.0 and subtract it out of `negative_zero_on_duplicate`
    negative_without_positive = ops.subtract(negative_zero_on_duplicate, mask_exclude_positives * 2.0)
    # take the row by row `max` of `negative_without_positive`: the closest negative of each pair
    closest_negative = ops.max(negative_without_positive, axis=1)
    # compute `ops.maximum` among 0.0 and `A`
    # A = subtract `positive` from `margin` and add `closest_negative`
    A = margin - positive + closest_negative
    L1 = ops.maximum(0.0, A)
    # compute `ops.maximum` among 0.0 and `B`
    # B = subtract `positive` from `margin` and add `mean_negative` 
    B = margin - positive + mean_negative
    L2 = ops.maximum(0.0, B)
    # add the two losses together and sum them over the batch
    L = ops.sum(L1 + L2)
    return L

class SiameseNN():
    """
    Siamese NN text similarity classifier.
    """
    _path:str = None
    _model_path:str = None
    _embedding_dimension: int = None
    _data_train = None
    _data_test = None
    _Q1_train = None
    _Q2_train = None
    _Q1_test = None
    _Q2_test = None
    _y_test = None
    _train_Q1 = None
    _train_Q2 = None
    _val_Q1 = None
    _val_Q2 = None
    _train_dataset = None
    _val_dataset = None
    _tune_dataset = None
    _test_dataset = None
    _text_vectorizer = None
    _vocab = None
    _model = None
    _circuit_breaker = None
    _batch_size:int = None
    _learning_rate: float = None
    def __init__(self, path: str, model_path:str, embedding_dim:int, batch_size:int, learning_rate:float):
        self._path = path
        self._model_path = model_path
        self._batch_size = batch_size
        self._learning_rate = learning_rate
        self._embedding_dimension = embedding_dim
        self._PrepareData()
        self._circuit_breaker = CreateCircuitBreakerCallback("val_loss", "min", 10)
        #if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
        #    print(f"Using saved model {self._model_path}...")
        #    self._model = load_model(self._model_path) https://github.com/tensorflow/tensorflow/issues/102475

    def BuildTrainModel(self, epochs:int, retrain: bool = False):
        new_model = not self._model
        if not self._model:
            # The branch takes token ids, not strings: TextVectorization runs on TensorFlow only, so it can't be part of a model that runs on JAX.
            # It runs in the tf.data pipelines instead (_PrepareData), and in _Vectorize() for Evaluate() and Predict().
            # A functional model rather than a Sequential, to hand the padding mask to GlobalAveragePooling1D explicitly: see below
            token_ids = Input(shape=(None,), dtype="int32", name="token_ids")
            # mask_zero=True: token id 0 is padding. Each batch is padded to its longest question, and the mask tells the LSTM to skip the padding.
            x = Embedding(len(self._vocab), self._embedding_dimension, mask_zero=True, name="Embedding")(token_ids)
            # Bidirectional: one LSTM reads the question forwards and another backwards, so each word's output depends on the words on both sides of it.
            # Their outputs are concatenated: each question's vector has 2 * embedding_dim values.
            x = Bidirectional(LSTM(self._embedding_dimension, return_sequences=True, name="LSTM"), name="BiLSTM")(x)
            # The BiLSTM uses the mask, but doesn't pass it on (Keras 3.16: "this layer does not support masking and will therefore destroy the mask"), and it
            # copies its last real output into the padded positions. So the mean is told explicitly which positions are words: without this mask, a short
            # question in a batch with a long one would be averaged with those copies.
            x = GlobalAveragePooling1D(name="mean")(x, mask=ops.not_equal(token_ids, 0))
            # This applies L2 normalization directly to the output of the preceding layer. It ensures that the L2 norm of each question's vector becomes 1. This is a transformation of the activations.
            # axis=-1: each vector on its own. The Lambda(tf.math.l2_normalize) it replaces used l2_normalize's default axis=None, which normalized the whole
            # batch as one vector: with 512 questions in a batch, each vector's norm was about 1/sqrt(512), not 1, and the dot products weren't cosine similarities.
            branch = Model(token_ids, UnitNormalization(axis=-1, name="out")(x), name="SiameseSequential")
            # Define both inputs. Remember to call then 'input_1' and 'input_2' using the `name` parameter. 
            # Be mindful of the data type and size
            input1 = Input(shape=(None,), dtype="int32", name='input_1') # token ids of question 1
            input2 = Input(shape=(None,), dtype="int32", name='input_2') # token ids of question 2
            # Define the output of each branch of your Siamese network. Remember that both branches have the same coefficients, 
            # but they each receive different inputs.
            branch1 = branch(input1)
            branch2 = branch(input2)
            # Define the Concatenate layer. You should concatenate columns, you can fix this using the `axis`parameter. 
            # This layer is applied over the outputs of each branch of the Siamese network
            conc = Concatenate(axis=-1, name='CosineSimilarity')([branch1, branch2]) 
            self._model = Model(inputs=[input1, input2], outputs=conc, name="SiameseModel")
            self._model.summary()
            self._model.get_layer(name='SiameseSequential').summary()        
            plot_model(
                self._model,
                to_file="output/SiameseNN.png",
                show_shapes=True,
                show_dtype=True,
                show_layer_names=True,
                rankdir="TB",
                expand_nested=True,
                show_layer_activations=True)
            # Compile the model
            self._model.compile(loss=TripletLoss, optimizer = Adam(learning_rate=self._learning_rate))
        if new_model or retrain:
            # Train the model 
            tensorboard = CreateTensorBoardCallback("SiameseNN") # Create a new folder with current timestamp
            # setting shuffle=True:
            # Only when you pass the training data to fit() as in-memory arrays: NumPy arrays or tensors, as in model.fit(X_train, Y_train, ...). That's the only case where it does anything.
            # What it does: before each epoch, Keras shuffles the order of the training examples. It's already True by default, so you never need to write shuffle=True. You only write shuffle=False to turn it off. It never shuffles validation_data.
            # When it's ignored: if the training data is a tf.data.Dataset, a generator or a keras.utils.PyDataset, Keras ignores shuffle and warns about it. You saw that warning earlier in the GRU run:
            history = self._model.fit(self._train_dataset, epochs = epochs, shuffle=False, validation_data = self._val_dataset, validation_freq=1, callbacks=[tensorboard, self._circuit_breaker]) # shuffle=False: _train_dataset is already shuffled in _PrepareData(). fit() defaults to shuffle=True, which Keras ignores for a tf.data.Dataset but warns about
            PlotModelHistory("Siamese NN", history)
            if self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")
        
    def Evaluate(self, threshold, verbose=True):
        """Function to test the accuracy of the model.

        Args:
            test_Q1 (numpy.ndarray): Array of Q1 questions. Each element of the array would be a string.
            test_Q2 (numpy.ndarray): Array of Q2 questions. Each element of the array would be a string.
            y_test (numpy.ndarray): Array of actual target.
            threshold (float): Desired threshold
            model (tensorflow.Keras.Model): The Siamese model.
            batch_size (int, optional): Size of the batches. Defaults to 64.

        Returns:
            float: Accuracy of the model
            numpy.array: confusion matrix
        """
        d = self._Similarities(self._test_dataset)
        # Check if d>threshold to make predictions
        y_pred = (d > threshold).astype(int)
        
        # take the average of correct predictions to get the accuracy
        accuracy = numpy.mean(y_pred == self._y_test)
        print(f"y_pred: {y_pred.shape}, y_test: {self._y_test.shape}")
        cm = confusion_matrix(self._y_test, y_pred) # rows: actual (0, 1), columns: predicted (0, 1)
        print(f"Test accuracy with threshold {threshold:.2f}: {accuracy}")
        print(f"Confusion matrix:\n{cm}")
        #ConfusionMatrix(self._y_test, y_pred, "Siamese NN")

    def ChooseThreshold(self) -> float:
        """
        The similarity threshold with the best accuracy on the tune set: a pair is a duplicate when the cosine similarity of its 2 questions is above it.
        It's chosen on the tune set, never on the test set. Evaluate() then scores the test set once with it, so the test accuracy isn't inflated by the choice.
        """
        d = self._Similarities(self._tune_dataset)
        thresholds = numpy.round(numpy.arange(0.0, 1.0, 0.01), 2)
        accuracies = numpy.array([numpy.mean((d > t).astype(int) == self._y_tune) for t in thresholds])
        best = int(numpy.argmax(accuracies))
        print(f"Tune accuracy with threshold 0.70: {accuracies[70]:.4f}, best threshold: {thresholds[best]:.2f} with accuracy {accuracies[best]:.4f}")
        return float(thresholds[best])

    def _Similarities(self, dataset) -> numpy.ndarray:
        """
        The cosine similarity of the 2 questions of each pair in the dataset: the dot product of their unit vectors
        """
        pred = self._model.predict(dataset)
        _, n_feat = pred.shape
        v1 = pred[:,:int(n_feat/2)] # Extract v1 from out
        v2 = pred[:,int(n_feat/2):] # Extract v2 from out
        return numpy.sum(v1 * v2, axis=1)

    def Predict(self, question1, question2, threshold, verbose=False):
        """Function for predicting if two questions are duplicates.

        Args:
            question1 (str): First question.
            question2 (str): Second question.
            threshold (float): Desired threshold.
            model (tensorflow.keras.Model): The Siamese model.
            data_generator (function): Data generator function. Defaults to data_generator.
            verbose (bool, optional): If the results should be printed out. Defaults to False.

        Returns:
            bool: True if the questions are duplicates, False otherwise.
        """
        # Call the predict method of your model on the token ids of the two questions, a batch of one pair
        pred = self._model.predict([self._Vectorize([question1]), self._Vectorize([question2])], verbose=0)
        _, n_feat = pred.shape
        #print(f"n_feat: {n_feat}")
        v1 = pred[:,:int(n_feat/2)] # Extract v1 from out
        v2 = pred[:,int(n_feat/2):] # Extract v2 from out    
        # Take the dot product to compute cos similarity of each pair of entries, v1, v2
        # Since v1 and v2 are both vectors, sum their elementwise product instead of a matrix multiplication
        d  = numpy.sum(v1 * v2, axis=1)
        # Is d greater than the threshold?
        y_pred = bool((d > threshold)[0])
        if(verbose):
            print("Q1  = ", question1, "\nQ2  = ", question2)
            print("d   = ", d)
            print("res = ", y_pred)
        return y_pred
    
    def _PrepareData(self):
        """
        Build question pairs which are duplicates to train the model.
        2 sets of questions as input to the Siamese NN, assuming that q1 in the first set is a duplicate of q2 in the second set. All other questions in the second set are not duplicates of q1.
        The rows are shuffled once with a fixed seed, then split 80/10/10:
        - 80%: training. Only its duplicate pairs are used, 80% of them to train and 20% to validate: the triplet loss takes its negatives from the other pairs in a batch.
        - 10%: tune set. Labelled pairs of both kinds, for ChooseThreshold().
        - 10%: test set. Labelled pairs of both kinds, for Evaluate().
        """
        data = pd.read_csv(self._path).dropna(subset=["question1", "question2"]) # 3 rows have an empty question
        N = len(data)
        print('Number of question pairs: ', N)
        # One fixed random order, so every run gets the same split
        data = data.sample(frac=1, random_state=7).reset_index(drop=True)
        N_train = int(N * 0.8)
        N_tune = int(N * 0.1)
        self._data_train = data[:N_train]
        data_tune = data[N_train:N_train + N_tune]
        self._data_test = data[N_train + N_tune:]
        print("Train set:", len(self._data_train), "Tune set:", len(data_tune), "Test set:", len(self._data_test))
        del (data)  # remove to free memory
        # Keep only the duplicate pairs of the training set
        duplicates = self._data_train[self._data_train['is_duplicate'] == 1]
        print('Number of duplicate questions: ', len(duplicates))
        self._Q1_train = numpy.array(duplicates['question1'])
        self._Q2_train = numpy.array(duplicates['question2'])

        self._y_tune = numpy.array(data_tune['is_duplicate'])
        self._Q1_test = numpy.array(self._data_test['question1'])
        self._Q2_test = numpy.array(self._data_test['question2'])
        self._y_test  = numpy.array(self._data_test['is_duplicate'])

        print('TRAINING QUESTIONS:\n')
        print('Question 1: ', self._Q1_train[0])
        print('Question 2: ', self._Q2_train[0], '\n')
        print('Question 1: ', self._Q1_train[5])
        print('Question 2: ', self._Q2_train[5], '\n')

        print('TESTING QUESTIONS:\n')
        print('Question 1: ', self._Q1_test[0])
        print('Question 2: ', self._Q2_test[0], '\n')
        print('is_duplicate =', self._y_test[0], '\n')

        # Splitting the data
        cut_off = int(len(self._Q1_train) * 0.8)
        self._train_Q1, self._train_Q2 = self._Q1_train[:cut_off], self._Q2_train[:cut_off]
        self._val_Q1, self._val_Q2 = self._Q1_train[cut_off:], self._Q2_train[cut_off:]
        print('Number of duplicate questions: ', len(self._Q1_train))
        print("The length of the training set is:  ", len(self._train_Q1))
        print("The length of the validation set is: ", len(self._val_Q1))        

        self._text_vectorizer = TextVectorization(output_mode='int',split='whitespace', standardize='strip_punctuation')
        self._text_vectorizer.adapt(self._Strings(numpy.concatenate((self._Q1_train, self._Q2_train))))
        self._vocab = self._text_vectorizer.get_vocabulary()
        self._train_dataset = tf.data.Dataset.from_tensor_slices(((self._train_Q1, self._train_Q2),tf.constant([1]*len(self._train_Q1))))
        self._val_dataset = tf.data.Dataset.from_tensor_slices(((self._val_Q1, self._val_Q2),tf.constant([1]*len(self._val_Q1))))
        # Turns each batch of question strings into token ids, padded by _PadPair(). In a tf.data pipeline, TextVectorization runs on TensorFlow whatever the Keras backend
        vectorize = lambda questions, labels: (self._PadPair(self._text_vectorizer(questions[0]), self._text_vectorizer(questions[1])), labels)
        self._train_dataset = self._train_dataset.cache().shuffle(len(self._train_Q1),
                                                seed=7, 
                                                reshuffle_each_iteration=True).batch(batch_size=self._batch_size).map(vectorize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(buffer_size=tf.data.AUTOTUNE)
        # shuffling the validation set changes the reported validation loss. But reshuffling it every epoch is still the wrong choice. It should be shuffled once, into a fixed order.
        # Why order matters in SiameseNN.py: _TripletLossFn doesn't score each question pair on its own. It compares every Q1 in a batch with every Q2 in the same batch (scores = matmul(v2, v1ᵀ)). The matching pairs on the diagonal are the positives, and all the other questions in the batch are the negatives, from which it takes the mean negative and the closest negative. 
        #                                   So a pair's loss depends on which other questions happen to share its batch. The same model can score differently depending on how the validation set is grouped into batches.
        # What reshuffling every epoch does (reshuffle_each_iteration=True): each epoch the validation batches are made up differently, so val_loss moves up and down partly because of the new grouping, not because the model changed. 
        #                                   That noise feeds straight into your early stopping, which compares val_loss across epochs and could stop early, or keep the wrong epoch as "best", because of a lucky or unlucky set of batches.
        # What not shuffling at all would do: the batches would follow the file order of the Quora data. If similar questions sit next to each other in that file, the in-batch negatives become unusually hard, and the validation loss consistently looks worse than it really is.
        # The fix: one fixed random order. Every epoch then sees the same well-mixed batches, so changes in val_loss reflect only changes in the model.
        self._val_dataset = self._val_dataset.cache().shuffle(len(self._val_Q1), 
                                        seed=7,
                                        reshuffle_each_iteration=False).batch(batch_size=self._batch_size).map(vectorize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(buffer_size=tf.data.AUTOTUNE)
        # The tune and test sets only go through predict(), which produces one embedding per question no matter how the questions are batched, so their order doesn't matter.
        self._tune_dataset = self._PairsDataset(numpy.array(data_tune['question1']), numpy.array(data_tune['question2']))
        self._test_dataset = self._PairsDataset(self._Q1_test, self._Q2_test)

    def _PairsDataset(self, q1, q2) -> tf.data.Dataset:
        """
        The question pairs as batches of token ids for predict()
        """
        return tf.data.Dataset.from_tensor_slices((q1, q2)).batch(batch_size=self._batch_size).map(
                                    # ((q1, q2),): the model's 2 inputs and no labels. A plain (q1, q2) would be read by predict() as (inputs, labels)
                                    lambda q1, q2: (self._PadPair(self._text_vectorizer(q1), self._text_vectorizer(q2)),), num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    @staticmethod
    def _PadPair(q1_ids, q2_ids, multiple: int = 16):
        """
        Pads the token ids of both questions of a batch with 0 to the same length: the longer of the two, rounded up to a multiple of 16.
        Why: TextVectorization pads each batch only to its longest question, so the batches have many different shapes. JAX compiles the train step once
        for each shape it sees, and keeps every compiled version, with its CUDA graphs, in GPU memory. The order of the training batches changes every epoch,
        so new shapes keep appearing: the bidirectional model ran out of GPU memory in epoch 23, with 1491 CUDA graphs alive.
        With this padding, the training, validation, tune and test batches of the full data have 8 shapes, of length 32 to 240, instead of hundreds.
        The extra padding doesn't change the result: the mask makes the model ignore it.
        """
        length = tf.maximum(tf.shape(q1_ids)[1], tf.shape(q2_ids)[1])
        length = (length + multiple - 1) // multiple * multiple
        pad = lambda ids: tf.pad(ids, [[0, 0], [0, length - tf.shape(ids)[1]]])
        return pad(q1_ids), pad(q2_ids)

    @staticmethod
    def _Strings(questions) -> tf.Tensor:
        """
        The questions as a TensorFlow string tensor, encoded as UTF-8.
        Not a NumPy array: with a NumPy array, and Keras on a backend other than TensorFlow, TextVectorization converts the text to ASCII bytes first,
        and fails on any other character. See utils/TextTokenizer.py
        """
        return tf.constant([str(question) for question in questions], dtype=tf.string)

    def _Vectorize(self, questions) -> numpy.ndarray:
        """
        The token ids of the questions, padded with 0 to the longest one, as an int32 NumPy array: the model's input
        """
        return ops.convert_to_numpy(self._text_vectorizer(self._Strings(questions))).astype("int32")

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Siamese NN text similarity classifier')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()
    InitializeGPU()
    siamese = SiameseNN("data/questions.csv", "models/SiameseNN.keras", 128, 512, 0.001)
    siamese.BuildTrainModel(100, args.retrain)
    threshold = siamese.ChooseThreshold()
    siamese.Evaluate(threshold)
    question1 = "When will I see you?"
    question2 = "When can I see you again?"
    # 1 means it is duplicated, 0 otherwise
    prediction = siamese.Predict(question1 , question2, threshold, verbose = True)
    assert prediction == True
    print(f"prediction: {prediction}")

    question1 = "Do they enjoy eating the dessert?"
    question2 = "Do they like hiking in the desert?"
    # 1 means it is duplicated, 0 otherwise
    prediction = siamese.Predict(question1 , question2, threshold, verbose = True)
    assert prediction == False
    print(f"prediction: {prediction}")