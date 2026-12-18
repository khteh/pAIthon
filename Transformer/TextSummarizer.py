import argparse, os, re, numpy, pandas as pd
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data only
from pathlib import Path
from keras import ops
from keras.callbacks import Callback
from keras.models import load_model
from keras.optimizers import Adam
from keras.utils import pad_sequences
# Keras 3 has no Tokenizer of its own: this is the legacy Keras 2 one that TensorFlow still ships. It is plain Python, so it works with any backend.
# keras.layers.TextVectorization replaces it, but would change the vocabulary and the token ids.
from tensorflow.keras.preprocessing.text import Tokenizer
from Transformer.NLPTransformer import NLPTransformer
from Transformer.CustomSchedule import CustomSchedule
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateTensorBoardCallback
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

class _SummaryMonitor(Callback):
    """
    At the end of every epoch, summarizes one training document, to watch the summaries improve during training.
    """
    def __init__(self, summarizer, document:str, true_summary:str):
        super().__init__()
        self._summarizer = summarizer
        self._document = document
        self._true_summary = true_summary

    def on_epoch_end(self, epoch, logs=None):
        print(f"\nDocument: {self._document}")
        print(f"{bcolors.OKGREEN}Expected summarization:")
        print(f"  {self._true_summary}")
        print(f"{bcolors.WARNING}Predicted summarization:")
        print(f'  {self._summarizer.Summarize(self._document)}{bcolors.DEFAULT}\n')

class TextSummarizer():
    """
    Transformer Text Summarizer.

    Setting	        Value	Applies to	Where it's used
    encoder_maxlen	150	    the input:  the dialogue the encoder reads	pad_sequences(..., maxlen=self._encoder_maxlen, ...) on the documents, in _PrepareData(), Predict() and Summarize()
    decoder_maxlen	50	    the output: the summary the decoder writes	pad_sequences(..., maxlen=self._decoder_maxlen, ...) on the training summaries in _PrepareData(), and the buffer size decoder_maxlen - 1 in Summarize()

    The output cap comes from decoder_maxlen only. It's 49 tokens in Summarize() now, or 50 with a little change to the code.
    The input is controlled by encoder_maxlen instead. Every document is cut or padded to 150 words. So however long or short the document is, the encoder always sees 150 positions, and the output cap stays the same.

    In short, encoder_maxlen sets how much of the dialogue the model reads, and decoder_maxlen sets how long the summary can be. Neither one affects the other.
    """
    _path:str = None
    _model_path:str = None
    _encoder_maxlen: int = None
    _decoder_maxlen: int = None
    _batch_size:int = None
    _buffer_size:int = None
    _train_data = None
    _val_data = None
    _test_data = None
    _filters: str = '!"#$%&()*+,-./:;<=>?@\\^_`{|}~\t\n'
    _oov_token:str = '[UNK]'
    _document = None
    _document_val = None
    _document_test = None
    _summary = None
    _summary_val = None
    _summary_test = None
    _vocab_size: int = None
    _dataset = None
    _val_dataset = None # validation: the loss after every epoch, to watch for overfitting and to choose the epochs and the settings
    _test_dataset = None # test: evaluate() once, after training. Never used to choose anything, so its loss stays an unbiased estimate
    _learning_rate: float = None
    _tokenizer: Tokenizer = None
    # Define the model parameters
    _num_layers = 2
    _embedding_dim = 128
    _fully_connected_dim = 128
    _num_heads = 2
    _positional_encoding_length = 256
    _dropout_rate: float = 0.3
    _circuit_breaker = None

    _model: NLPTransformer = None
    _saved_model: bool = False
    _optimizer = None
    def __init__(self, path, model_path:str, num_layers:int, embedding_dim:int, fully_connected_dim:int, num_heads:int, positional_encoding_length:int, learning_rate: float, dropout_rate:float, encoder_maxlen:int, decoder_maxlen:int, batch_size: int, buffer_size:int):
        self._path = path
        self._model_path = model_path
        # Define the model parameters
        self._num_layers = num_layers
        self._embedding_dim = embedding_dim
        self._fully_connected_dim = fully_connected_dim
        self._num_heads = num_heads
        self._positional_encoding_length = positional_encoding_length
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        self._buffer_size = buffer_size
        # Limit the size of the input and output data for being able to run it in this environment.
        # encoder_maxlen sets how much of the dialogue the model reads
        self._encoder_maxlen = encoder_maxlen
        # decoder_maxlen sets how long the summary can be. Neither one affects the other.
        self._decoder_maxlen = decoder_maxlen
        self._dropout_rate = dropout_rate
        # Stop when the validation loss hasn't improved for 10 epochs, and keep the weights of the epoch with the lowest validation loss (the model saved below)
        self._circuit_breaker = CreateCircuitBreakerCallback(monitor="val_loss", mode="min", patience=10)
        self._PrepareData()
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._saved_model = True
            self._model = load_model(self._model_path) # https://github.com/tensorflow/tensorflow/issues/102475

    def BuildModel(self):
        print(f"\n=== {self.BuildModel.__name__} ===")
        if not self._model:
            # Initialize the model
            # def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, target_vocab_size, max_positional_encoding_input, max_positional_encoding_target, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
            self._model = NLPTransformer(
                self._num_layers, 
                self._embedding_dim, 
                self._num_heads, 
                self._fully_connected_dim,
                self._vocab_size, 
                self._vocab_size, 
                self._positional_encoding_length, 
                self._positional_encoding_length,
                self._dropout_rate
            )
        # A model called with a tuple can't be built from a shape (build()): one call on padding builds the weights
        self._model((numpy.zeros((1, self._encoder_maxlen), dtype="int32"), numpy.zeros((1, self._decoder_maxlen - 1), dtype="int32")))
        # summary() and plot_model() can't see inside the subclassed model ("?" shapes): Plot() prints the summary of its functional view, and plots it
        self._model.Plot(self._encoder_maxlen, self._decoder_maxlen - 1, "output/TransformerTextSummarizer.png")

    def TrainModel(self, epochs:int, retrain:bool = False):
        print(f"\n=== {self.TrainModel.__name__} ===")
        if not self._saved_model or retrain:
            # CustomSchedule is the warm-up schedule from the Transformer paper:
            # lr(step) = embedding_dim^-0.5 × min(step^-0.5, step × warmup_steps^-1.5)
            #
            # embedding_dim = 128, the paper's schedule (warm-up 4000 steps) works like this:
            # Warm-up: the rate rises over the first 4000 steps to a peak of 128^-0.5 × 4000^-0.5 ≈ 0.0014. With 231 batches per epoch, that's at about epoch 17.
            # Decay: after the peak, it falls as 1/√step.
            #self._learning_rate = CustomSchedule(self._embedding_dim)
            self._optimizer = Adam(self._learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
            # The loss leaves out the padding (ignore_class=0) and takes the logits of the model (from_logits=True). See NLPTransformer.Loss()
            self._model.compile(optimizer=self._optimizer, loss=NLPTransformer.Loss())
            # Take a validation document of median length, to monitor it during training: the model never trains on it, so its summary shows how the model does on unseen dialogues.
            # Not the longest one: the encoder only reads the first encoder_maxlen tokens, so the end of a long dialogue, often where it is settled, would be cut off
            lengths = self._document_val.str.len()
            index = (lengths - lengths.median()).abs().idxmin()
            monitor = _SummaryMonitor(self, self._document_val[index], self._summary_val[index])
            # The losses per epoch, for TensorBoard: logs/TextSummarizer/<date-time>. Run: tensorboard --logdir logs/TextSummarizer
            tensorboard = CreateTensorBoardCallback("TextSummarizer")
            # fit() takes ((input, target[:, :-1]), target[:, 1:]): see NLPTransformer.TrainingDataset()
            # validation_data: the validation set (val.json), never the test set: see _val_dataset and _test_dataset
            history = self._model.fit(NLPTransformer.TrainingDataset(self._dataset), validation_data=NLPTransformer.TrainingDataset(self._val_dataset), epochs=epochs, callbacks=[monitor, self._circuit_breaker, tensorboard],
                                      shuffle=False) # self._dataset already reshuffles every epoch (.shuffle(reshuffle_each_iteration=True)): fit() can't shuffle a tf.data.Dataset
            PlotModelHistory("Transformer Text Summarizer", history) # the training and validation losses: output/Transformer_Text_Summarizer_history.png
            if self._model_path:
                self._model.save(self._model_path) #https://github.com/tensorflow/tensorflow/issues/102475
                print(f"Model saved to {self._model_path}.")
        if not self._model.compiled:
            self._model.compile(loss=NLPTransformer.Loss())
        test_loss = self._model.evaluate(NLPTransformer.TrainingDataset(self._test_dataset), verbose=0)
        print(f"Test loss: {test_loss:.4f}")
    def Predict(self, text:str):
        print(f"\n=== {self.Predict.__name__} ===")
        # Take a random sentence as an input
        input_document = self._tokenizer.texts_to_sequences([text])
        input_document = pad_sequences(input_document, maxlen=self._encoder_maxlen, padding='post', truncating='post')
        encoder_input = input_document[:1] # (1, encoder_maxlen)

        # Take the start of sentence token as the only token in the output to predict the next word
        output = numpy.array([[self._tokenizer.word_index["[SOS]"]]], dtype="int32")

        # predict the next word with your function
        predicted_token = ops.convert_to_numpy(self._model.NextWord(encoder_input, output))
        print(f"Predicted token: {predicted_token}")
        return self._tokenizer.sequences_to_texts(predicted_token)[0]
    
    def GetTestDocument(self, index):
        return self._document_test[index], self._summary_test[index]

    def GetRandomTestDocument(self):
        choice = rng.choice(len(self._document_test), 1)[0]
        return self._document_test[choice], self._summary_test[choice]

    def Summarize(self, document:str):
        """
        A function for summarization using the transformer model.

        When the summary grows by one word per step, every step has a new input length. JAX then compiles, or TF traces, once per length, and running the model eagerly is slow on JAX (78 s for one summary here).
        Now the summary is padded to the training length (decoder_maxlen - 1), so one compiled predict_on_batch serves every step. The word at position i comes from the logits at position i.
        The padding is all after position i, and the look-ahead mask hides it. That's why the result is identical to the old loop.

        Arguments:
            document (str): Input data to summarize
        Returns:
            _ (str): The summary of the input_document
        """    
        input_document = self._tokenizer.texts_to_sequences([document])
        input_document = pad_sequences(input_document, maxlen=self._encoder_maxlen, padding='post', truncating='post')
        encoder_input = input_document[:1] # (1, encoder_maxlen)
        # The summary so far, padded to the length the model trained on (decoder_maxlen - 1), so every step runs the same compiled function
        # (predict_on_batch()): a summary that grows by one word per step would compile (JAX) or trace (TensorFlow) once per length, and running
        # the model eagerly instead, op by op, is slow on JAX. The padding comes after position i, and the look-ahead mask stops position i from seeing it,
        # so the word predicted at position i is the one NextWord() predicts from the summary up to i.
        output = numpy.zeros((1, self._decoder_maxlen - 1), dtype="int32")
        output[0, 0] = self._tokenizer.word_index["[SOS]"]
        length = 1
        while length < output.shape[1]:
            logits = self._model.predict_on_batch((encoder_input, output)) # (1, decoder_maxlen - 1, vocab_size)
            predicted_id = int(numpy.argmax(logits[0, length - 1]))
            output[0, length] = predicted_id
            length += 1
            if predicted_id == self._tokenizer.word_index["[EOS]"]:
                break
        return self._tokenizer.sequences_to_texts(output[:, :length])[0]  # since there is just one translated document
       
    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        # SAMSum comes split into train / validation / test: train.json trains the model, val.json is the validation set of fit(), test.json is for evaluate() once after training.
        self._train_data = pd.read_json(f"{self._path}/train.json")
        self._train_data.drop(['id'], axis=1, inplace=True)
        self._val_data = pd.read_json(f"{self._path}/val.json")
        self._val_data.drop(['id'], axis=1, inplace=True)
        self._test_data = pd.read_json(f"{self._path}/test.json")
        self._test_data.drop(['id'], axis=1, inplace=True)

        # Take one example from the dataset and print it
        example_summary, example_dialogue = self._train_data.iloc[10]
        print(f"Dialogue:\n{example_dialogue}")
        print(f"\nSummary:\n{example_summary}")
        self._document, self._summary = self._Preprocess(self._train_data)
        self._document_val, self._summary_val = self._Preprocess(self._val_data)
        self._document_test, self._summary_test = self._Preprocess(self._test_data)
        print(f"{len(self._document)} train documents, {len(self._document_val)} validation documents, {len(self._document_test)} test documents")
        # The [ and ] from default tokens cannot be removed, because they mark the SOS and EOS token.
        # Fit on the training data only: words that only the validation or test data have become [UNK], as they would for any new dialogue
        self._tokenizer = Tokenizer(filters=self._filters, oov_token=self._oov_token, lower=False)
        documents_and_summary = pd.concat([self._document, self._summary], ignore_index=True)
        self._tokenizer.fit_on_texts(documents_and_summary)
        self._vocab_size = len(self._tokenizer.word_index) + 1
        print(f'Size of vocabulary: {self._vocab_size}')

        # Create the final training dataset, shuffled every epoch.
        # No .cache(): _Dataset() slices numpy arrays already in memory, so a cache would only hold a second copy of them
        self._dataset = self._Dataset(self._document, self._summary).shuffle(self._buffer_size, reshuffle_each_iteration=True).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        # For a Transformer's loss, the order wouldn't change the result. So, there is no need to shuffle the validation and test datasets.
        self._val_dataset = self._Dataset(self._document_val, self._summary_val).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._test_dataset = self._Dataset(self._document_test, self._summary_test).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)

    def _Dataset(self, document, summary):
        """
        The (input, target) token ids of the documents and their summaries, as a tf.data.Dataset, not batched yet.
        Tokenized with the training Tokenizer, and padded or cut to encoder_maxlen and decoder_maxlen.
        """
        inputs = pad_sequences(self._tokenizer.texts_to_sequences(document), maxlen=self._encoder_maxlen, padding='post', truncating='post').astype("int32")
        targets = pad_sequences(self._tokenizer.texts_to_sequences(summary), maxlen=self._decoder_maxlen, padding='post', truncating='post').astype("int32")
        return tf.data.Dataset.from_tensor_slices((inputs, targets))

    def _Preprocess(self, input_data):
        # Define the custom preprocessing function
        def preprocess_util(input_data):
            # Convert all text to lowercase
            lowercase = input_data.lower()
            # Remove newlines and double spaces
            removed_newlines = re.sub("\n|\r|\t", " ",  lowercase)
            removed_double_spaces = ' '.join(removed_newlines.split())
            # Add start of sentence and end of sentence tokens
            s = '[SOS] ' + removed_double_spaces + ' [EOS]'
            return s
        
        # Apply the preprocessing to the train and test datasets
        input_data['summary'] = input_data.apply(lambda row : preprocess_util(row['summary']), axis = 1)
        input_data['dialogue'] = input_data.apply(lambda row : preprocess_util(row['dialogue']), axis = 1)

        document = input_data['dialogue']
        summary = input_data['summary']
        return document, summary

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Transformer Text Summarizer')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    InitializeGPU()
    """
    _num_layers = 2
    _embedding_dim = 128
    _fully_connected_dim = 128
    _num_heads = 2
    _positional_encoding_length = 256
    """
    # def __init__(self, path, model_path:str, num_layers:int, embedding_dim:int, fully_connected_dim:int, num_heads:int, positional_encoding_length:int, learning_rate: float, dropout_rate:float, encoder_maxlen:int, decoder_maxlen:int, batch_size: int, buffer_size:int):
    summarizer = TextSummarizer("data/corpus", "models/TextSummarizer.keras", 3, 128, 128, 3, 256, 0.0002, 0.3, 150, 50, 64, 10000) # 4 num_layers and 5 num_heads will hit OOM error
    #                                                                                            encoder_maxlen ^^^  ^^ decoder_maxlen    
    summarizer.BuildModel()
    summarizer.TrainModel(100, args.retrain)

    prediction = summarizer.Predict("A random sentence")
    print(f"Predicted word: {prediction}")
    document, human_summary = summarizer.GetRandomTestDocument()
    summary = summarizer.Summarize(document)
    print(f"Document: {document}")
    print(f"Human summary: {human_summary}")
    print(f"Model's summary: {summary}")