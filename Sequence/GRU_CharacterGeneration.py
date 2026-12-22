import argparse, os, numpy
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data only
import keras
from pathlib import Path
from keras import ops, saving
from keras.callbacks import TerminateOnNaN
from keras.losses import SparseCategoricalCrossentropy
from keras.layers import Input
from keras.models import Model, load_model
from keras.optimizers import Adam
from keras.utils import plot_model
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TermColour import bcolors
from .GRULanguageModel import GRULanguageModel
from utils.GPU import InitializeGPU, SetMemoryLimit
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback
from utils.TermColour import bcolors
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())
# https://github.com/tensorflow/tensorflow/issues/102598
@saving.register_keras_serializable()
def log_perplexity(y_true, y_pred):
    """
    Function to calculate the log perplexity of a model.

    Tells if a set of sentences are written by humans (lower score) instead of being randomly generated text from a machine.
    Log perplexity is the average negative log-probability that the model gave to the character that actually came next. 
    Padding positions are left out. Lower is better: 0 would mean the model was 100% sure and right every time. exp(log perplexity) is the perplexity, roughly "how many characters the model is choosing between" at each step. 
    A perplexity of 3 means it's about as unsure as if it were picking from 3 equally likely characters.
    Keras adds val_ to the name of any metric it computes on validation_data. log_perplexity is calculated on the training batches, and val_log_perplexity on the validation set after each epoch.
    It's the early-stopping monitor because the model has no accuracy metric to watch, and the validation version is the one that shows overfitting. Lower is better, so the mode is "min". 
    It's almost the same number as val_loss, because both are average cross-entropy per character. The differences are that it ignores padding and doesn't include the l2(0.001) penalty. 
    Monitoring val_loss would behave much the same.    

    The model outputs logits, so log_softmax turns them into log probabilities first. Written with keras.ops: Keras compiles it into the training step,
    on whichever backend it uses.

    Args:
        y_true: the ids of the characters that actually came next, shape (batch, seq_length)
        y_pred: the model's logits, shape (batch, seq_length, vocab_size)

    Returns:
        float: The log perplexity of the model.
    """
    PADDING_ID: int = 1
    y_true = ops.cast(y_true, "int32")
    log_probs = ops.log_softmax(y_pred, axis=-1)
    # The log probability of the character that actually came next, at every position: (batch, seq_length)
    log_p = ops.squeeze(ops.take_along_axis(log_probs, ops.expand_dims(y_true, -1), axis=-1), axis=-1)
    # 1 where the target is a real character, 0 where it is padding
    non_pad = ops.cast(ops.not_equal(y_true, PADDING_ID), log_p.dtype)
    # Apply non-padding mask to log probabilities to exclude padding
    log_p = log_p * non_pad
    # The average log probability of each sequence, over its real characters, then the mean over the batch
    log_ppx = ops.sum(log_p, axis=-1) / ops.sum(non_pad, axis=-1)
    return -ops.mean(log_ppx)

class GRU_CharacterGeneration():
    # Set to False by the -n / --check-numerics option. Keras compiles training with XLA on GPU (jit_compile="auto"), and XLA fuses
    # operations together, so the NaN/inf checks of tf.debugging.enable_check_numerics() could not point at the individual operation.
    _jit_compile = "auto"
    _path:str = None
    _model_path:str = None
    _data = None
    _vocab = None # The characters, by id: 0 is [UNK], 1 is the padding character ""
    _char_ids = None # The id of each character
    _train_data = None
    _val_data = None
    _batch_size: int = None
    _buffer_size: int = None
    _seq_length: int = None
    _train_dataset = None
    _val_dataset = None
    _embedding_dim: int = None
    _rnn_units: int = None
    _temperature: float = None
    _learning_rate: float = None
    _model: GRULanguageModel = None
    _step_model: Model = None # One generation step, compiled: see _StepModel()
    _circuit_breaker = None
    def __init__(self, path:str, model_path:str, rnn_units:int, embedding_dim: int, seq_length: int, batch_size: int, buffer_size:int, learning_rate:float, temperature: float):
        # chargen = GRU_CharacterGeneration("data/shakespeare_data.txt", "models/GRU_CharacterGeneration.keras", 512, 256, 100, 64, 10000, 0.00125, 0.5)
        self._path = path
        self._model_path = model_path
        self._rnn_units = rnn_units
        self._embedding_dim = embedding_dim
        self._seq_length = seq_length
        self._batch_size = batch_size
        self._buffer_size = buffer_size
        self._learning_rate = learning_rate
        self._temperature = temperature
        self._PrepareData()
        self._circuit_breaker = CreateCircuitBreakerCallback("val_log_perplexity", "min", 10) # The model has no accuracy metric; lower log perplexity is better
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._saved_model = True
            self._model = load_model(self._model_path) # https://github.com/tensorflow/tensorflow/issues/102475
   
    def BuildTrainModel(self, epochs:int, retrain:bool = False):
        """
        - `keras.layers.Embedding`: Initializes the embedding. In this case it is the size of the vocabulary by the dimension of the model. [docs](https://keras.io/api/layers/core_layers/embedding/) 
        - `Embedding(vocab_size, embedding_dim)`.
        - `vocab_size` is the number of unique words in the given vocabulary.
        - `embedding_dim` is the number of elements in the word embedding (some choices for a word embedding size range from 150 to 300, for example).
        ___
        - `keras.layers.GRU`: Keras GRU layer. [docs](https://keras.io/api/layers/recurrent_layers/gru/) Builds a traditional GRU of rnn_units with dense internal transformations. You can read the paper here: https://arxiv.org/abs/1412.3555
            - `units`: Number of recurrent units in the layer. It must be set to `rnn_units`
            - `return_sequences`: It specifies if the model returns a sequence of predictions. Set it to `True`
            - `return_state`: It specifies if the model must return the last internal state along with the prediction. Set it to `True` 
        ___
        - `keras.layers.Dense`: A dense layer. [docs](https://keras.io/api/layers/core_layers/dense/). You must set the following parameters:
            - `units`: Number of units in the layer. It must be set to `vocab_size`
            - No activation: it outputs raw logits, and the loss applies log_softmax to them (from_logits=True).
        ___
        """
        print(f"\n=== {self.BuildTrainModel.__name__} ===")
        new_model: bool = not self._model
        if not self._model:
            # https://discuss.ai.google.dev/t/problem-with-gru-stacking-in-text-generation-tutorial/28774/7
            # A subclassed model is used so that generation can pass the GRU state from one step to the next:
            # model(inputs, states=states, return_state=True). Training calls model(inputs) and gets only the logits.
            # def __init__(self, vocab_size=256, embedding_dim=256, rnn_units=128, **kwargs):
            self._model = GRULanguageModel(len(self._vocab), self._embedding_dim, self._rnn_units)
            #self._model(numpy.zeros((1, self._seq_length), dtype="int32")) Build the weights so that summary() works before fit(). It is commented out as self._model.summary() is called later, after the model is compiled and trained. The model is built when the first batch of data is passed to it during training.
            # Compile the model using the parametrized Adam optimizer and the SparseCategoricalCrossentropy funcion
            self._model.compile(optimizer=Adam(learning_rate=self._learning_rate, clipnorm=1.0), loss=SparseCategoricalCrossentropy(from_logits=True), metrics=[log_perplexity], jit_compile=self._jit_compile) # from_logits=True: the model outputs raw logits, and the loss applies log_softmax to them once
        if new_model or retrain:
            self._step_model = None # Built again from the trained layers when Generate() is next called
            tensorboard = CreateTensorBoardCallback("GRU_CharacterGeneration") # Create a new folder with current timestamp
            history = self._model.fit(self._train_dataset, epochs=epochs, shuffle=False, validation_data=self._val_dataset, validation_freq=1, callbacks=[tensorboard, self._circuit_breaker, TerminateOnNaN()]) # https://github.com/tensorflow/tensorflow/issues/102598
            PlotModelHistory("GRU Character Generation", history)
        self._model.summary()
        plot_model(
            self._model.build_graph(self._seq_length), # A subclassed model plots as a single box; plot the functional view of its layers
            to_file="output/GRU_CharacterGeneration.png",
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            show_layer_activations=True)
        if self._model_path:
            self._model.save(self._model_path)
            print(f"Model saved to {self._model_path}.")
            
    def Evaluate(self):
        """
        The loss and log perplexity on the validation set, batch by batch, as fit() computes them after each epoch
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        loss, log_ppx = self._model.evaluate(self._val_dataset, verbose=0)
        print(f'The log perplexity and perplexity of your model are {log_ppx} and {numpy.exp(log_ppx)} respectively (validation loss {loss})')

    def Generate(self, initial:str, max_len:int) -> str:
        """
        The text initial, followed by max_len generated characters
        """
        print(f"\n=== {self.Generate.__name__} ===")
        return self._generate_n_chars(max_len, initial)

    def _generate_n_chars(self, num_chars, prefix):
        """
        Generate a text sequence of a specified length, starting with a given prefix.

        The model reads the prefix once, then generates one character at a time: each step feeds it the last character and the GRU state from the step before,
        so the state carries the context of all the text so far. Each character generated in this process is collected and stored in the result list, forming the final output text.

        Args:
            num_chars (int): The length of the output sequence.
            prefix (string): The prefix of the sequence (also referred to as the seed).

        Returns:
            str: The generated text sequence.
        """
        if self._step_model is None:
            self._step_model = self._StepModel()
        states = numpy.zeros((1, self._model._rnn_units), dtype="float32") # The GRU starts from a zero state, as GRULanguageModel's states=None does
        input_ids = self._Encode(prefix)[None, :] # (1, len(prefix))
        result = [prefix]
        for n in range(num_chars):
            # Predict the logits of the next character from the input ids and the GRU state, and get the new state
            predicted_logits, states = self._step_model.predict_on_batch([input_ids, states])
            # Get only last element of the sequence. Never generate [UNK] (id 0) or the padding character (id 1)
            predicted_logits = predicted_logits[0, -1, :] + self._skip_ids_mask
            predicted_id = self._temperature_random_sampling(predicted_logits, self._temperature)
            result.append(self._vocab[predicted_id])
            input_ids = numpy.array([[predicted_id]], dtype="int32") # The next step reads only the new character: the state holds the rest
        return "".join(result)

    def _StepModel(self) -> Model:
        """
        One generation step: (character ids, GRU state) -> (logits, new GRU state), as a functional model that shares the trained layers of self._model.
        predict_on_batch() compiles it once per input shape: the length of the prefix for the first step, then 1. Calling self._model directly would run
        it operation by operation at every step, which is several times slower.
        """
        ids = Input(shape=(None,), dtype="int32", name="char_ids")
        state = Input(shape=(self._model._rnn_units,), name="state")
        x = self._model.embedding(ids)
        x, new_state = self._model.gru(x, initial_state=state)
        return Model(inputs=[ids, state], outputs=[self._model.dense(x), new_state], name="generation_step")

    def _temperature_random_sampling(self, log_probs, temperature: float):
        """
        The GRULM model demonstrates an impressive ability to predict the most likely characters in a sequence, based on log scores. However, it's important to acknowledge that this model, in its default form, is deterministic and can result in repetitive and monotonous outputs. 
        For instance, it tends to provide the same answer to a question consistently.
        To make your language model more dynamic and versatile, you can introduce an element of randomness into its predictions. This ensures that even if you feed the model in the same way each time, it will generate different sequences of text.
        To achieve this desired behavior, you can employ a technique known as random sampling. When presented with an array of log scores for the N characters in your dictionary, you add an array of random numbers to this data. 
        The extent of randomness introduced into the predictions is regulated by a parameter called "temperature". 
        By comparing the random numbers to the original input scores, the model adapts its choices, offering diversity in its outputs.
        This doesn't imply that the model produces entirely random results on each iteration. Rather, with each prediction, there is a probability associated with choosing a character other than the one with the highest score.

        Temperature Random sampling from a categorical distribution. The higher the temperature, the more random the output. 
        If temperature is close to 0, it means that the model will just return the index of the character with the highest input log_score - the logit (or log probability) the model gives each character.

        Temperature	            What it does
        0	                    No noise: always the character with the highest logit. Deterministic: the same prefix always gives the same text
        close to 0 (say 0.1)	The noise is tiny next to the gaps between logits, so it's nearly always that same top character
        1	                    Sampling with exactly the model's probabilities. Adding Gumbel noise and taking the argmax is a standard way of sampling from softmax(logits), known as the "Gumbel-max trick"
        above 1	                More random than the model: unlikely characters get picked more often
        very large	            The noise dominates, so every allowed character becomes about equally likely

        Negative values have no useful meaning: they flip the noise, which isn't a valid way of sampling.

        What a temperature does to the probabilities: for a temperature T above 0, adding noise × T is equivalent to sampling from softmax(logits ÷ T). 
        Each probability p becomes proportional to p^(1/T). For example, with three characters that the model gives 0.6, 0.3 and 0.1:

        Temperature	    Probabilities used
        0.5 (p²)	    0.78, 0.20, 0.02
        0.8 (p^1.25)	0.67, 0.27, 0.06
        1	            0.6, 0.3, 0.1, the model's own
        2 (√p)	        0.48, 0.34, 0.19

        Below 1, the likely characters get even likelier; above 1, the probabilities even out.

        Args:
            log_probs (numpy.ndarray): The log scores (logits) for each character in the dictionary
            temperature (number): A value to weight the random noise. 
        Returns:
            int: The index of the selected character
        """
        # Generate uniform random numbers with a slight offset to avoid log(0)
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=log_probs.shape)

        # Apply the Gumbel distribution transformation for randomness.
        # Adds Gumbel noise to log-probabilities and takes the argmax. That's a standard way to sample from a softmax distribution, and it needs log-probabilities or logits.
        g = -numpy.log(-numpy.log(u)) # # random Gumbel noise, one value per character
        
        # Adjust the logits with the temperature and choose the character with the highest score
        # Each character's score is its logit plus random noise scaled by the temperature, and the character with the highest score wins. 
        # So the temperature controls how much the random noise can override the model's preference.
        return int(numpy.argmax(log_probs + g * temperature, axis=-1))
       
    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        self._data = [] # storing all the lines in a variable. 
        with open(self._path) as files:
            for line in files:        
                # remove leading and trailing whitespace
                pure_line = line.strip()#.lower()

                # if pure_line is not the empty string,
                if pure_line:
                    # append it to the list
                    self._data.append(pure_line)
        n_lines = len(self._data)
        print(f"Number of lines: {n_lines}")
        text = "\n".join(self._data)
        # The unique characters in the file
        self._vocab = sorted(set(text))
        self._vocab.insert(0,"[UNK]") # Add a special character for any unknown
        self._vocab.insert(1,"") # Add the empty character for padding.
        print(f'{len(self._vocab)} unique characters')
        print(" ".join(self._vocab))
        # The id of each character is its position in the vocabulary, as keras.layers.StringLookup(vocabulary=self._vocab, mask_token=None) numbers them
        self._char_ids = {char: i for i, char in enumerate(self._vocab)}
        self._skip_ids_mask = numpy.array([-numpy.inf] * 2 + [0.0] * (len(self._vocab) - 2), dtype=numpy.float32)
        self._train_data = self._data[:-1000] # Leave the rest for training
        self._val_data = self._data[-1000:] # Create a holdout validation set
        print(f"Number of training lines: {len(self._train_data)}")
        print(f"Number of validation lines: {len(self._val_data)}")
        self._train_dataset = self._create_batch_dataset(self._train_data)
        self._val_dataset = self._create_batch_dataset(self._val_data, shuffle=False) # A fixed order: batch(drop_remainder=True) then always drops the same sequences, so val_loss only changes when the model does

    def _create_batch_dataset(self, data, shuffle: bool = True):
        """
        Creates a batch dataset from a list of text lines.
        - Join all the input lines into a single string. When you have a big dataset, you would better use a flow from directory or any other kind of generator.
        - Transform your input text into numeric tensors
        - Cut the ids into sequences of `seq_length + 1`, with a NumPy reshape. Each sequence must have that extra element, since the input and the target
          both come out of it. The incomplete sequence at the end of the text is dropped.
        - Split each sequence into an input and a target, shifted by one position: the input is its first `seq_length` ids, and the target its last `seq_length`.
          For example, the sequence `['H', 'e', 'l', 'l', 'o']` gives the input `['H', 'e', 'l', 'l']` and the target `['e', 'l', 'l', 'o']`:
          at every position, the target is the character that comes next.
        - Create a TensorFlow Dataset of the (input, target) pairs, with [`tf.data.Dataset.from_tensor_slices`](https://www.tensorflow.org/api_docs/python/tf/data/Dataset#from_tensor_slices).
          Shuffle it with the specified BUFFER_SIZE, batch it, and let TensorFlow prepare the next batches while the model trains on the current one.
          That is called [`prefetching`](https://www.tensorflow.org/guide/data_performance#prefetching).

        Args:
            data (list): A list of strings with the input data, one line per row.
            shuffle (bool): shuffle the sequences, in a new order every epoch. False for the validation set.

        Returns:
            tf.data.Dataset: A batch dataset generator.
        """
        # Buffer size to shuffle the dataset
        # (TF data is designed to work with possibly infinite sequences,
        # so it doesn't attempt to shuffle the entire sequence in memory. Instead,
        # it maintains a buffer in which it shuffles elements).
        
        # For simplicity, just join all lines into a single line
        single_line_data  = "\n".join(data)

        # Convert your data into ids using the given vocab
        all_ids = self._Encode(single_line_data)
        # Cut the text into sequences of seq_length + 1 characters, dropping the incomplete one at the end: (n_sequences, seq_length + 1)
        n_sequences = len(all_ids) // (self._seq_length + 1)
        sequences = all_ids[:n_sequences * (self._seq_length + 1)].reshape(n_sequences, self._seq_length + 1)
        # (input, target) pairs: the target is the input shifted by one character
        # No .cache(): the pairs are NumPy arrays already in memory, so there is no preprocessing left to store
        dataset = tf.data.Dataset.from_tensor_slices((sequences[:, :-1], sequences[:, 1:]))
        if shuffle:
            dataset = dataset.shuffle(self._buffer_size, reshuffle_each_iteration=True)  # 1. new order every epoch
        return (
            dataset
            .batch(self._batch_size, drop_remainder=True)      # 2. group into training batches
            .prefetch(tf.data.AUTOTUNE)                        # 3. overlap data loading with training
        )
    
    def _Encode(self, text: str) -> numpy.ndarray:
        """
        Converts text into the ids of its characters.

        Args:
            text (str): the text
        Returns:
            numpy.ndarray of int32, shape (len(text),): the id of each character, 0 ([UNK]) for a character that is not in the vocabulary
        """
        return numpy.array([self._char_ids.get(char, 0) for char in text], dtype="int32")

    def test_GenerativeModel(self):
        print(f"\n=== {self.test_GenerativeModel.__name__} ===")
        temperature = self._temperature # The tests set their own temperatures: Generate() afterwards must use the one given to the constructor
        self._temperature = 0.5
        n_chars = 40
        pre = "SEFOE"
        text1 = self._generate_n_chars(n_chars, pre)
        assert len(text1) == n_chars + len(pre) , f"{bcolors.FAIL}Wrong length. Expected {n_chars + len(pre)} but got{len(text1)}{bcolors.DEFAULT}"
        text2 = self._generate_n_chars(n_chars, pre)
        assert len(text2) == n_chars + len(pre), f"{bcolors.FAIL}Wrong length. Expected {n_chars + len(pre)} but got{len(text2)}{bcolors.DEFAULT}"
        assert text1 != text2, f"{bcolors.FAIL}Expected different strings since temperature is > 0.0{bcolors.DEFAULT}"

        self._temperature = 0.0
        n_chars = 40
        pre = "What is "
        text1 = self._generate_n_chars(n_chars, pre)
        assert len(text1) == n_chars + len(pre) , f"{bcolors.FAIL}Wrong length. Expected {n_chars + len(pre)} but got{len(text1)}{bcolors.DEFAULT}"
        text2 = self._generate_n_chars(n_chars, pre)
        assert len(text2) == n_chars + len(pre), f"{bcolors.FAIL}Wrong length. Expected {n_chars + len(pre)} but got{len(text2)}{bcolors.DEFAULT}"
        assert text1 == text2, f"{bcolors.FAIL}Expected same strings since temperature is 0.0{bcolors.DEFAULT}"
        
        n_chars = 100
        pre = "W"
        text_l = self._generate_n_chars(n_chars, pre)
        used_voc = set(text_l)
        assert used_voc.issubset(self._vocab), f"{bcolors.FAIL}Something went wrong. Only characters in vocab can be produced." \
        f" Unexpected characters: {used_voc.difference(self._vocab)}{bcolors.DEFAULT}"
        self._temperature = temperature
        print(f"\n{bcolors.OKGREEN}All test passed!{bcolors.DEFAULT}")
    
if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='GRU Character Generation')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    parser.add_argument('-n', '--check-numerics', action='store_true', help='Debug NaN/inf: stop at the first operation that produces NaN or inf, and name it. Slows training down considerably')
    args = parser.parse_args()

    InitializeGPU()
    SetMemoryLimit(4096)
    if args.check_numerics:
        # Hunting the source of a NaN loss: training stops at the first operation that produces NaN, and the error names it.
        # Much slower, so only turn this on to debug.
        if keras.config.backend() == "jax":
            # jax_debug_nans: when a compiled function returns a NaN, JAX runs it again operation by operation and raises FloatingPointError at the first one that produces it
            import jax
            jax.config.update("jax_debug_nans", True)
        else:
            # Every operation's output is checked for NaN and inf, with an InvalidArgumentError whose "Detected at node ..." line names the layer and operation.
            # XLA is turned off too (see _jit_compile), so the error names the actual operation.
            tf.debugging.enable_check_numerics()
        print("Numeric checks enabled: training stops at the first NaN")
    #def __init__(self, path:str, model_path:str, rnn_units:int, embedding_dim: int, seq_length: int, batch_size: int, buffer_size:int, learning_rate:float, temperature: float):
    chargen = GRU_CharacterGeneration("data/shakespeare_data.txt", "models/GRU_CharacterGeneration.keras", 512, 256, 100, 64, 10000, 0.001, 0.8) # Temperature 0.8: the closer to 0, the more the text repeats itself. At 0, the most likely character every time, it repeats the same line over and over
    if args.check_numerics:
        chargen._jit_compile = False
    chargen.BuildTrainModel(100, args.retrain)
    chargen.Evaluate()
    chargen.test_GenerativeModel()
    user_input = input("Write the beginning of your sentence, the AI model will complete it. Your input is: ")
    print(chargen.Generate(user_input, 1000))
    print("\n" + "_" * 80)