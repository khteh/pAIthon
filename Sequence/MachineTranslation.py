import argparse, os, numpy, matplotlib.pyplot as plt
os.environ.setdefault("KERAS_BACKEND", "jax")
from keras import ops
from datetime import datetime, date
from faker import Faker
from tqdm import tqdm
from babel.dates import format_date
from pathlib import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable
from keras.utils import plot_model, to_categorical
from keras.callbacks import LambdaCallback
from keras.losses import CategoricalCrossentropy
from keras.layers import Bidirectional, Concatenate, Dot, Input, LSTM, RepeatVector, Dense, Softmax
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.models import load_model, Model
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.FigureUtils import SaveOrShow
from utils.GPU import InitializeGPU
from numpy.random import Generator, PCG64DXSM
from utils.TrainingUtils import CreateTensorBoardCallback, CreateCircuitBreakerCallback
from utils.TermColour import bcolors
rng = Generator(PCG64DXSM())

def _DateFormats():
    """
    Babel patterns of every combination of: weekday, day and month order, month form and year form, e.g. "friday 25th of december 2026", "fri dec 25 26".
    Babel patterns: 'y' is the calendar year; 'Y' is the week-based year, which differs in the last days of December.
    Ordinal days: Babel has no pattern for "st", "nd", "rd" or "th", so _load_date() replaces {o} with the day's suffix, quoted as literal text.
    """
    weekdays = ['', 'EEE ', 'EEEE '] # none, "fri ", "friday "
    orders = ['d {m}', 'dd {m}', 'd{o} {m}', "d{o} 'of' {m}", # day first: "5 dec", "05 dec", "5th dec", "5th of dec"
              '{m} d', '{m} d{o}'] # month first: "dec 5", "dec 5th"
    months = ['MMM', 'MMMM'] # "dec", "december"
    years = ['yyy', 'yy'] # "2026", "26"
    return [f"{weekday}{order.replace('{m}', month)} {year}" for weekday in weekdays for order in orders for month in months for year in years]

class MachineTranslation():
    """
    Nerual Machine Translation - Date translation
    Translate from human-readable date locale string to ISO-format date string.
    The model built in this module could be used to translate from one language into another. However, there is a caveat - language translation requires massive datasets and usually takes days of training on GPUs.
    """
    # Babel patterns of the generated dates: every combination of the parts in _DateFormats(), plus the numeric dates.
    # Why more patterns didn't need more data: the 75 patterns are built from a few parts, such as a weekday, a day with or without a suffix, and a short or long month. 
    # The model learns the parts, and every training date shows it several of them at once. So it effectively sees each part thousands of times, even though each whole pattern only appears about 133 times.
    FORMATS = _DateFormats() + ['short', # e.g. 25/12/26
            'd MM yy',  # e.g. 25 12 26
            'dd.MM.yy'] # e.g. 25.12.26
    # change this if you want it to work with another language
    LOCALES = ['en_SG']
    _path: str = None
    _fake: None
    _size:int = None # number of dates in the training set
    _val_size:int = None # number of dates in the validation set
    _test_size:int = None # number of dates in the test set
    _locale:str = None
    _Tx: int = None # length of the input sequence
    _Ty: int = None # length of the output sequence
    _dataset = None # training set: list of (human-readable, ISO-format) date strings
    _val_dataset = None
    _test_dataset = None
    _human_vocab = None
    _machine_vocab = None
    _inv_machine_vocab = None
    _X = None
    _Y = None
    _Xoh = None
    _Yoh = None
    _Xoh_val = None
    _Yoh_val = None
    _n_a:int = None # number of units for the pre-attention, bi-directional LSTM's hidden state 'a'
    _n_s:int = None # number of units for the post-attention LSTM's hidden state "s"
    
    # The following are the optimizer's hyperparameters
    _learning_rate: float = None
    _beta_1: float = None
    _beta_2: float = None
    _batch_size: int = None
    _decay: float = None
    
    _repeator: RepeatVector = None
    _concatenator: Concatenate = None
    _densor1: Dense = None
    _densor2: Dense = None
    _activator: Softmax = None
    _dot: Dot = None
    _model: Model = None
    _saved_model:bool = False
    _model_path:str = None
    def __init__(self, path:str, locale:str, size:int, tx:int, ty:int, n_a:int, n_s:int, learning_rate:float, beta1:float, beta2:float, decay:float, batchsize: int, val_size:int = 1000, test_size:int = 1000):
        self._locale = locale
        self._size = size
        self._val_size = val_size
        self._test_size = test_size
        self._Tx = tx
        self._Ty = ty
        self._n_a = n_a
        self._n_s = n_s
        self._learning_rate = learning_rate
        self._beta_1 = beta1
        self._beta_2 = beta2
        self._decay = decay
        self._batch_size = batchsize
        self._fake = Faker()
        self._PrepareData()
        # Defined shared layers as global variables
        self._repeator = RepeatVector(self._Tx, name='attention_repeat')
        self._concatenator = Concatenate(axis=-1, name='attention_concat')
        self._densor1 = Dense(10, activation = "tanh", name='attention_dense') # No L2: l2(0.1) shrinks the attention weights to ~0, so every input position gets the same energy and the attention is uniform. tanh is similar to sigmoid but the output is [-1, 1]
        self._densor2 = Dense(1, name='attention_energies') # Linear energies: softmax takes any real values, and a relu here can output 0 at every position and stop learning
        self._activator = Softmax(axis=1, name='attention_weights') # Softmax over the Tx input positions (axis 1 of energies (m, Tx, 1))
        self._dot = Dot(axes = 1, name='attention_context')
        self._model_path = path
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._model = load_model(self._model_path)
            self._saved_model = True

    def one_step_attention(self, a, s_prev):
        """
        Performs one step of attention: Outputs a context vector computed as a dot product of the attention weights
        "alphas" and the hidden states "a" of the Bi-LSTM.
        
        Arguments:
        a -- hidden state output of the Bi-LSTM, numpy-array of shape (m, Tx, 2*n_a)
        s_prev -- previous hidden state of the (post-attention) LSTM, numpy-array of shape (m, n_s)
        
        Returns:
        context -- context vector, input of the next (post-attention) LSTM cell
        """
        # Use repeator to repeat s_prev to be of shape (m, Tx, n_s) so that you can concatenate it with all hidden states "a" (≈ 1 line)
        s_prev = self._repeator(s_prev)
        # Use concatenator to concatenate a and s_prev on the last axis (≈ 1 line)
        # For grading purposes, please list 'a' first and 's_prev' second, in this order.
        concat = self._concatenator([a, s_prev])
        #print(f"a: {a.shape}, concat: {concat.shape}")
        # Use densor1 to propagate concat through a small fully-connected neural network to compute the "intermediate energies" variable e. (≈1 lines)
        e = self._densor1(concat)
        # Use densor2 to propagate e through a small fully-connected neural network to compute the "energies" variable energies. (≈1 lines)
        energies = self._densor2(e)
        # Use "activator" on "energies" to compute the attention weights "alphas" (≈ 1 line)
        alphas = self._activator(energies) # Softmax over the Tx input positions. This layer produces the attention weights.
        # Use dotor together with "alphas" and "a", in this order, to compute the context vector to be given to the next (post-attention) LSTM-cell (≈ 1 line)
        context = self._dot([alphas, a])
        #print(f"context: {context.shape} {context.numpy()}")
        return context

    def BuildModel(self, retrain: bool = False):
        """
        Build and compile a fresh model, unless a saved model was loaded and retrain is False.
        Arguments:
        retrain -- build a fresh model even if a saved model was loaded
        Tx -- length of the input sequence
        Ty -- length of the output sequence
        n_a -- hidden state size of the Bi-LSTM
        n_s -- hidden state size of the post-attention LSTM
        human_vocab_size -- size of the python dictionary "human_vocab"
        machine_vocab_size -- integer, optional, size of the python dictionary "machine_vocab"
                            This is not being used

        Returns:
        model -- Keras model instance
        """
        print(f"\n=== {self.BuildModel.__name__} ===")
        if self._model and not retrain:
            return
        # Define the inputs of your model with a shape (Tx, human_vocab_size)
        # Define s0 (initial hidden state) and c0 (initial cell state)
        # for the decoder LSTM with shape (n_s,)
        X = Input(shape=(self._Tx, len(self._human_vocab)))
        # initial hidden state
        s0 = Input(shape=(self._n_s,), name='s0')
        # initial cell state
        c0 = Input(shape=(self._n_s,), name='c0')
        # hidden state
        s = s0
        # cell state
        c = c0
        
        # Initialize empty list of outputs
        outputs = []
        
        # The encoder has the whole input before it starts and so, it can use Bidirectional
        a = Bidirectional(LSTM(units=self._n_a, return_sequences=True), name='BiLSTM Encoder')(X)

        # Please note, this is the post attention LSTM cell. These have to be REUSED in the following for loop instead of instantiating new layers.
        # The decoder produces its output one character at a time.
        post_activation_LSTM_cell = LSTM(self._n_s, return_state = True, name='LSTM Decoder') # Please do not modify this global variable.
        output_layer = Dense(len(self._machine_vocab), activation="softmax", kernel_regularizer=l2(0.1)) # Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected

        # Step 2: Iterate for Ty steps
        for t in range(self._Ty):
        
            # Step 2.A: Perform one step of the attention mechanism to get back the context vector at step t (≈ 1 line)
            context = self.one_step_attention(a, s)
            
            # Step 2.B: Apply the post-attention LSTM cell to the "context" vector. (≈ 1 line)
            # Don't forget to pass: initial_state = [hidden state, cell state] 
            # Remember: s = hidden state, c = cell state
            # Remember to pass in the previous hidden-state  𝑠⟨𝑡−1⟩ and cell-states  𝑐⟨𝑡−1⟩ of this LSTM
            _, s, c = post_activation_LSTM_cell(context, initial_state=[s, c])
            
            # Step 2.C: Apply Dense layer to the hidden state output of the post-attention LSTM (≈ 1 line)
            out = output_layer(s)
            
            # Step 2.D: Append "out" to the "outputs" list (≈ 1 line)
            outputs.append(out)
        
        # Step 3: Create model instance taking three inputs and returning the list of outputs. (≈ 1 line)
        self._model = Model(inputs=[X,s0,c0], outputs=outputs)
        """
        expected_summary = [['InputLayer', [(None, 30, 37)], 0],
                         ['InputLayer', [(None, 64)], 0],
                         ['Bidirectional', (None, 30, 64), 17920],
                         ['RepeatVector', (None, 30, 64), 0, 30],
                         ['Concatenate', (None, 30, 128), 0],
                         ['Dense', (None, 30, 10), 1290, 'tanh'],
                         ['Dense', (None, 30, 1), 11, 'relu'],
                         ['Activation', (None, 30, 1), 0],
                         ['Dot', (None, 1, 64), 0],
                         ['InputLayer', [(None, 64)], 0],
                         ['LSTM',[(None, 64), (None, 64), (None, 64)], 33024,[(None, 1, 64), (None, 64), (None, 64)],'tanh'],
                         ['Dense', (None, 11), 715, 'softmax']]
        """
        assert len(self._model.outputs) == 10, f"Wrong output shape. Expected 10 != {len(self._model.outputs)}"
        self._model.compile(
                loss=CategoricalCrossentropy(from_logits=False), # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to softmax activation which is typically used for multiclass classification
                optimizer=Adam(learning_rate=self._learning_rate, beta_1=self._beta_1, beta_2=self._beta_2, weight_decay=self._decay), # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
                # No metrics: Keras would report one accuracy per output, Ty of them. Train() reports the validation accuracies over whole dates instead.
            )
        self._model.summary()
        plot_model(
            self._model,
            to_file="output/MachineTranslation.png",
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            show_layer_activations=True)

    def Train(self, epochs:int, retrain: bool = False):
        print(f"\n=== {self.Train.__name__} ===")
        if not self._saved_model or retrain:
            s0 = numpy.zeros((len(self._Xoh), self._n_s))
            c0 = numpy.zeros((len(self._Xoh), self._n_s))
            outputs = list(self._Yoh.swapaxes(0,1))
            s0_val = numpy.zeros((len(self._Xoh_val), self._n_s))
            validation_data = ([self._Xoh_val, s0_val, s0_val], list(self._Yoh_val.swapaxes(0,1)))
            tensorboard = CreateTensorBoardCallback("MachineTranslation") # Create a new folder with current timestamp
            # Adds val_accuracy (per character) and val_exact_accuracy (whole dates) to each epoch's logs, which the progress bar prints and the history records
            accuracies = LambdaCallback(on_epoch_end=lambda epoch, logs: logs.update(zip(("val_exact_accuracy", "val_accuracy"), self._Accuracy(self._val_dataset))))
            history = self._model.fit([self._Xoh, s0, c0], outputs, validation_data=validation_data, epochs=epochs, batch_size=self._batch_size, callbacks=[accuracies, tensorboard])
            PlotModelHistory("Machine Translation", history)
            if self._model_path:
                self._model.save(self._model_path) # https://github.com/tensorflow/tensorflow/issues/100327
                print(f"Model saved to {self._model_path}.")

    def _Encode(self, dates):
        """
        One-hot encode human-readable dates: (len(dates), Tx, human_vocab_size)
        """
        return to_categorical([self._string_to_int(d, self._Tx, self._human_vocab) for d in dates], num_classes=len(self._human_vocab))

    def Predict(self, dates):
        """
        Translate all dates in one batch. Returns a list of ISO-format date strings.
        """
        s0 = numpy.zeros((len(dates), self._n_s))
        prediction = self._model.predict_on_batch([self._Encode(dates), s0, s0]) # Ty arrays of (len(dates), machine_vocab_size)
        ids = numpy.argmax(numpy.stack(prediction, axis=1), axis=-1) # (len(dates), Ty)
        return [''.join(self._int_to_string(row, self._inv_machine_vocab)) for row in ids]

    def _Accuracy(self, dataset):
        """
        (exact-date accuracy, per-character accuracy) of the model on dataset: a list of (human-readable, ISO-format) date strings.
        Exact-date: all Ty characters right.
        """
        predictions = self.Predict([h for h, _ in dataset])
        exact = numpy.mean([p == m for p, (_, m) in zip(predictions, dataset)])
        characters = numpy.mean([a == b for p, (_, m) in zip(predictions, dataset) for a, b in zip(p, m)])
        return float(exact), float(characters)

    def Evaluate(self):
        """
        Accuracy on the test set, which the model never sees during training. Returns the exact-date accuracy.
        """
        print(f"\n=== {self.Evaluate.__name__} ===")
        exact, characters = self._Accuracy(self._test_dataset)
        print(f"Test set ({len(self._test_dataset)} dates): exact-date accuracy {exact:.3f}, per-character accuracy {characters:.3f}")
        return exact

    def visualize_attentions(self, text):
        """
        Plot the attention map.
        """
        print(f"\n=== {self.visualize_attentions.__name__} ===")
        # Rebuild the decoder loop from the trained layers, found by name, with the attention weights "alphas" of every output step as outputs.
        X, s0, c0 = self._model.inputs
        layer = self._model.get_layer
        a = layer('BiLSTM Encoder')(X)
        s, c = s0, c0
        alphas = []
        for t in range(self._Ty):
            energies = layer('attention_energies')(layer('attention_dense')(layer('attention_concat')([a, layer('attention_repeat')(s)])))
            alpha = layer('attention_weights')(energies) # (m, Tx, 1)
            alphas.append(alpha)
            context = layer('attention_context')([alpha, a])
            _, s, c = layer('LSTM Decoder')(context, initial_state = [s, c])
        attention_model = Model(inputs=[X, s0, c0], outputs = alphas)
        zeros = numpy.zeros((1, self._n_s))
        alphas = attention_model.predict_on_batch([self._Encode([text]), zeros, zeros])
        attention_map = numpy.stack([numpy.asarray(alpha)[0, :, 0] for alpha in alphas]) # (Ty, Tx); each row sums to 1
        predicted_text = list(self.Predict([text])[0])
        text_ = list(text)
        
        # get the lengths of the string
        input_length = len(text)
        output_length = self._Ty

        # Plot the attention_map
        fig, ax = plt.subplots(1,1, constrained_layout=True, figsize=(20, 10)) # figsize = (width, height). constrained_layout sizes the margins, title and colorbar

        # add image
        img = ax.imshow(attention_map, interpolation='nearest', cmap='Blues')
        # Create an axes divider from the main axes
        divider = make_axes_locatable(ax)

        # Append a new axes for the colorbar at the "bottom", with a specific width and padding
        # The 'size' parameter controls the colorbar's thickness, and 'pad' controls the distance
        cax = divider.append_axes("bottom", size="5%", pad=1)
        cbar = fig.colorbar(img, cax=cax, orientation='horizontal')
        cbar.ax.tick_params(labelsize=18) # Change 14 to your desired font size
        cbar.set_label("Alpha value (Probability output of the 'softmax')", fontsize=20) # Change 16 to your desired font size

        # add labels
        ax.set_yticks(range(output_length))
        ax.set_yticklabels(predicted_text[:output_length])

        ax.set_xticks(range(input_length))
        ax.set_xticklabels(text_[:input_length], rotation=45)

        ax.set_xlabel('Input Sequence', fontsize=20)
        ax.set_ylabel('Output Sequence', fontsize=20)

        ax.tick_params(axis='both', labelsize=18) # On ax: plt.xticks() / plt.yticks() would act on the current axes, which is the colorbar's
        # add grid and legend
        ax.grid()
        fig.suptitle("Attention Map", fontsize=22, fontweight="bold")
        SaveOrShow(fig, "output/MachineTranslation_attention_map.png")

    def ModelStateTest(self):
        """
        Check if the model correctly updates the (next) `hidden state` and `cell state`.
        """
        print(f"\n=== {self.ModelStateTest.__name__} ===")
        # Create test inputs
        X_test = rng.random((1, self._Tx, len(self._human_vocab)))
        s0_test = numpy.zeros((1, self._n_s))
        c0_test = numpy.zeros((1, self._n_s))

        # Get the outputs of the model for all Ty time steps
        outputs = self._model.predict_on_batch([X_test, s0_test, c0_test])

        # Extract the hidden states (s) from the LSTM outputs for each time step
        hidden_states = [numpy.array(output) for output in outputs]

        # Check if consecutive hidden states are different
        for i in range(len(hidden_states) - 1):
            assert not numpy.allclose(hidden_states[i], hidden_states[i + 1]), (
                "Consecutive hidden states should be different.\n"
                "Check if the LSTM cell is using the correct previous states.\n"
                "Make sure you are using s and c, and NOT using s0 and c0 in Step 2.B."
            )
    
    def _PrepareData(self):
        print(f"\n=== {self._PrepareData.__name__} ===")
        """
        _size:int = None
        _locale:str = None
        _Tx: int = None
        _Ty: int = None
        _dataset = None
        _human_vocab = None
        _machine_vocab = None
        _inv_machine_vocab = None
        _X = None
        _Y = None
        _Xoh = None
        _Yoh = None
        _n_a:int = None# -- hidden state size of the Bi-LSTM
        _n_s:int = None# -- hidden state size of the post-attention LSTM
        """
        self._load_dataset()
        self._preprocess_data()
        print(f"size: {self._size}, validation: {len(self._val_dataset)}, test: {len(self._test_dataset)}, Tx: {self._Tx}, Ty: {self._Ty}, n_a: {self._n_a}, n_s: {self._n_s}, X: {self._X.shape}, Y: {self._Y.shape}, Xoh: {self._Xoh.shape}, Yoh: {self._Yoh.shape}")
        index = 0
        print(f"Source date: {self._dataset[index][0]}")
        print(f"Target date: {self._dataset[index][1]}")
        print(f"\nSource after preprocessing (indices): {self._X[index]}")
        print(f"Target after preprocessing (indices): {self._Y[index]}")
        print(f"\nSource after preprocessing (one-hot) {self._Xoh[index]}")
        print(f"Target after preprocessing (one-hot): {self._Yoh[index]}")

    def _load_date(self):
        """
            Loads some fake dates 
            :returns: tuple containing human readable string, machine readable string, and date object
        """
        dt = self._fake.date_object()
        format = str(rng.choice(self.FORMATS)).replace('{o}', f"'{self._OrdinalSuffix(dt.day)}'")
        try:
            human_readable = format_date(dt, format=format,  locale=self._locale)
            human_readable = human_readable.lower()
            human_readable = human_readable.replace(',','')
            machine_readable = dt.isoformat()
        except AttributeError as e:
            return None, None, None
        return human_readable, machine_readable, dt

    def _OrdinalSuffix(self, day:int):
        """
        English ordinal suffix of a day of the month: 1st, 2nd, 3rd, 4th, ..., 11th, 12th, 13th, ..., 21st, 22nd, 23rd, ..., 31st
        """
        return 'th' if 11 <= day <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')

    def _load_dataset(self):
        """
            Generates the training set of self._size dates and the vocabularies, from the training set only,
            then the validation and test sets of new dates: their human-readable strings occur neither in the training set nor in each other.
        """
        human_vocab = set()
        machine_vocab = set()
        self._dataset = []
        #Tx = 30
        for i in tqdm(range(self._size)):
            h, m, _ = self._load_date()
            if h is not None:
                self._dataset.append((h, m))
                human_vocab.update(tuple(h))
                machine_vocab.update(tuple(m))
        self._human_vocab = dict(zip(sorted(human_vocab) + ['<unk>', '<pad>'], list(range(len(human_vocab) + 2))))
        self._inv_machine_vocab = dict(enumerate(sorted(machine_vocab)))
        self._machine_vocab = {v:k for k,v in self._inv_machine_vocab.items()}
        seen = {h for h, _ in self._dataset}
        self._val_dataset = self._HeldOutDates(self._val_size, seen)
        self._test_dataset = self._HeldOutDates(self._test_size, seen)

    def _HeldOutDates(self, n:int, seen:set):
        """
        n dates whose human-readable strings are not in seen. Adds them to seen.
        """
        dates = []
        while len(dates) < n:
            h, m, _ = self._load_date()
            if h is not None and h not in seen:
                seen.add(h)
                dates.append((h, m))
        return dates

    def _Arrays(self, dataset):
        """
        Character ids X (m, Tx) and Y (m, Ty) of a dataset, and their one-hot encodings Xoh (m, Tx, human_vocab_size) and Yoh (m, Ty, machine_vocab_size).
        """
        X = numpy.array([self._string_to_int(h, self._Tx, self._human_vocab) for h, _ in dataset])
        Y = numpy.array([self._string_to_int(m, self._Ty, self._machine_vocab) for _, m in dataset])
        return X, Y, to_categorical(X, num_classes=len(self._human_vocab)), to_categorical(Y, num_classes=len(self._machine_vocab))

    def _preprocess_data(self):
        self._X, self._Y, self._Xoh, self._Yoh = self._Arrays(self._dataset)
        _, _, self._Xoh_val, self._Yoh_val = self._Arrays(self._val_dataset)

    def _string_to_int(self, string, length, vocab):
        """
        Converts all strings in the vocabulary into a list of integers representing the positions of the
        input string's characters in the "vocab"
        
        Arguments:
        string -- input string, e.g. 'Wed 10 Jul 2007'
        length -- the number of time steps you'd like, determines if the output will be padded or cut
        vocab -- vocabulary, dictionary used to index every character of your "string"
        
        Returns:
        rep -- list of integers (size = length) representing the position of the string's character in the vocabulary
        """
        #make lower to standardize
        string = string.lower()
        string = string.replace(',','')
        if len(string) > length:
            string = string[:length]
        rep = [vocab[x] if x in vocab else vocab['<unk>'] for x in string]
        if len(string) < length:
            rep += [vocab['<pad>']] * (length - len(string))
        #print (rep)
        return rep

    def _int_to_string(self, ints, inv_vocab):
        """
        Output a machine readable list of characters based on a list of indexes in the machine's vocabulary
        
        Arguments:
        ints -- list of integers representing indexes in the machine's vocabulary
        inv_vocab -- dictionary mapping machine readable indexes to machine readable characters 
        
        Returns:
        l -- list of characters corresponding to the indexes of ints thanks to the inv_vocab mapping
        """
        return [inv_vocab[i] for i in ints]

def one_step_attention_test():
    """
    Why more patterns didn't need more data: the 75 patterns are built from a few parts, such as a weekday, a day with or without a suffix, and a short or long month. 
    The model learns the parts, and every training date shows it several of them at once. So it effectively sees each part thousands of times, even though each whole pattern only appears about 133 times.
    """
    print(f"\n=== {one_step_attention_test.__name__} ===")
    m = 10000
    Tx = 35 # longest generated date: "wednesday 25th of september 2026", 32 characters
    Ty = 10
    n_a = 32
    n_s = 64
    # size: 10000, Tx: 30, Ty: 10, n_a: 32, n_s: 64, X: (10000, 30), Y: (10000, 10), Xoh: (10000, 30, 37), Yoh: (10000, 10, 11)
    # def __init__(self, path: str, locale:str, size:int, tx:int, ty:int, n_a:int, n_s:int, learning_rate:float, beta1:float, beta2:float, decay:float, batchsize: int):
    # lr=0.005, beta_1=0.9,beta_2=0.999,decay=0.01
    mt = MachineTranslation("models/MachineTranslation.keras", "en_SG", m, Tx, Ty, n_a, n_s, 0.005, 0.9, 0.999,0.01, 100)

    a = rng.uniform(low=0, high=1, size=(m, Tx, 2 * n_a)).astype(numpy.float32)
    s_prev = rng.uniform(low=0, high=1, size=(m, n_s)).astype(numpy.float32) * 1
    context = mt.one_step_attention(a, s_prev)
    
    #expected_output = numpy.load('data/expected_output_ex1.npy')

    assert ops.is_tensor(context), "Unexpected type. It should be a Tensor"
    assert tuple(context.shape) == (m, 1, n_s), "Unexpected output shape"
    #assert numpy.all(context.numpy() == expected_output), "Unexpected values in the result"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

def model_test(retrain:bool):
    """
    Why more patterns didn't need more data: the 75 patterns are built from a few parts, such as a weekday, a day with or without a suffix, and a short or long month. 
    The model learns the parts, and every training date shows it several of them at once. So it effectively sees each part thousands of times, even though each whole pattern only appears about 133 times.
    """
    print(f"\n=== {model_test.__name__} ===")
    m = 10000
    Tx = 35 # longest generated date: "wednesday 25th of september 2026", 32 characters
    Ty = 10
    n_a = 32
    n_s = 64
    # size: 10000, Tx: 30, Ty: 10, n_a: 32, n_s: 64, X: (10000, 30), Y: (10000, 10), Xoh: (10000, 30, 37), Yoh: (10000, 10, 11)
    # def __init__(self, path: str, locale:str, size:int, tx:int, ty:int, n_a:int, n_s:int, learning_rate:float, beta1:float, beta2:float, decay:float, batchsize: int):
    # lr=0.005, beta_1=0.9,beta_2=0.999,decay=0.01
    mt = MachineTranslation("models/MachineTranslation.keras", "en_SG", m, Tx, Ty, n_a, n_s, 0.005, 0.9, 0.999,0.01, 100) # Increasing epochs does not improve accuracy. Have to examine the training dataset!
    mt.BuildModel(retrain)
    mt.ModelStateTest()
    mt.Train(50, retrain)
    mt.Evaluate()
    print(f"date.today(): {date.today()}")
    print(f"datetime.now().date: {datetime.now().date()}")
    # Out-of-format check: two of these never occur in the generated dates: "21th" is a wrong ordinal (the generator writes "21st"), and 9 May 2018 was a Wednesday, not a Saturday. All the other examples use formats the model was trained on.
    EXAMPLES = ['3 May 1979', '5 April 09', '21th of August 2016', 'Tue 10 Jul 2007', 'Saturday May 9 2018', 'March 3 2021', 'March 3rd 2001', '1 March 2001', '4th May 2023', "25th December 2026", "31st October 2021", "3rd November 2022"]
    expected = ["1979-05-03", "2009-04-05", "2016-08-21", "2007-07-10", "2018-05-09", "2021-03-03", "2001-03-03", "2001-03-01", "2023-05-04", "2026-12-25", "2021-10-31", "2022-11-03"]
    predictions = mt.Predict(EXAMPLES)
    for d, truth, prediction in zip(EXAMPLES, expected, predictions):
        print(f"\nsource: {d}")
        print(f"{bcolors.OKGREEN if truth == prediction else bcolors.FAIL}Prediction: {prediction}{bcolors.DEFAULT}")
    mt.visualize_attentions("Friday, 25th December 2026")

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Neural Machine Translation - Date translation')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    InitializeGPU()
    one_step_attention_test()
    model_test(args.retrain) # https://github.com/tensorflow/tensorflow/issues/100327