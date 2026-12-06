import argparse, numpy, copy, os, tensorflow as tf, shutil, subprocess, wave
from itertools import zip_longest, groupby
from collections import OrderedDict
from pathlib import Path
from music21 import *
from mido import MidiFile
from keras import saving
from tensorflow.keras.saving import serialize_keras_object
from tensorflow.keras.layers import Dense, Activation, Dropout, Input, LSTM, Reshape, Layer, RepeatVector
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.regularizers import l2
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model, to_categorical
from tensorflow.keras.callbacks import TerminateOnNaN
from tqdm import tqdm
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from numpy.random import Generator, PCG64DXSM

from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateLearningRateScheduleCallback, CreateTensorBoardCallback
rng = Generator(PCG64DXSM())
# https://towardsdatascience.com/generating-music-using-deep-learning-cb5843a9d55e/
# https://github.com/evancchow/jazzml
# https://github.com/thamsuppp/MusicGenDL
# https://github.com/cuthbertLab/music21/issues/1813
# https://github.com/jisungk/deepjazz/issues/26
# https://github.com/thamsuppp/MusicGenDL/issues/4
#
# ---------------------------------------------------------------------------------------------------------------------
# NOTE ON MUSIC21 VERSIONS (why the original deepjazz / DeepLearning.AI preprocess.py fails on music21 >= 7)
# ---------------------------------------------------------------------------------------------------------------------
# The original code was written against music21 ~2.x (2016). Three behaviour changes break it on current music21:
#   1. converter.parse() now returns a Score whose FIRST element (score[0]) is a metadata.Metadata object. All of the
#      original's hard-coded indices (melody = midi_data[5], accompaniment = parts [0, 1, 6, 7]) are therefore off by
#      one: midi_data[5] is now "Piano Elec." (no voices, ends at beat 300) instead of "Guitar" (Pat Metheny's melody).
#      That is why `melody1, melody2 = ...getElementsByClass(stream.Voice)` raises "not enough values to unpack" and why
#      the measure/chord counts no longer match (the `assert len(chords) == len(measures)` at preprocess.py line 130).
#      Fix: index score.parts (Parts only, no Metadata) instead of the Score itself.
#   2. MIDI import now builds Measures, and Voices live INSIDE each Measure instead of directly under the Part. The
#      original "take the two Voices of the Part and merge voice 2 into voice 1" is equivalent to flattening the Part.
#   3. Imported MIDI is quantised by default (snapped to 16ths / triplets). This moves the melody's last note onto beat
#      548, the end of the solo window, which would otherwise create a stray one-note 20th measure.
# With these three fixes the pipeline reproduces the notebook: 19 measures/chords, 18 abstract grammars,
# ~211 grammar tokens with ~87 unique values (the notebook reports 90).
# ---------------------------------------------------------------------------------------------------------------------

# Part indices, counted in score.parts (i.e. WITHOUT the Metadata element). These match the original deepjazz numbering.
MELODY_PART = 5            # Guitar: Pat Metheny's solo line, the melody the model learns from
COMP_PARTS = [0, 1, 6, 7]  # Piano, Bass, Trumpet, French Horn: the accompaniment kept by the original author
# The accompanied solo occupies quarter-note offsets [476, 548) of "And Then I Knew" = 18 measures of 4/4.
SOLO_START, SOLO_END = 476, 548
@saving.register_keras_serializable()
class ArgMaxLayer(Layer):
    def call(self, x):
        return tf.math.argmax(x, axis=-1)
@saving.register_keras_serializable()
class OneHotLayer(Layer):
    _n_values: int = None
    def __init__(self, n_values:int, **kwargs):
        super().__init__(**kwargs)
        self._n_values = n_values
    def call(self, x):
        return tf.one_hot(x, self._n_values)
    def get_config(self):
        """
        get_config(): This method should return a dictionary containing all the arguments needed to reconstruct an instance of your class.
        """
        base_config = super().get_config()
        config = {
            "n_values": serialize_keras_object(self._n_values),
            # Serialize any other custom objects or non-base type 
        }
        return {**base_config, **config}
    
    @classmethod
    def from_config(cls, config):
        """
        from_config(): This is a class method that takes a configuration dictionary and returns a new instance of your class.
        """
        n_values_config = config.pop("n_values")
        n_values = tf.keras.saving.deserialize_keras_object(n_values_config)
        return cls(n_values, **config)
class LSTM_Jazz_Solo():
    """
    Train a model that predicts the next note in a style similar to the jazz music it's trained on. The training is contained in the weights and biases of the model. 
    Then, use those weights and biases in a new model that predicts a series of notes, and using the previous note to predict the next note. 
    The weights and biases are transferred to the new model using the global shared layers (`LSTM_cell`, `densor`, `reshaper`)
    """
    _name:str = None
    _path:str = None
    _circuit_breaker = None
    _chords = None
    _abstract_grammars = None
    _corpus = None
    _Tx: int = None # length of the sequences in the corpus. Tx LSTM cells where each cell is responsible for learning the following note based on the previous note and context.
    _Ty: int = None # #time steps to generate
    _X = None
    _Y = None
    _batch_size:int = None
    _N_values: int = None
    _indices_tones = None
    _hidden_dim: int = None
    _a0 = None
    _c0 = None
    _learning_rate:float = None
    _model: Model = None
    _inference_model: Model = None
    _model_path:str = None
    _inference_model_path:str = None
    def __init__(self, name:str, path:str, model_path, inference_model_path:str, tx:int, hidden_dim:int, values:int, learning_rate:float, batch_size:int):
        """
        name: used for the TensorBoard log folder.
        path: the source MIDI file (data/original_metheny.mid).
        model_path / inference_model_path: where the trained / inference models are saved and loaded from.
        tx: length of the sequences in the corpus. Tx LSTM cells where each cell is responsible for learning the following note based on the previous note and context.
        hidden_dim: n_a, the size of the LSTM hidden state (64 in the notebook).
        values: the EXPECTED number of unique musical values. It is only used as a sanity check: the real vocabulary size is
                whatever the data produces (87 with current music21; the notebook reports 90) and it is what sizes the
                Reshape / Dense layers. Pass None to skip the check.
        learning_rate / batch_size: Adam learning rate and the number of training windows m (60 in the notebook).
        """
        self._name = name
        self._path = path
        self._model_path = model_path
        self._inference_model_path = inference_model_path
        self._Tx = tx
        self._hidden_dim = hidden_dim
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        # _PrepareData() parses the MIDI, extracts the abstract grammars and sets self._N_values from the data.
        # It must run BEFORE the layers below are created, because their sizes depend on self._N_values.
        self._PrepareData()
        if values and values != self._N_values:
            print(f"WARNING: expected {values} unique values but the data has {self._N_values}. Using {self._N_values}.")
        # The three shared layers. Calling the SAME layer objects at every time step (in BuildTrainModel and
        # BuildInferenceModel) is what makes all Tx / Ty steps share one set of weights.
        self._reshaper = Reshape((1, self._N_values))                  # Used in Step 2.B of djmodel(), below
        self._LSTM_cell = LSTM(self._hidden_dim, return_state = True)  # Used in Step 2.C
        self._densor = Dense(self._N_values, activation='softmax')     # Used in Step 2.D
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            model = load_model(self._model_path)
            # A model saved before the grammar fix was trained on a different vocabulary (e.g. 211 per-measure chords).
            # Its input width would not match the new data, so ignore it and train from scratch.
            if model.inputs[0].shape[-1] != self._N_values:
                print(f"Saved model expects {model.inputs[0].shape[-1]} values but the data has {self._N_values}: ignoring it, a new model will be trained.")
            else:
                self._model = model
                # IMPORTANT: load_model() creates NEW layer objects. The self._LSTM_cell / self._densor created above are
                # still untrained, so point them at the loaded (trained) layers. Otherwise BuildInferenceModel() would
                # build the inference model from untrained weights and generate random notes.
                self._LSTM_cell = next(l for l in model.layers if isinstance(l, LSTM))
                self._densor = next(l for l in model.layers if isinstance(l, Dense))
                self._reshaper = next(l for l in model.layers if isinstance(l, Reshape))
        if self._model and self._inference_model_path and len(self._inference_model_path) and Path(self._inference_model_path).exists() and Path(self._inference_model_path).is_file():
            # Only reuse a saved inference model together with its trained model; on its own it could be stale.
            print(f"Using saved model {self._inference_model_path}...")
            self._inference_model = load_model(self._inference_model_path)
        # Early stopping watches validation LOSS, for this model and the two ResNet subclasses, which inherit it. With ~490 validation images,
        # accuracy moves in steps of ~0.2% and jumps around; loss changes smoothly and shows slow progress that accuracy hides.
        # With "val_accuracy", a ResNet152V2 RGB run stopped at epoch 47 while training accuracy and validation loss were still improving.
        # Patience 10 leaves the learning-rate schedule (TrainModel) room to act: it reduces after 5 epochs without an improvement of more
        # than 1e-4, while early stopping counts any improvement, so the learning rate can be halved several times before training stops.
        # Available metrics are: dense_accuracy,dense_accuracy_1,dense_accuracy_10,dense_accuracy_11,dense_accuracy_12,dense_accuracy_13,dense_accuracy_14,dense_accuracy_15,dense_accuracy_16,
        # dense_accuracy_17,dense_accuracy_18,dense_accuracy_19,dense_accuracy_2,dense_accuracy_20,dense_accuracy_21,dense_accuracy_22,dense_accuracy_23,dense_accuracy_24,dense_accuracy_25,
        # dense_accuracy_26,dense_accuracy_27,dense_accuracy_28,dense_accuracy_29,dense_accuracy_3,dense_accuracy_4,dense_accuracy_5,dense_accuracy_6,dense_accuracy_7,dense_accuracy_8,
        # dense_accuracy_9,dense_loss,loss
        #self._circuit_breaker = CreateCircuitBreakerCallback("val_loss", "min", 10)

    def BuildTrainModel(self, epochs:int, verbose:int = 0, retrain: bool = False):
        """
        #### Sequence generation uses a for-loop
        * If you're building an RNN where, at test time, the entire input sequence x1, x2, ..., x(T) is given in advance, then Keras has simple built-in functions to build the model. 
        * However, for **sequence generation, at test time you won't know all the values of x(t) in advance**.
        * Instead, you'll generate them one at a time using x(t) = y(t-1). 
            * The input at time "t" is the prediction at the previous time step "t-1".
        * So you'll need to implement your own for-loop to iterate over the time steps. 

        #### Shareable weights
        * The function `djmodel()` will call the LSTM layer $T_x$ times using a for-loop.
        * It is important that all $T_x$ copies have the same weights. 
            - The $T_x$ steps should have shared weights that aren't re-initialized.
        * Referencing a globally defined shared layer will utilize the same layer-object instance at each time step.
        * The key steps for implementing layers with shareable weights in Keras are: 
        1. Define the layer objects (you'll use global variables for this).
        2. Call these objects when propagating the input.

        #### 3 types of layers
        * The layer objects you need for global variables have been defined.  
            - [Reshape()](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Reshape): Reshapes an output to a certain shape.
            - [LSTM()](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM): Long Short-Term Memory layer
            - [Dense()](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense): A regular fully-connected neural network layer.

        Implement the djmodel composed of Tx LSTM cells where each cell is responsible
        for learning the following note based on the previous note and context.
        Each cell has the following schema: 
                [X_{t}, a_{t-1}, c0_{t-1}] -> RESHAPE() -> LSTM() -> DENSE()
        Arguments:
            Tx -- length of the sequences in the corpus
            LSTM_cell -- LSTM layer instance
            densor -- Dense layer instance
            reshaper -- Reshape layer instance
        
        Returns:
            model -- a keras instance model with inputs [X, a0, c0]
        """
        print(f"\n=== {self.BuildTrainModel.__name__} ===")
        new_model = not self._model
        if not self._model:
            # Get the shape of input values
            n_values = self._densor.units
            # Get the number of the hidden state vector
            n_a = self._LSTM_cell.units
            
            # Define the input layer and specify the shape
            X = Input(shape=(self._Tx, n_values)) 
            
            # Define the initial hidden state a0 and initial cell state c0
            # using `Input`
            a0 = Input(shape=(n_a,), name='a0')
            c0 = Input(shape=(n_a,), name='c0')
            a = a0
            c = c0
            # Step 1: Create empty list to append the outputs while you iterate (≈1 line)
            outputs = []
            
            # Step 2: Loop over tx
            for t in range(self._Tx):
                # Step 2.A: select the "t"th time step vector from X. 
                # X has the shape (m, Tx, n_values).
                # The shape of the 't' selection should be (n_values,).
                x = X[:,t,:]
                # Step 2.B: Use reshaper to reshape x to be (1, n_values) (≈1 line)
                x = self._reshaper(x)
                #assert (1, n_values) == x.shape
                # Step 2.C: Perform one step of the LSTM_cell
                _, a, c = self._LSTM_cell(x, initial_state=[a,c])
                # Step 2.D: Apply densor to the hidden state output of LSTM_Cell
                out = self._densor(a)
                # Step 2.E: append the output to "outputs"
                outputs.append(out)
            # Step 3: Create model instance
            self._model = Model(inputs=[X, a0, c0], outputs=outputs)
            self._model.compile(optimizer=Adam(learning_rate=self._learning_rate, beta_1=0.9, beta_2=0.999, weight_decay=0.01), loss=CategoricalCrossentropy(), metrics=["accuracy"] * len(outputs))
        self._model.summary()
        plot_model(
            self._model,
            to_file=f"output/LSTM_Jazz_Solo.png",
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            show_layer_activations=True)
        if new_model or retrain:
            # n_a used to be defined only inside "if not self._model:" above, so retraining a model loaded from disk
            # (-r with an existing models/LSTM_Jazz_Solo.keras) raised NameError. Read it from the shared layer instead.
            n_a = self._LSTM_cell.units
            # The initial hidden and cell states are zeros for every training window.
            self._a0 = numpy.zeros((self._batch_size, n_a))
            self._c0 = numpy.zeros((self._batch_size, n_a))
            # Remember that the shared layers changed, so BuildInferenceModel() rebuilds the inference model from them
            # instead of reusing a stale one saved after an earlier training run.
            self._trained = True
            tensorboard = CreateTensorBoardCallback(self._name) # Create a new folder with current timestamp
            # Halve the learning rate whenever validation loss hasn't improved for 5 epochs (early stopping waits 15), so the weights settle
            # and the late-epoch swings in validation accuracy and loss shrink. See utils/TrainingUtils.CreateLearningRateScheduleCallback.
            # TerminateOnNaN: stop at the first batch whose loss is NaN. A random NaN late in ResNet-50 training otherwise wasted another 10 epochs
            # (until early stopping) with useless NaN weights. Early stopping still restores the best epoch's weights when training ends, so the
            # saved model is the last good one.
            # dense_accuracy,dense_accuracy_1,dense_accuracy_10,dense_accuracy_11,dense_accuracy_12,dense_accuracy_13,dense_accuracy_14,dense_accuracy_15,dense_accuracy_16,dense_accuracy_17,
            # dense_accuracy_18,dense_accuracy_19,dense_accuracy_2,dense_accuracy_20,dense_accuracy_21,dense_accuracy_22,dense_accuracy_23,dense_accuracy_24,dense_accuracy_25,dense_accuracy_26,
            # dense_accuracy_27,dense_accuracy_28,dense_accuracy_29,dense_accuracy_3,dense_accuracy_4,dense_accuracy_5,dense_accuracy_6,dense_accuracy_7,dense_accuracy_8,dense_accuracy_9,
            # dense_loss,loss,learning_rate.
            callbacks=[tensorboard, TerminateOnNaN()]
            history = self._model.fit([self._X, self._a0, self._c0], list(self._Y), epochs=epochs, callbacks=callbacks, verbose=verbose)
            PlotModelHistory("LSTM Jazz Solo", history)
            if self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")

    def BuildInferenceModel(self, ty: int, retrain: bool = False):
        """
        Uses the trained "LSTM_cell" and "densor" from model() to generate a sequence of values.
        
        Arguments:
        LSTM_cell -- the trained "LSTM_cell" from model(), Keras layer object
        densor -- the trained "densor" from model(), Keras layer object
        Ty -- integer, number of time steps to generate
        
        Returns:
        inference_model -- Keras model instance
        """
        print(f"\n=== {self.BuildInferenceModel.__name__} ===")
        self._Ty = ty
        # Rebuild when asked to, when there is no inference model yet, or when the shared layers were (re)trained in this
        # run: a saved inference model holds its own copy of the weights, so after retraining it would be out of date.
        if retrain or not self._inference_model or getattr(self, '_trained', False):
            # Get the shape of input values
            n_values = self._densor.units
            # Get the number of the hidden state vector
            n_a = self._LSTM_cell.units
            
            # Define the input of your model with a shape 
            x0 = Input(shape=(1, n_values))
            
            # Define s0, initial hidden state for the decoder LSTM
            a0 = Input(shape=(n_a,), name='a0')
            c0 = Input(shape=(n_a,), name='c0')
            a = a0
            c = c0
            x = x0

            # Step 1: Create an empty list of "outputs" to later store your predicted values (≈1 line)
            outputs = []
            
            # Step 2: Loop over Ty and generate a value at every time step
            for t in range(self._Ty):
                # Step 2.A: Perform one step of LSTM_cell. Use "x", not "x0" (≈1 line)
                _, a, c = self._LSTM_cell(x, initial_state=[a,c])
                
                # Step 2.B: Apply Dense layer to the hidden state output of the LSTM_cell (≈1 line)
                out = self._densor(a)
                # Step 2.C: Append the prediction "out" to "outputs". out.shape = (None, 90) (≈1 line)
                outputs.append(out)
        
                # Step 2.D: 
                # Select the next value according to "out",
                # Set "x" to be the one-hot representation of the selected value
                # See instructions above.
                #print(f"out: {out.shape}")
                #x = tf.math.argmax(out, axis=-1)
                x = ArgMaxLayer()(out)
                #print(f"argmax: {x}")
                #x = tf.one_hot(x, n_values)
                x = OneHotLayer(n_values)(x)
                # Step 2.E: 
                # Use RepeatVector(1) to convert x into a tensor with shape=(None, 1, 90)
                x = RepeatVector(1)(x)
                
            # Step 3: Create model instance with the correct "inputs" and "outputs" (≈1 line)
            self._inference_model = Model(inputs=[x0,a0,c0], outputs=outputs)
            self._inference_model.summary()
            plot_model(
                self._inference_model,
                to_file=f"output/LSTM_Jazz_Solo_inference.png",
                show_shapes=True,
                show_dtype=True,
                show_layer_names=True,
                rankdir="TB",
                expand_nested=True,
                show_layer_activations=True)
            if self._inference_model_path:
                self._inference_model.save(self._inference_model_path)
                print(f"Model saved to {self._inference_model_path}.")
        else:
            # Reusing a saved inference model: its number of steps is fixed by how it was built, which may differ from ty.
            self._Ty = len(self._inference_model.outputs)

    def predict_and_sample(self, temperature: float = 0.0):
        """
        Predicts the next value of values using the inference model.

        x_initializer -- numpy array of shape (1, 1, N_values), all zeros: the same "start" vector that X[:, 0] holds during training
        a_initializer -- numpy array of shape (1, n_a), initializing the hidden state of the LSTM_cell
        c_initializer -- numpy array of shape (1, n_a), initializing the cell state of the LSTM_cell

        temperature -- 0 (default) reproduces the notebook: the inference model picks the argmax at every step. Because the
                       inputs are always zeros, argmax produces the SAME Ty values on every call, so every measure of the
                       generated solo is built from the same grammar (only the random note choices in _unparse_grammar differ).
                       temperature > 0 samples each value from softmax(log(p) / temperature) instead, stepping the trained
                       LSTM_cell / densor directly. Lower (e.g. 0.5) stays close to argmax, higher (e.g. 1.0) is more varied.

        Returns:
        results -- numpy-array of shape (Ty, N_values), matrix of one-hot vectors representing the values generated
        indices -- numpy-array of shape (Ty, 1), matrix of indices representing the values generated
        """
        n_values = self._N_values
        n_a = self._LSTM_cell.units
        if temperature and temperature > 0:
            # Step-by-step generation with the shared, trained layers. This is the same computation the inference model
            # performs (LSTM step -> Dense softmax -> feed the chosen value back in), except that the next value is
            # sampled instead of taken with argmax.
            x = numpy.zeros((1, 1, n_values), dtype=numpy.float32)
            a = numpy.zeros((1, n_a), dtype=numpy.float32)
            c = numpy.zeros((1, n_a), dtype=numpy.float32)
            chosen = []
            for _ in range(self._Ty):
                _, a, c = self._LSTM_cell(x, initial_state=[a, c])
                p = self._densor(a).numpy()[0].astype(numpy.float64)
                logp = numpy.log(p + 1e-12) / temperature      # temperature scaling in log space
                p = numpy.exp(logp - logp.max())               # subtract max for numerical stability
                p /= p.sum()
                idx = int(rng.choice(n_values, p=p))
                chosen.append(idx)
                x = numpy.zeros((1, 1, n_values), dtype=numpy.float32)
                x[0, 0, idx] = 1                               # one-hot of the chosen value is the next input
            indices = numpy.array(chosen).reshape(-1, 1)
        else:
            x_initializer = numpy.zeros((1, 1, n_values))
            a_initializer = numpy.zeros((1, n_a))
            c_initializer = numpy.zeros((1, n_a))
            # Step 1: Use your inference model to predict an output sequence given x_initializer, a_initializer and c_initializer.
            # pred is a list of Ty arrays, each of shape (1, N_values).
            pred = self._inference_model.predict([x_initializer, a_initializer, c_initializer], verbose=0)
            # Step 2: Convert "pred" into a numpy.array() of indices with the maximum probabilities -> shape (Ty, 1)
            indices = numpy.argmax(numpy.asarray(pred), axis=-1)
        # Step 3: Convert indices to one-hot vectors, the shape of the results should be (Ty, n_values)
        results = to_categorical(indices, num_classes=n_values)
        return results, indices

    def generate_music(self, path:str, temperature: float = 0.0, measures: int = None, clip: bool = False):
        """
        Improvises over the original piano chords, one measure at a time.
        Generates music using a model trained to learn musical patterns of a jazz soloist. Creates an audio stream
        to save the music and play it.

        For every measure of the original accompaniment, the model generates a sequence of abstract grammar values
        (e.g. "C,0.250,<m2,P-4>": a Chord tone lasting a 16th note, within a minor 2nd up / perfect 4th down of the
        previous note). _unparse_grammar() then turns each value into a concrete note that fits that measure's chords.

        Arguments:
        path -- output MIDI file. A .wav rendering is written next to it.
        temperature -- see predict_and_sample(). 0 = notebook behaviour (argmax).
        measures -- how many accompaniment measures to improvise over. None = notebook behaviour:
                    int(len(chords) / 3) - 1 = 5 measures (~9 s at 130 bpm). The maximum is len(chords) - 1 = 18 (~33 s).
        clip -- the notebook generates Ty = 50 values per measure, which add up to ~7-8 beats, so each "measure" spills
                into the next one and two melodic lines overlap. clip=True keeps only what fits in the measure's 4 beats.

        Returns:
        out_stream -- the music21 Stream that was written to the MIDI file
        """
        print(f"\n=== {self.generate_music.__name__} ===")
        # set up audio stream
        out_stream = stream.Stream()

        # Initialize chord variables
        curr_offset = 0.0                                     # variable used to write sounds to the Stream.
        # self._chords is an OrderedDict {measure number: [piano Chord, ...]}. Measure 0 holds only the header objects
        # (instrument, tempo, key, time signature) at offset 0, which is why the loop below starts at 1.
        num_chords = (measures + 1) if measures else int(len(self._chords) / 3)   # number of different set of chords
        num_chords = min(num_chords, len(self._chords))

        print("Predicting new values for different set of chords.")
        # Loop over the sets of chords. At each iteration generate a sequence of tones
        # and use the current chords to convert it into actual sounds
        for i in tqdm(range(1, num_chords)):

            # Retrieve current chord from stream
            curr_chords = stream.Voice()

            # Loop over the chords of the current set of chords. j.offset is the absolute offset in the song (e.g. 493.75);
            # "% 4" makes it relative to the start of the measure (1.75) so the chords line up with the generated notes,
            # whose offsets also start at 0 for each measure.
            for j in self._chords[i]:
                curr_chords.insert((j.offset % 4), j)

            # Generate a sequence of tones using the model. indices: (Ty, 1) -> flat list of Ty ints
            _, indices = self.predict_and_sample(temperature)
            indices = [int(p) for p in numpy.asarray(indices).reshape(-1)]
            # Map each index back to its abstract grammar string, e.g. 'S,0.250,<m3,P-4>'
            pred = [self._indices_tones[p] for p in indices]
            # The original always starts each measure with a chord tone of a 16th note, which gives _unparse_grammar
            # a first note to compute the <lower, upper> interval ranges of the following values from.
            predicted_tones = 'C,0.25 ' + ' '.join(pred)

            #### POST PROCESSING OF THE PREDICTED TONES ####
            # We will consider "A" and "X" as "C" tones. It is a common choice.
            predicted_tones = predicted_tones.replace(' A',' C').replace(' X',' C')

            # Pruning #1: smoothing measure (round durations up/down to multiples of a 16th note)
            predicted_tones = self._prune_grammar(predicted_tones)

            # Use predicted tones and current chords to generate sounds
            sounds = self._unparse_grammar(predicted_tones, curr_chords)

            # Pruning #2: removing repeated and too close together sounds
            sounds = self._prune_notes(sounds)

            # Quality assurance: clean up sounds
            sounds = self._clean_up_notes(sounds)

            if clip:
                # Keep only the notes that start inside this measure and cut the last one at the bar line.
                sounds = [s for s in sounds if s.offset < 4.0]
                for s in sounds:
                    s.quarterLength = min(s.quarterLength, 4.0 - s.offset)

            # Print number of tones/notes in sounds
            print(f'Generated {len([k for k in sounds if isinstance(k, note.Note)])} sounds using the predicted values for the set of chords ("{i}") and after pruning')

            # Insert sounds into the output stream
            for m in sounds:
                out_stream.insert(curr_offset + m.offset, m)
            for mc in curr_chords:
                out_stream.insert(curr_offset + mc.offset, mc)

            curr_offset += 4.0

        # Initialize tempo of the output stream with 130 bit per minute
        out_stream.insert(0.0, tempo.MetronomeMark(number=130))

        # Save audio stream to file
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        mf = midi.translate.streamToMidiFile(out_stream)
        mf.open(path, 'wb')
        mf.write()
        print(f"Your generated music is saved in {path}") # $ fluidsynth output/lstm_jazz.mid
        mf.close()
        self._mid2wav(path)
        return out_stream

    ''' Given a grammar string and chords for a measure, returns measure notes. '''
    def _unparse_grammar(self, m1_grammar, m1_chords):
        m1_elements = stream.Voice()
        currOffset = 0.0 # for recalculate last chord.
        prevElement = None
        for ix, grammarElement in enumerate(m1_grammar.split(' ')):
            terms = grammarElement.split(',')
            if len(terms) > 1:
                currOffset += float(terms[1]) # works just fine

            # Case 1: it's a rest. Just append
            if terms[0] == 'R':
                rNote = note.Rest(quarterLength = float(terms[1]))
                m1_elements.insert(currOffset, rNote)
                continue

            # Get the last chord first so you can find chord note, scale note, etc.
            try: 
                lastChord = [n for n in m1_chords if n.offset <= currOffset][-1]
            except IndexError:
                m1_chords[0].offset = 0.0
                lastChord = [n for n in m1_chords if n.offset <= currOffset][-1]

            # Case: no < > (should just be the first note) so generate from range
            # of lowest chord note to highest chord note (if not a chord note, else
            # just generate one of the actual chord notes). 

            # Case #1: if no < > to indicate next note range. Usually this lack of < >
            # is for the first note (no precedent), or for rests.
            if len(terms) == 2: # Case 1: if no < >.
                insertNote = note.Note() # default is C

                # Case C: chord note.
                if terms[0] == 'C':
                    insertNote = self.__generate_chord_tone(lastChord)

                # Case S: scale note.
                elif terms[0] == 'S':
                    insertNote = self.__generate_scale_tone(lastChord)

                # Case A: approach note.
                # Handle both A and X notes here for now.
                else:
                    insertNote = self.__generate_approach_tone(lastChord)

                # Update the stream of generated notes
                insertNote.quarterLength = float(terms[1])
                #print(f"insertNote: {insertNote}")
                if not insertNote.octave or insertNote.octave < 4:
                    insertNote.octave = 4
                m1_elements.insert(currOffset, insertNote)
                prevElement = insertNote
            # Case #2: if < > for the increment. Usually for notes after the first one.
            elif len(terms) >= 3:
                # Get lower, upper intervals and notes.
                interval1 = interval.Interval(terms[2].replace("<",''))
                interval2 = interval.Interval(terms[3].replace(">",''))
                if interval1.cents > interval2.cents:
                    upperInterval, lowerInterval = interval1, interval2
                else:
                    upperInterval, lowerInterval = interval2, interval1
                lowPitch = interval.transposePitch(prevElement.pitch, lowerInterval)
                highPitch = interval.transposePitch(prevElement.pitch, upperInterval)
                numNotes = int(highPitch.ps - lowPitch.ps + 1) # for range(s, e)

                # Case C: chord note, must be within increment (terms[2]).
                # First, transpose note with lowerInterval to get note that is
                # the lower bound. Then iterate over, and find valid notes. Then
                # choose randomly from those.
                
                if terms[0] == 'C':
                    relevantChordTones = []
                    for i in range(0, numNotes):
                        currNote = note.Note(lowPitch.transpose(i).simplifyEnharmonic())
                        if self. __is_chord_tone(lastChord, currNote):
                            relevantChordTones.append(currNote)
                    if len(relevantChordTones) > 1:
                        insertNote = rng.choice([i for i in relevantChordTones
                            if i.nameWithOctave != prevElement.nameWithOctave])
                    elif len(relevantChordTones) == 1:
                        insertNote = relevantChordTones[0]
                    else: # if no choices, set to prev element +-1 whole step
                        insertNote = prevElement.transpose(rng.choice([-2,2]))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(currOffset, insertNote)
                # Case S: scale note, must be within increment.
                elif terms[0] == 'S':
                    relevantScaleTones = []
                    for i in range(0, numNotes):
                        currNote = note.Note(lowPitch.transpose(i).simplifyEnharmonic())
                        if self. __is_scale_tone(lastChord, currNote):
                            relevantScaleTones.append(currNote)
                    if len(relevantScaleTones) > 1:
                        insertNote = rng.choice([i for i in relevantScaleTones
                            if i.nameWithOctave != prevElement.nameWithOctave])
                    elif len(relevantScaleTones) == 1:
                        insertNote = relevantScaleTones[0]
                    else: # if no choices, set to prev element +-1 whole step
                        insertNote = prevElement.transpose(rng.choice([-2,2]))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(currOffset, insertNote)

                # Case A: approach tone, must be within increment.
                # For now: handle both A and X cases.
                else:
                    relevantApproachTones = []
                    for i in range(0, numNotes):
                        currNote = note.Note(lowPitch.transpose(i).simplifyEnharmonic())
                        if self. __is_approach_tone(lastChord, currNote):
                            relevantApproachTones.append(currNote)
                    if len(relevantApproachTones) > 1:
                        insertNote = rng.choice([i for i in relevantApproachTones
                            if i.nameWithOctave != prevElement.nameWithOctave])
                    elif len(relevantApproachTones) == 1:
                        insertNote = relevantApproachTones[0]
                    else: # if no choices, set to prev element +-1 whole step
                        insertNote = prevElement.transpose(rng.choice([-2,2]))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(currOffset, insertNote)

                # update the previous element.
                prevElement = insertNote
        return m1_elements
    
    ''' Helper function to generate a chord tone. '''
    def __generate_chord_tone(self, lastChord):
        lastChordNoteNames = [p.nameWithOctave for p in lastChord.pitches]
        return note.Note(rng.choice(lastChordNoteNames))

    ''' Helper function to generate a scale tone. '''
    def __generate_scale_tone(self, lastChord):
        # Derive major or minor scales (minor if 'other') based on the quality
        # of the lastChord.
        scaleType = scale.WeightedHexatonicBlues() # minor pentatonic
        if lastChord.quality == 'major':
            scaleType = scale.MajorScale()
        # Can change later to deriveAll() for flexibility. If so then use list
        # comprehension of form [x for a in b for x in a].
        scales = scaleType.derive(lastChord) # use deriveAll() later for flexibility
        allPitches = list(set([pitch for pitch in scales.getPitches()]))
        allNoteNames = [i.name for i in allPitches] # octaves don't matter

        # Return a note (no octave here) in a scale that matches the lastChord.
        sNoteName = rng.choice(allNoteNames)
        lastChordSort = lastChord.sortAscending()
        sNoteOctave = rng.choice([i.octave for i in lastChordSort.pitches])
        sNote = note.Note(("%s%s" % (sNoteName, sNoteOctave)))
        return sNote

    ''' Helper function to generate an approach tone. '''
    def __generate_approach_tone(self, lastChord):
        sNote = self.__generate_scale_tone(lastChord)
        aNote = sNote.transpose(rng.choice([1, -1]))
        return aNote
    
    def _PrepareData(self):
        """
        What are musical "values"?
        You can informally think of each "value" as a note, which comprises a pitch and duration. For example, if you press down a specific piano key for 0.5 seconds, then you have just played a note. In music theory, a "value" is actually more complicated than this -- specifically, it also captures the information needed to play multiple notes at the same time.
        For example, when playing a music piece, you might press down two piano keys at the same time (playing multiple notes at the same time generates what's called a "chord"). But you don't need to worry about the details of music theory for this assignment.

        Concretely, a value here is one token of the ABSTRACT GRAMMAR used by deepjazz (Gillick, Tang & Keller, 2009):
            "<type>,<duration>[,<lower interval>,<upper interval>]"     e.g.  "S,0.250,<m2,P-4>"
            type      C = chord tone, S = scale tone, A = approach tone (a half step from a chord tone), X = other, R = rest
            duration  in quarter notes (0.250 = 16th note)
            <..>      the pitch range, relative to the previous note, that the next note must fall in
        A value does NOT store an absolute pitch: the pitch is chosen at generation time to fit whatever chord is playing.
        That is what lets a model trained on 18 measures improvise over any chord progression.

        Music as a sequence of values
        * This python module will obtain a dataset of values, and will use an RNN model to generate sequences of values.
        * With current music21 this gives ~87 unique values (the notebook reports 90).

        This replaces the earlier _extract_complex_grammar() (one chordified pitch-class set per measure). That approach could
        not work for this model: (a) music21 Chord objects hash by identity, so set(chords) made every measure a unique
        "value" (211 values for 211 measures, each seen exactly once: nothing to learn), and (b) generate_music() feeds the
        values to _prune_grammar() / _unparse_grammar(), which only understand grammar strings, not Chord.fullName text.
        """
        print(f"\n=== {self._PrepareData.__name__} ===")
        # 1. Parse the MIDI into the solo's melody measures and the piano chords of each measure.
        measures, self._chords = self._parse_midi()
        # 2. Turn every melody measure into one abstract grammar string (space-separated values).
        self._abstract_grammars = self._get_abstract_grammars(measures, self._chords)
        # 3. The corpus is the concatenation of all values; the vocabulary is the set of unique values.
        self._corpus, values, self._tones_indices, self._indices_tones = self._get_corpus_data(self._abstract_grammars)
        self._N_values = len(values)
        # 4. Cut the corpus into m = batch_size random windows of Tx values -> training X, Y.
        self._X, self._Y = self._data_processing()
        """
        Expected output with current music21:
        measures/chords: 19, abstract grammars: 18
        corpus length: 211, total # of unique values: 87
        X: (60, 30, 87)
        Y: (30, 60, 87)
        """
        print(f'measures/chords: {len(self._chords)}, abstract grammars: {len(self._abstract_grammars)}')
        print(f'corpus length: {len(self._corpus)}')
        print(f'number of training examples: {self._X.shape[0]}')
        print(f'Tx (length of sequence): {self._X.shape[1]}')
        print(f'total # of unique values: {self._N_values}')
        print(f'X: {self._X.shape}')
        print(f'Y: {self._Y.shape}')
        print(f'first values of the corpus: {self._corpus[:5]}')

    def _window(self, part_flat):
        """
        Return a flat Part with the header objects (instrument, tempo, key, time signature) at offset 0 plus the notes,
        chords and rests that START inside the solo window [SOLO_START, SOLO_END).

        The end boundary is excluded (the original used includeEndBoundary=True and then deleted the comp's extra last
        measure). With modern quantisation the melody's last note is snapped onto beat 548 too, so excluding the
        boundary is the clean way to get the same 18 musical measures for both melody and accompaniment.
        """
        out = stream.Part()
        for cls in (instrument.Instrument, tempo.MetronomeMark, key.KeySignature, meter.TimeSignature):
            for el in part_flat.getElementsByClass(cls):
                out.insert(0, el)
        for el in part_flat.getElementsByOffset(SOLO_START, SOLO_END, includeEndBoundary=False, mustBeginInSpan=True).notesAndRests:
            out.insert(el.offset, el)
        return out

    def _parse_midi(self):
        """
        Port of deepjazz's preprocess.__parse_midi() to current music21 (see the NOTE ON MUSIC21 VERSIONS at the top).

        Returns:
        measures -- OrderedDict {measure number: [Note / Rest, ...]} of the guitar solo, offsets absolute (476.0, ...)
        chords   -- OrderedDict {measure number: [Chord, ...]} of the piano part, same measure numbering
        Measure 0 of both holds only the header objects at offset 0.0; measures 1..18 hold the music.
        """
        score = converter.parse(self._path)
        # Fix #1: score.parts contains only the Parts. score[0] would be the Metadata object.
        parts = list(score.parts)
        print(f"Parts: {[p.partName for p in parts]}")

        # Fix #2: flattening the guitar Part merges the notes of every per-measure Voice into one timeline, which is what
        # the original "insert melody2 into melody1" loop did with the two Part-level Voices of old music21.
        melody_voice = stream.Voice()
        for el in parts[MELODY_PART].flatten().notesAndRests:
            if el.quarterLength == 0.0:
                el.quarterLength = 0.25          # zero-length grace notes would break the grammar durations
            melody_voice.insert(el.offset, el)
        # Change key signature to adhere to comp_stream (1 sharp, mode = major). Also add Electric Guitar.
        melody_voice.insert(0, instrument.ElectricGuitar())
        melody_voice.insert(0, key.KeySignature(sharps=1))

        # The accompaniment parts (Piano, Bass, Trumpet, French Horn) followed by the melody, each cut to the solo window.
        # Only solo_stream[0] (piano) and solo_stream[-1] (melody) are used below; the others are kept for parity with
        # the original code and for anyone who wants to add more accompaniment to the output.
        full_stream = [parts[i].flatten() for i in COMP_PARTS] + [melody_voice]
        solo_stream = [self._window(p) for p in full_stream]

        # Group the melody by measure: offset // 4 in 4/4 time. groupby() only groups CONSECUTIVE items, which works
        # because the stream is sorted by offset. Measures are renumbered 0, 1, 2, ... (0 = header objects).
        melody_stream = solo_stream[-1]
        measures = OrderedDict()
        offsetTuples = [(int(n.offset / 4), n) for n in melody_stream]
        for measureNum, (_, group) in enumerate(groupby(offsetTuples, lambda x: x[0])):
            measures[measureNum] = [n[1] for n in group]

        # Get the stream of chords: use just the piano, the only instrument that plays chords. Remove its single notes
        # and rests so only Chord objects (plus the header objects in measure 0) remain.
        chordStream = solo_stream[0]
        chordStream.removeByClass(note.Rest)
        chordStream.removeByClass(note.Note)
        offsetTuples_chords = [(int(n.offset / 4), n) for n in chordStream]
        chords = OrderedDict()
        for measureNum, (_, group) in enumerate(groupby(offsetTuples_chords, lambda x: x[0])):
            chords[measureNum] = [n[1] for n in group]

        # Every melody measure needs the chords of the same measure. If this fails, the window or part indices are wrong.
        assert len(chords) == len(measures), f"{len(chords)} chords vs {len(measures)} measures"
        return measures, chords

    def _get_abstract_grammars(self, measures, chords):
        """
        Convert each melody measure (with the chords of the same measure) into one abstract grammar string using
        _parse_melody(). Measure 0 (header objects only) is skipped, so 19 measures give 18 grammars.
        """
        abstract_grammars = []
        for ix in range(1, len(measures)):
            m = stream.Voice()
            for i in measures[ix]:
                m.insert(i.offset, i)
            c = stream.Voice()
            for j in chords[ix]:
                c.insert(j.offset, j)
            abstract_grammars.append(self._parse_melody(m, c))
        return abstract_grammars

    def _get_corpus_data(self, abstract_grammars):
        """
        Get corpus data from grammatical data.

        corpus      -- every value of every measure in order, e.g. ['C,0.667', 'C,0.333,<P1,d-5>', 'R,0.333', ...]
        values      -- the unique values, SORTED so that the value <-> index mapping is the same on every run. The original
                       used an unordered set(), so the indices changed between runs and a saved model could not be reused
                       with a freshly rebuilt mapping.
        val_indices -- {value: index}  used to one-hot encode the training data
        indices_val -- {index: value}  used to decode the model's predictions in generate_music()
        """
        corpus = [x for sublist in abstract_grammars for x in sublist.split(' ')]
        values = sorted(set(corpus))
        val_indices = {v: i for i, v in enumerate(values)}
        indices_val = {i: v for i, v in enumerate(values)}
        return corpus, values, val_indices, indices_val

    def _data_processing(self):
        """
        Cut the corpus into m = batch_size semi-redundant (randomly placed, possibly overlapping) windows of Tx values.

        X[i, t] is the one-hot of the t-th value of window i, EXCEPT X[i, 0], which stays all zeros: it is the "start"
        input, the same zero vector predict_and_sample() starts generation from.
        Y[i, t] is the one-hot of the value the model should predict at step t, i.e. X shifted left by one step
        (Y[i, t] = X[i, t + 1]). The last step's target stays zero.
        Y is returned as (Tx, m, N_values): the training model has Tx separate outputs (one Dense per step), and
        model.fit() expects one target array per output, so list(Y) gives Tx arrays of shape (m, N_values).
        """
        X = numpy.zeros((self._batch_size, self._Tx, self._N_values), dtype=numpy.float32)
        Y = numpy.zeros((self._batch_size, self._Tx, self._N_values), dtype=numpy.float32)
        for i in range(self._batch_size):
            random_idx = rng.choice(len(self._corpus) - self._Tx)
            corp_data = self._corpus[random_idx:(random_idx + self._Tx)]
            for j in range(self._Tx):
                idx = self._tones_indices[corp_data[j]]
                if j != 0:
                    X[i, j, idx] = 1
                    Y[i, j-1, idx] = 1
        Y = numpy.swapaxes(Y,0,1)
        return X, Y

    def _parse_melody(self, fullMeasureNotes, fullMeasureChords):
        # Remove extraneous elements.x
        measure = copy.deepcopy(fullMeasureNotes)
        chords = copy.deepcopy(fullMeasureChords)
        measure.removeByNotOfClass([note.Note, note.Rest])
        chords.removeByNotOfClass([chord.Chord])

        # Information for the start of the measure.
        # 1) measureStartTime: the offset for measure's start, e.g. 476.0.
        # 2) measureStartOffset: how long from the measure start to the first element.
        measureStartTime = measure[0].offset - (measure[0].offset % 4)
        measureStartOffset  = measure[0].offset - measureStartTime

        # Iterate over the notes and rests in measure, finding the grammar for each
        # note in the measure and adding an abstract grammatical string for it. 

        fullGrammar = ""
        prevNote = None # Store previous note. Need for interval.
        numNonRests = 0 # Number of non-rest elements. Need for updating prevNote.
        for ix, nr in enumerate(measure):
            # Get the last chord. If no last chord, then (assuming chords is of length
            # >0) shift first chord in chords to the beginning of the measure.
            try: 
                lastChord = [n for n in chords if n.offset <= nr.offset][-1]
            except IndexError:
                chords[0].offset = measureStartTime
                lastChord = [n for n in chords if n.offset <= nr.offset][-1]

            # FIRST, get type of note, e.g. R for Rest, C for Chord, etc.
            # Dealing with solo notes here. If unexpected chord: still call 'C'.
            elementType = ' '
            # R: First, check if it's a rest. Clearly a rest --> only one possibility.
            if isinstance(nr, note.Rest):
                elementType = 'R'
            # C: Next, check to see if note pitch is in the last chord.
            elif nr.name in lastChord.pitchNames or isinstance(nr, chord.Chord):
                elementType = 'C'
            # L: (Complement tone) Skip this for now.
            # S: Check if it's a scale tone.
            elif self.__is_scale_tone(lastChord, nr):
                elementType = 'S'
            # A: Check if it's an approach tone, i.e. +-1 halfstep chord tone.
            elif self.__is_approach_tone(lastChord, nr):
                elementType = 'A'
            # X: Otherwise, it's an arbitrary tone. Generate random note.
            else:
                elementType = 'X'

            # SECOND, get the length for each element. e.g. 8th note = R8, but
            # to simplify things you'll use the direct num, e.g. R,0.125
            if (ix == (len(measure)-1)):
                # formula for a in "a - b": start of measure (e.g. 476) + 4
                diff = measureStartTime + 4.0 - nr.offset
            else:
                diff = measure[ix + 1].offset - nr.offset

            # Combine into the note info.
            noteInfo = "%s,%.3f" % (elementType, nr.quarterLength) # back to diff

            # THIRD, get the deltas (max range up, max range down) based on where
            # the previous note was, +- minor 3. Skip rests (don't affect deltas).
            intervalInfo = ""
            if isinstance(nr, note.Note):
                numNonRests += 1
                if numNonRests == 1:
                    prevNote = nr
                else:
                    noteDist = interval.Interval(noteStart=prevNote, noteEnd=nr)
                    noteDistUpper = interval.add([noteDist, "m3"])
                    noteDistLower = interval.subtract([noteDist, "m3"])
                    intervalInfo = ",<%s,%s>" % (noteDistUpper.directedName, 
                        noteDistLower.directedName)
                    # print "Upper, lower: %s, %s" % (noteDistUpper,
                    #     noteDistLower)
                    # print "Upper, lower dnames: %s, %s" % (
                    #     noteDistUpper.directedName,
                    #     noteDistLower.directedName)
                    # print "The interval: %s" % (intervalInfo)
                    prevNote = nr

            # Return. Do lazy evaluation for real-time performance.
            grammarTerm = noteInfo + intervalInfo 
            fullGrammar += (grammarTerm + " ")
        return fullGrammar.rstrip()

    ''' Helper function to determine if a note is a scale tone. '''
    def __is_scale_tone(self, chord, note):
        # Method: generate all scales that have the chord notes th check if note is
        # in names

        # Derive major or minor scales (minor if 'other') based on the quality
        # of the chord.
        scaleType = scale.DorianScale() # i.e. minor pentatonic
        if chord.quality == 'major':
            scaleType = scale.MajorScale()
        # Can change later to deriveAll() for flexibility. If so then use list
        # comprehension of form [x for a in b for x in a].
        scales = scaleType.derive(chord) # use deriveAll() later for flexibility
        allPitches = list(set([pitch for pitch in scales.getPitches()]))
        allNoteNames = [i.name for i in allPitches] # octaves don't matter

        # Get note name. Return true if in the list of note names.
        noteName = note.name
        return (noteName in allNoteNames)

    ''' Helper function to determine if a note is an approach tone. '''
    def __is_approach_tone(self, chord, note):
        # Method: see if note is +/- 1 a chord tone.

        for chordPitch in chord.pitches:
            stepUp = chordPitch.transpose(1)
            stepDown = chordPitch.transpose(-1)
            if (note.name == stepDown.name or 
                note.name == stepDown.getEnharmonic().name or
                note.name == stepUp.name or
                note.name == stepUp.getEnharmonic().name):
                    return True
        return False

    ''' Helper function to determine if a note is a chord tone. '''
    def __is_chord_tone(self, lastChord, note):
        return (note.name in (p.name for p in lastChord.pitches))

    ''' Helper function to down num to the nearest multiple of mult. '''
    def __roundDown(self, num, mult):
        return (float(num) - (float(num) % mult))

    ''' Helper function to round up num to nearest multiple of mult. '''
    def __roundUp(self, num, mult):
        return self.__roundDown(num, mult) + mult

    ''' Helper function that, based on if upDown < 0 or upDown >= 0, rounds number 
        down or up respectively to nearest multiple of mult. '''
    def __roundUpDown(self, num, mult, upDown):
        if upDown < 0:
            return self.__roundDown(num, mult)
        else:
            return self.__roundUp(num, mult)

    ''' Helper function, from recipes, to iterate over list in chunks of n 
        length. '''
    def __grouper(self, iterable, n, fillvalue=None):
        args = [iter(iterable)] * n
        return zip_longest(*args, fillvalue=fillvalue)

    ''' Smooth the measure, ensuring that everything is in standard note lengths 
        (e.g., 0.125, 0.250, 0.333 ... ). '''
    def _prune_grammar(self, curr_grammar):
        pruned_grammar = curr_grammar.split(' ')
        for ix, gram in enumerate(pruned_grammar):
            terms = gram.split(',')
            #print(f"terms: {len(terms)} {terms}")
            if len(terms) > 1:
                terms[1] = str(self.__roundUpDown(float(terms[1]), 0.250, rng.choice([-1, 1])))
            pruned_grammar[ix] = ','.join(terms)
        pruned_grammar = ' '.join(pruned_grammar)

        return pruned_grammar

    ''' Remove repeated notes, and notes that are too close together. '''
    def _prune_notes(self, curr_notes):
        for n1, n2 in self.__grouper(curr_notes, n=2):
            if n2 == None: # corner case: odd-length list
                continue
            if isinstance(n1, note.Note) and isinstance(n2, note.Note):
                if n1.nameWithOctave == n2.nameWithOctave:
                    curr_notes.remove(n2)
        return curr_notes

    ''' Perform quality assurance on notes '''
    def _clean_up_notes(self, curr_notes):
        removeIxs = []
        for ix, m in enumerate(curr_notes):
            # QA1: ensure nothing is of 0 quarter note len, if so changes its len
            if (m.quarterLength == 0.0):
                m.quarterLength = 0.250
            # QA2: ensure no two melody notes have same offset, i.e. form a chord.
            # Sorted, so same offset would be consecutive notes.
            if (ix < (len(curr_notes) - 1)):
                if (m.offset == curr_notes[ix + 1].offset and
                    isinstance(curr_notes[ix + 1], note.Note)):
                    removeIxs.append((ix + 1))
        curr_notes = [i for ix, i in enumerate(curr_notes) if ix not in removeIxs]
        return curr_notes
    
    def _mid2wav(self, path):
        """
        Render the generated MIDI file to <path without extension>.wav so it can be listened to.

        Why the notebook's mid2wav() (which this method used to copy) sounds so bad:
        * Its _ticks_to_ms() did math.ceil((60000 / tempo) / ticks_per_beat). music21 writes 10080 ticks per quarter note,
          so that is ceil(461.5 / 10080) = 1 ms per tick instead of 0.0458 ms. Every note started and lasted ~22x too long,
          while the output buffer was sized from the real length (mid.length), so only the first second or two of notes
          survived, smeared into long overlapping drones.
        * note_to_freq(msg.note, 500) tuned A4 to 500 Hz instead of 440 Hz (~2.2 semitones sharp).
        * Pure sine waves. The notebook itself calls that parser "very limited"; its reference clip
          data/30s_trained_model.wav was rendered with a real MIDI synthesizer, not with mid2wav().

        This method uses FluidSynth with a General MIDI soundfont when both are available (real piano / guitar sounds,
        comparable to the notebook's reference clip). Install e.g. `sudo apt install fluidsynth fluid-soundfont-gm`, or set
        the SOUNDFONT environment variable to any .sf2 file. Otherwise it falls back to a small additive synthesizer with
        CORRECT timing, which is enough to judge the melody and rhythm.
        """
        wav_path = f"{Path(path).with_suffix('')}.wav"
        if self._fluidsynth(path, wav_path):
            print(f"Your generated music is rendered with fluidsynth to {wav_path}") # $ aplay output/lstm_jazz.wav
            return
        mid = MidiFile(path)
        # 1. Collect (start seconds, duration seconds, MIDI pitch, velocity) for every note.
        #    Iterating over a mido MidiFile (rather than its tracks) yields messages from all tracks merged in time order,
        #    with msg.time already converted to SECONDS using the file's own set_tempo events (130 bpm here), so no manual
        #    tick conversion (and no rounding error) is needed.
        notes, active, now = [], {}, 0.0
        for msg in mid:
            now += msg.time
            if msg.type == 'note_on' and msg.velocity > 0:
                # A note may be re-struck before it is released, so keep a FIFO list per (channel, pitch).
                active.setdefault((msg.channel, msg.note), []).append((now, msg.velocity))
            elif msg.type in ('note_off', 'note_on'):
                # 'note_on' with velocity 0 is the standard shorthand for 'note_off'.
                started = active.get((msg.channel, msg.note))
                if started:
                    start, velocity = started.pop(0)
                    notes.append((start, max(now - start, 0.03), msg.note, velocity))
        # 2. Mix every note into one mono buffer.
        sample_rate = 44100
        total = max((s + d for s, d, _, _ in notes), default=0) + 1.0   # +1 s for the release tails
        output = numpy.zeros(int(total * sample_rate))
        for start, duration, pitch, velocity in notes:
            tone = self._tone(self._note_to_freq(pitch), duration, velocity, sample_rate)
            i = int(start * sample_rate)
            output[i:i + len(tone)] += tone[:len(output) - i]
        # 3. Normalise to 80% of full scale (avoids clipping when many notes overlap) and write 16-bit PCM.
        output /= (numpy.max(numpy.abs(output)) + 1e-9) / 0.8
        with wave.open(wav_path, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes((output * 32767).astype(numpy.int16).tobytes())
        print(f"Your generated music is saved in {wav_path} (built-in synthesizer; install fluidsynth + a GM soundfont for real instruments)") # $ aplay output/lstm_jazz.wav

    def _fluidsynth(self, mid_path, wav_path) -> bool:
        """
        Render with the fluidsynth command line tool if it and a soundfont exist. Returns False if not available.
        -ni: no shell, no MIDI input; -F: write the audio to a file; -r: sample rate.
        """
        fluidsynth = shutil.which('fluidsynth')
        candidates = [os.environ.get('SOUNDFONT', ''), '/usr/share/sounds/sf2/FluidR3_GM.sf2',
                      '/usr/share/soundfonts/FluidR3_GM.sf2', '/usr/share/sounds/sf2/default-GM.sf2']
        soundfont = next((p for p in candidates if p and Path(p).is_file()), None)
        if not (fluidsynth and soundfont):
            return False
        subprocess.run([fluidsynth, '-ni', '-F', wav_path, '-r', '44100', soundfont, mid_path], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True

    def _tone(self, freq: float, duration: float, velocity: int, sample_rate: int):
        """
        One note of the fallback synthesizer: an electric-piano-like tone.
        * 4 harmonics (1x, 2x, 3x, 4x the frequency) with falling amplitudes give a fuller sound than a pure sine.
        * Exponential decay, faster for higher notes, like a struck or plucked string.
        * 5 ms attack and a 250 ms release after the note ends, to avoid clicks.
        * Loudness scales with the MIDI velocity (0-127).
        """
        release = 0.25
        t = numpy.arange(int((duration + release) * sample_rate)) / sample_rate
        tone = (numpy.sin(2 * numpy.pi * freq * t) + 0.45 * numpy.sin(2 * numpy.pi * 2 * freq * t)
                + 0.2 * numpy.sin(2 * numpy.pi * 3 * freq * t) + 0.08 * numpy.sin(2 * numpy.pi * 4 * freq * t))
        envelope = numpy.exp(-t * (2.5 + freq / 400.0))                          # decay
        envelope *= numpy.minimum(1.0, t / 0.005)                                # attack
        envelope *= numpy.where(t > duration, numpy.clip((duration + release - t) / release, 0, 1), 1.0)  # release
        return (velocity / 127.0) * tone * envelope

    def _note_to_freq(self, note, concert_A=440.0):
        '''
        MIDI note number -> frequency in Hz. MIDI note 69 is A4 = concert_A (440 Hz standard tuning).
        from wikipedia: http://en.wikipedia.org/wiki/MIDI_Tuning_Standard#Frequency_values
        '''
        return (2.0 ** ((note - 69) / 12.0)) * concert_A

if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:

    Examples (run from the repository root, so that data/, models/, output/ and utils/ resolve):
        python -m Sequence.LSTM_Jazz_Solo -r                                 # retrain, notebook settings (5 measures)
        python -m Sequence.LSTM_Jazz_Solo -m 18 -t 0.7 -c                    # whole 18-measure progression, sampled, clipped
    """
    parser = argparse.ArgumentParser(description='LSTM Jazz Solo Music Generation')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    parser.add_argument('-e', '--epochs', type=int, default=100, help='Training epochs (the notebook uses 100)')
    parser.add_argument('-t', '--temperature', type=float, default=0.75, help='0 = argmax like the notebook; >0 samples (e.g. 0.7) for more varied measures')
    parser.add_argument('-m', '--measures', type=int, default=18, help='Accompaniment measures to improvise over (default: notebook = 5, max 18)')
    parser.add_argument('-c', '--clip', action='store_true', help='Trim each generated measure to 4 beats so measures do not overlap')
    args = parser.parse_args()

    # LSTM_Jazz_Solo(name, path, model_path, inference_model_path, tx, hidden_dim, values, learning_rate, batch_size)
    # values=90 is what the notebook reports; it is only checked, the real size comes from the data (87 with current music21).
    jazz = LSTM_Jazz_Solo("LSTM_Jazz_Solo", "data/original_metheny.mid", "models/LSTM_Jazz_Solo.keras", "models/LSTM_Jazz_Solo_Inference.keras", 30, 64, 90, 0.01, 60)
    # Previously BuildTrainModel(300, args.retrain): the flag landed in the `verbose` parameter, so -r never retrained.
    jazz.BuildTrainModel(args.epochs, retrain=args.retrain)
    # Ty = 50 values per measure, as in the notebook (100 made every measure spill ~15 beats into the following ones).
    jazz.BuildInferenceModel(50, args.retrain)
    results, indices = jazz.predict_and_sample()
    print(f"numpy.argmax(results[12]): {numpy.argmax(results[12])}")
    print(f"numpy.argmax(results[17]): {numpy.argmax(results[17])}")
    print(f"list(indices[12:18]): {list(indices[12:18].reshape(-1))}")
    jazz.generate_music("output/lstm_jazz.midi", temperature=args.temperature, measures=args.measures, clip=args.clip)
