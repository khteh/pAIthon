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
from tensorflow.keras.callbacks import TerminateOnNaN, Callback
from tqdm import tqdm
from utils.GPU import InitializeGPU
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateLearningRateScheduleCallback, CreateTensorBoardCallback
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())
# https://towardsdatascience.com/generating-music-using-deep-learning-cb5843a9d55e/
# https://github.com/evancchow/jazzml
# https://github.com/thamsuppp/MusicGenDL
# Lakh MIDI Dataset:
# https://colinraffel.com/projects/lmd/
# https://github.com/imsparsh/lakh-midi-dataset-clean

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
# With these three fixes, the accompanied part of the solo (beats 476-548, ORIGINAL_SECTIONS) parses into 18 abstract
# grammars: 211 grammar values, 87 of them unique.
# ---------------------------------------------------------------------------------------------------------------------

# Part indices, counted in score.parts (i.e. WITHOUT the Metadata element). These match the original deepjazz numbering.
MELODY_PART = 5             # Guitar: Pat Metheny's line, the melody the model learns from
CHORD_PART = 0              # Piano: the original's only source of chords
HARMONY_PARTS = [0, 1, 3]   # Piano, Bass, Strings: combined (see _segment_harmony) where the piano plays no chords
BASS_PART = 1               # Bass: supplies the lowest note (root / inversion) of the derived chords
MIN_HARMONY_PITCHES = 3     # a derived chord needs >= 3 distinct pitch classes, otherwise the previous chord carries on
HARMONY_SEGMENT = 2.0       # derive one chord per half measure (2 quarter notes), the usual rate of chord changes here
HARMONY_MIN_SHARE = 0.5     # keep a pitch class only if it sounds for >= 50% of the segment (drops passing notes)
HARMONY_MAX_PITCHES = 4     # at most 4 pitch classes per derived chord (bass + 3), i.e. up to a seventh chord
# Effect of the derived harmony (vs the earlier chordify() slices), FULL_SOLO + THEME_SECTIONS, 20 epochs, dropout 0.5:
#   melody note labels in derived measures   C 80% / S 11% / A 9%  ->  C 65% / S 25% / A 7%  (piano measures: 65 / 25 / 8)
#   held-out score (same folds as below)     2.53 -> 2.56 (share 0.35: 2.52, max 5: 2.51), all within the +-0.2 seed spread
# i.e. labels now mean the same in every measure and the backing is a clean 4-note voicing instead of 6-7 note clusters,
# but the held-out test is too small to show a change in prediction quality either way.

# ---------------------------------------------------------------------------------------------------------------------
# TRAINING SECTIONS: (start, end) in quarter-note offsets, end excluded. 4 quarter notes = 1 measure of 4/4.
# ---------------------------------------------------------------------------------------------------------------------
# The original used only (476, 548): the 18 measures where the piano accompanies the guitar solo. That is a tiny corpus
# (~211 values, many seen only once or twice), so the LSTM mostly memorises it. Per-measure analysis of the guitar part
# (measure number = offset // 4):
#   measures  11-18 (44-76)    theme, single-note melody over piano chords             -> usable
#   measures  21-26 (84-108)   guitar strums chords (comping)                          -> excluded
#   measures  27-34 (108-140)  theme again, single-note melody over piano chords       -> usable
#   measures  52-64 (208-260)  guitar strums chords                                    -> excluded
#   measures  65-118 (260-476) dense single-note SOLO; harmony from strings + bass     -> usable (54 measures)
#   measures 119-136 (476-548) the solo continues, piano chords: the original window   -> usable (18 measures)
#   measures 154-168 (616-676) guitar strums chords                                    -> excluded
#   measures 177-216 (708-868) outro: one 3-note riff repeated every 4 measures        -> excluded (teaches repetition)
# FULL_SOLO is the whole improvised solo (72 measures, 4x the original). THEME_SECTIONS add the composed theme: more data,
# but composed rather than improvised. ORIGINAL_SECTIONS is only the accompanied part of the solo (18 measures).
ORIGINAL_SECTIONS = [(476, 548)]
# Held-out evaluation (3 folds of 4 measures inside 476-548, each left out of training, 3 seeds each). Score = average
# -log P(value type and duration) on the unseen measures, lower is better; it is comparable across vocabulary sizes:
#   training recipe                      ORIGINAL_SECTIONS   FULL_SOLO + THEME_SECTIONS
#   100 epochs, no dropout                    3.66                 3.73     <- more data alone does NOT help: memorised
#   40 epochs, dropout 0.3                    3.53                 2.88
#   20 epochs, dropout 0.3                    3.05                 2.59
#   20 epochs, dropout 0.5                     -                   2.54     <- dropout chosen (train score 1.60: still learning)
#   10 epochs, dropout 0.3                     -                   2.47     (train score 2.35: barely learned anything)
# The larger corpus also covers 89% of the unseen values, against 67% for ORIGINAL_SECTIONS.
FULL_SOLO = [(260, 548)]
THEME_SECTIONS = [(44, 76), (108, 140)]
# Dropout on the LSTM's inputs during training only (Keras disables it at prediction time). Together with fewer epochs
# (DEFAULT_EPOCHS = 9, see NUMBER OF EPOCHS below) it stops the model from memorising the corpus: see the evaluation above.
LSTM_DROPOUT = 0.5

# ---------------------------------------------------------------------------------------------------------------------
# NUMBER OF EPOCHS
# ---------------------------------------------------------------------------------------------------------------------
# Default: a fixed DEFAULT_EPOCHS = 9, on all measures. Found with a per-epoch sweep: FULL_SOLO + THEME_SECTIONS, dropout 0.5,
# 3 held-out folds of 4 measures x 5 seeds, held-out score (-log P(value type and duration), lower is better) after every
# epoch, averaged:
#   epoch     1     5     7     9    11    13    15    17    20    25    30    40
#   score  2.61  2.54  2.49  2.46  2.47  2.48  2.49  2.51  2.56  2.62  2.67  2.79
# Epoch 9 is the lowest; epochs 7-15 are within one standard error of it. 20 (the earlier default) is measurably worse, and
# 100 is far worse: the model memorises the training measures.
# The optimum depends on the setup (sections, dropout, learning rate), so 9 is only tuned for the default sections. For other
# setups use --early-stopping, which finds the epoch count per run:
#   Phase 1: hold out VALIDATION_SHARE of the measures (whole measures, in contiguous blocks of up to VALIDATION_BLOCK, spread
#            through the sections), train on the rest, and after every epoch score the held-out measures (CoarseValidation).
#            Stop when the score has not improved for EARLY_STOPPING_PATIENCE epochs (or at -e, default MAX_EPOCHS); the
#            epoch with the best score is this run's optimal epoch count.
#   Phase 2 (RETRAIN_ON_ALL_DATA): reset the weights to their initial values and train on ALL measures for exactly that many
#            epochs, so the 15% used for validation is not lost to the final model.
# Early stopping watches the TYPE-AND-DURATION score, not Keras's val_loss. val_loss scores the exact grammar value, and
# half of the values occur only once: many values in the held-out measures never appear in the training measures, so
# val_loss rises from the first epoch whatever the model learns. Tested on the same folds and seeds:
#   early stopping on val_loss                picked 1 epoch in 14 of 15 runs      score 2.59
#   early stopping on type-and-duration       picked 6-11 epochs (median 8; once 1) score 2.49
#   fixed 9 epochs (default)                                                       score 2.44-2.47
# So early stopping finds the right range by itself but does not beat the tuned fixed value, and it takes about twice as long.
# Whole measures, not random windows, are held out: training windows overlap, so a validation window cut from the same
# stretch of music would share most of its values with training windows and make the validation score look too good.
# If the held-out measures are too short to form a window of Tx values (very small sections), --early-stopping falls back
# to DEFAULT_EPOCHS.
DEFAULT_EPOCHS = 9
VALIDATION_SHARE = 0.15
VALIDATION_BLOCK = 4          # measures per held-out block (consecutive measures are correlated, so keep them together)
VALIDATION_STRIDE = 2         # validation windows are cut every 2 values (deterministic, unlike the random training windows)
EARLY_STOPPING_PATIENCE = 10
MAX_EPOCHS = 200              # upper limit for phase 1 when -e is not given; early stopping normally ends far sooner
RETRAIN_ON_ALL_DATA = True
class CoarseValidation(Callback):
    """
    After every epoch, score the validation windows by VALUE TYPE AND DURATION (e.g. "S,0.250"), ignoring the interval part
    "<m2,P-4>", and store the result in logs["val_coarse_nll"] so EarlyStopping can monitor it.

    score = mean over all validation steps of -log P(type and duration of the true next value), where P sums the model's
    probabilities over every value with that type and duration. This is the score used to tune DEFAULT_EPOCHS. Unlike Keras's
    val_loss it does not explode for values the training measures never contain (see NUMBER OF EPOCHS).
    Must come BEFORE the EarlyStopping callback in the callbacks list: Keras passes the same logs dict along the list.

    nll stands for negative log-likelihood, a standard concept: the same quantity as categorical cross-entropy, the loss this model trains with.
    coarse is the new part: it scores a simplified version of each grammar value.    
    """
    def __init__(self, inputs, Y, indices_tones):
        super().__init__()
        self._inputs = inputs                                   # [X_val, a0, c0]
        n_values = len(indices_tones)
        keys = sorted({",".join(indices_tones[i].split(",")[:2]) for i in range(n_values)})
        # G maps each value to its (type, duration) group: one-hot matrix of shape (N_values, number of groups)
        self._G = numpy.zeros((n_values, len(keys)), dtype=numpy.float32)
        for i in range(n_values):
            self._G[i, keys.index(",".join(indices_tones[i].split(",")[:2]))] = 1
        self._target = numpy.asarray(Y) @ self._G               # (Tx, m, groups) one-hot group targets
        self._mask = self._target.sum(-1) > 0                   # steps that have a target (the last step of a window has none)

    def on_epoch_end(self, epoch, logs=None):
        P = numpy.stack(self.model.predict(self._inputs, verbose=0)) @ self._G   # (Tx, m, groups) group probabilities
        p_true = (P * self._target).sum(-1)[self._mask]
        logs["val_coarse_nll"] = float(-numpy.log(numpy.clip(p_true, 1e-6, None)).mean())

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
    def __init__(self, name:str, path:str, model_path, inference_model_path:str, tx:int, hidden_dim:int, values:int, learning_rate:float, batch_size:int, sections: list = None):
        """
        name: used for the TensorBoard log folder.
        path: the source MIDI file (data/original_metheny.mid).
        model_path / inference_model_path: where the trained / inference models are saved and loaded from.
        tx: length of the sequences in the corpus. Tx LSTM cells where each cell is responsible for learning the following note based on the previous note and context.
        hidden_dim: n_a, the size of the LSTM hidden state (64).
        values: the EXPECTED number of unique musical values. It is only used as a sanity check: the real vocabulary size is
                whatever the data produces (218 for the default sections, 87 for ORIGINAL_SECTIONS) and it is what sizes the
                Reshape / Dense layers. Pass None to skip the check.
        learning_rate: Adam learning rate.
        batch_size: the number of random training windows m. Despite the name it is the size of the training SET, not the
                mini-batch size of model.fit(). Pass None to scale it with the corpus: round(60 * corpus length / 211),
                i.e. 60 windows of 30 values per 211 values, so every value is covered several times (262 windows for the
                default sections, 60 for ORIGINAL_SECTIONS).
        sections: list of (start, end) quarter-note offsets of the song to learn from (see TRAINING SECTIONS at the top).
                Default FULL_SOLO + THEME_SECTIONS.
        """
        self._name = name
        self._path = path
        self._model_path = model_path
        self._inference_model_path = inference_model_path
        self._Tx = tx
        self._hidden_dim = hidden_dim
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        self._sections = sections or (FULL_SOLO + THEME_SECTIONS)
        # _PrepareData() parses the MIDI, extracts the abstract grammars and sets self._N_values from the data.
        # It must run BEFORE the layers below are created, because their sizes depend on self._N_values.
        self._PrepareData()
        if values and values != self._N_values:
            print(f"WARNING: expected {values} unique values but the data has {self._N_values}. Using {self._N_values}.")
        # The three shared layers. Calling the SAME layer objects at every time step (in BuildTrainModel and
        # BuildInferenceModel) is what makes all Tx / Ty steps share one set of weights.
        self._reshaper = Reshape((1, self._N_values))                  # Used in Step 2.B of djmodel(), below
        self._LSTM_cell = LSTM(self._hidden_dim, return_state = True, dropout = LSTM_DROPOUT)  # Used in Step 2.C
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
        self._circuit_breaker = CreateCircuitBreakerCallback("val_coarse_nll", "min", EARLY_STOPPING_PATIENCE)

    def BuildTrainModel(self, epochs:int = None, verbose:int = 0, retrain: bool = False, early_stopping: bool = False):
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
        if retrain and self._model:
            # -r with a saved model: start from scratch with fresh (randomly initialised) layers. Continuing from the saved,
            # already trained weights would make phase 1 meaningless: the validation loss would be at its lowest within the
            # first epoch or two, so early stopping would report an "optimal" epoch count that says nothing about training.
            self._reshaper = Reshape((1, self._N_values))
            self._LSTM_cell = LSTM(self._hidden_dim, return_state = True, dropout = LSTM_DROPOUT)
            self._densor = Dense(self._N_values, activation='softmax')
            self._model = None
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
            self._compile()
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
            # Remember that the shared layers changed, so BuildInferenceModel() rebuilds the inference model from them
            # instead of reusing a stale one saved after an earlier training run.
            self._trained = True
            # Weights before any training: phase 2 restarts from exactly these, so it repeats phase 1's starting point.
            initial_weights = self._model.get_weights()
            tensorboard = CreateTensorBoardCallback(f"{self._name}_phase1") # Create a new folder with current timestamp
            # TerminateOnNaN: stop at the first batch whose loss is NaN. A random NaN late in ResNet-50 training otherwise wasted another 10 epochs
            # (until early stopping) with useless NaN weights. Early stopping still restores the best epoch's weights when training ends, so the
            # saved model is the last good one.
            # dense_accuracy,dense_accuracy_1,dense_accuracy_10,dense_accuracy_11,dense_accuracy_12,dense_accuracy_13,dense_accuracy_14,dense_accuracy_15,dense_accuracy_16,dense_accuracy_17,
            # dense_accuracy_18,dense_accuracy_19,dense_accuracy_2,dense_accuracy_20,dense_accuracy_21,dense_accuracy_22,dense_accuracy_23,dense_accuracy_24,dense_accuracy_25,dense_accuracy_26,
            # dense_accuracy_27,dense_accuracy_28,dense_accuracy_29,dense_accuracy_3,dense_accuracy_4,dense_accuracy_5,dense_accuracy_6,dense_accuracy_7,dense_accuracy_8,dense_accuracy_9,
            # dense_loss,loss,learning_rate.
            if early_stopping and self._X_val is not None:
                # What the two phases do:

                # Phase 1 trains on about 85% of the measures and keeps the other 15% aside. After every epoch, CoarseValidation scores the model on that held-out 15%, and early stopping finds the epoch where the score was best. Phase 1's real output is that number: self._best_epoch.
                # Phase 2 starts again from the same initial weights and trains on all the measures, including the held-out 15%, for exactly self._best_epoch epochs. 
                # The idea is to use phase 1 only to choose the number of epochs, then build the final model from all the data, because more music to learn from usually gives a better model.                

                # ---- Phase 1: find the optimal number of epochs on the held-out measures ----
                # Monitor the type-and-duration score (CoarseValidation), NOT val_loss: see NUMBER OF EPOCHS at the top.
                # val_loss is still computed (validation_data) and plotted, which shows it rising from the first epochs.
                # restore_best_weights: when training stops, roll back to the epoch with the best score.
                max_epochs = epochs or MAX_EPOCHS
                n_a = self._LSTM_cell.units
                val_inputs = [self._X_val, numpy.zeros((self._X_val.shape[0], n_a)), numpy.zeros((self._X_val.shape[0], n_a))]
                # The CoarseValidation callback must come BEFORE everything else that depends on the value and Keras runs the callbacks in the fixed order of the list from left to right.
                callbacks = [CoarseValidation(val_inputs, self._Y_val, self._indices_tones), tensorboard, TerminateOnNaN(), self._circuit_breaker]
                history = self._fit(self._X, self._Y, max_epochs, callbacks, verbose, validation=(self._X_val, self._Y_val))
                scores = history.history["val_coarse_nll"]
                self._best_epoch = int(numpy.argmin(scores)) + 1     # epochs are counted from 1
                print(f"Phase 1: best validation score {min(scores):.3f} at epoch {self._best_epoch} "
                      f"(stopped after {len(scores)} of at most {max_epochs} epochs)")
                if self._best_epoch == len(scores):
                    print(f"         the score was still improving at the last epoch: try a larger -e")
                PlotModelHistory("LSTM Jazz Solo - phase 1 (training measures vs held-out measures)", history)
                if RETRAIN_ON_ALL_DATA:
                    # ---- Phase 2: same start, all measures, exactly the optimal number of epochs ----
                    # Reset the weights AND recompile, so Adam's per-weight moment estimates start from zero again too.
                    self._model.set_weights(initial_weights)
                    self._compile()
                    print(f"Phase 2: retraining on all {self._X_all.shape[0]} windows for {self._best_epoch} epochs")
                    # NOTE (Dec 2026): phase 2 is now logged to TensorBoard too, in its own run folder (<name>_phase2), so its epochs,
                    # which restart from 1, don't overwrite phase 1's curves. (Was [TerminateOnNaN()] only: phase 2 wasn't monitored.)
                    self._fit(self._X_all, self._Y_all, self._best_epoch, [CreateTensorBoardCallback(f"{self._name}_phase2"), TerminateOnNaN()], verbose)
                # else: keep phase 1's restored best weights (trained on ~85% of the measures)
            else:
                # Default: a fixed number of epochs on all measures (DEFAULT_EPOCHS, tuned for the default sections).
                if early_stopping:
                    print(f"--early-stopping: the held-out measures are too short for validation; using a fixed number of epochs")
                self._best_epoch = epochs or DEFAULT_EPOCHS
                print(f"Training on all {self._X_all.shape[0]} windows for {self._best_epoch} epochs")
                history = self._fit(self._X_all, self._Y_all, self._best_epoch, [tensorboard, TerminateOnNaN()], verbose)
                PlotModelHistory("LSTM Jazz Solo", history)
            # NOTE (Dec 2026): phase 2 and the no-validation branch have TerminateOnNaN but no early stopping, so nothing restores good
            # weights after a NaN: the training stops, but the model's weights are NaN. Don't save such a model: it would overwrite the
            # previous good one with a model that only produces NaN. (Phase 1 is covered by early stopping's restore_best_weights.)
            if not self._WeightsAreFinite():
                print(f"Training produced NaN/inf weights: model NOT saved{f', keeping {self._model_path}' if self._model_path and Path(self._model_path).exists() else ''}. Retrain.")
            elif self._model_path:
                self._model.save(self._model_path)
                print(f"Model saved to {self._model_path}.")

    def _WeightsAreFinite(self) -> bool:
        """True if every weight of the model is a finite number: no NaN or inf, e.g. after training was stopped by TerminateOnNaN."""
        return all(numpy.isfinite(w).all() for w in self._model.get_weights())

    def _compile(self):
        """(Re)compile the training model with a fresh Adam optimizer (used at build time and before phase 2)."""
        self._model.compile(optimizer=Adam(learning_rate=self._learning_rate, beta_1=0.9, beta_2=0.999, weight_decay=0.01),
                            loss=CategoricalCrossentropy(), metrics=["accuracy"] * len(self._model.outputs))

    def _fit(self, X, Y, epochs, callbacks, verbose, validation = None):
        """
        model.fit() with the zero initial states the model expects as inputs a0 and c0. They need one row per window, so
        they are created here for each data set (phase 1, validation and phase 2 have different numbers of windows).
        Y is (Tx, m, N_values); list(Y) gives the Tx per-output target arrays.
        """
        n_a = self._LSTM_cell.units
        def inputs(x):
            return [x, numpy.zeros((x.shape[0], n_a)), numpy.zeros((x.shape[0], n_a))]
        validation_data = (inputs(validation[0]), list(validation[1])) if validation else None
        return self._model.fit(inputs(X), list(Y), epochs=epochs, callbacks=callbacks, verbose=verbose, validation_data=validation_data)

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

        temperature -- 0: the inference model picks the argmax (most likely value) at every step. Because the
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

    def generate_music(self, path:str, temperature: float = 0.0, measures: int = None, clip: bool = True, sequential: bool = True):
        """
        Generates music using a model trained to learn musical patterns of a jazz soloist. Creates an audio stream to save the music and play it.
        Improvises over the original accompaniment's chords (piano, or strings + bass where the piano is silent), one measure at a time.

        For every measure of the original accompaniment, the model generates a sequence of abstract grammar values
        (e.g. "C,0.250,<m2,P-4>": a Chord tone lasting a 16th note, within a minor 2nd up / perfect 4th down of the
        previous note). _unparse_grammar() then turns each value into a concrete note that fits that measure's chords.

        Arguments:
        path -- output MIDI file. A .wav rendering is written next to it.
        temperature -- see predict_and_sample(). 0 = argmax (most likely value at every step).
        measures -- how many accompaniment measures to improvise over, taken in order from the training sections.
                    None (default) = all of them: len(self._chords), every measure of the sections that has harmony
                    (86 with the default sections, ~2:40 at 130 bpm; 18 with ORIGINAL_SECTIONS, ~33 s). A larger number
                    is capped at that maximum, with a message.
        clip -- default True: keep only the notes that start within the measure's 4 beats and cut the last one at the bar
                line. The model generates Ty = 50 values per measure, which add up to ~7-8 beats, and every note is chosen
                to fit THAT measure's chords. Unclipped, each measure's notes keep sounding over the next measure or two,
                against chords they were not chosen for (harmonic clashes), and the melody runs on past the end of the
                accompaniment. clip=False is for a dense, layered texture, or for hearing everything the model generated.
        sequential -- default True: each note starts where the previous one ends, so every note ends within its own slot
                (no overlapping notes) and the first note of the measure is on the beat. False: the original placement,
                where each note starts at its own end and a long note followed by a short one overlaps it. See
                _unparse_grammar().
        Measured over 8 measures (in memory, averaged over 3 runs; the accompaniment is 32 beats):
                clip   sequential   melody notes   overlapping notes   most notes at once   melody ends at beat
                True   True  (default)      39             0%                   1                    31
                True   False                28            17%                   2                    32
                False  True                202            60%                   6                    51
                False  False               205            61%                   7                    58

        Returns:
        out_stream -- the music21 Stream that was written to the MIDI file

        External dependencies:
        sudo apt install fluidsynth fluid-soundfont-gm alsa-utils
        """
        print(f"\n=== {self.generate_music.__name__} ===")
        # set up audio stream
        out_stream = stream.Stream()

        # Initialize chord variables
        curr_offset = 0.0                                     # variable used to write sounds to the Stream.
        # self._chords is an OrderedDict {real measure number: [Chord, ...]} in song order, e.g. 65, 66, ..., 135, 11, ...
        # Take the first `measures` of them; None = all. Asking for more than the sections provide used to be capped
        # silently (e.g. -s original -m 50 quietly gave 18 measures), so say so.
        available = len(self._chords)
        if measures and measures > available:
            print(f"Requested {measures} measures, but the training sections only have {available} measures with harmony: using {available}.")
        chord_measures = list(self._chords.keys())[:min(measures or available, available)]
        print(f"Improvising over {len(chord_measures)} measures, starting at song measure {chord_measures[0]}.")

        print("Predicting new values for different set of chords.")
        # Loop over the sets of chords. At each iteration generate a sequence of tones
        # and use the current chords to convert it into actual sounds
        for i in tqdm(chord_measures):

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
            sounds = self._unparse_grammar(predicted_tones, curr_chords, sequential)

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

    def _unparse_grammar(self, m1_grammar, m1_chords, sequential: bool = True):
        """
        Given a grammar string and the chords of a measure, return the measure's notes and rests.

        sequential -- where each element starts. The grammar stores each element's DURATION but not its start time, so the
                      start times have to be rebuilt by adding up durations:
            False (the original placement): add the element's OWN duration first, then place it. Every element
                  starts where it would END if placed at the running position, so the first one starts after its own
                  length instead of on the beat, and a long note followed by a short one overlaps it (e.g. a half note
                  at 2.0, then an eighth note placed at 2.5 while the half note sounds until 4.0).
            True (default): place the element at the running position, then add its duration. Each element starts where the previous
                  one ends: no overlap between consecutive notes, and the first element starts on the beat. This is how
                  _parse_melody() produced the durations from the real melody, so it rebuilds the training rhythm more
                  faithfully (see the round-trip test noted at --sequential-notes), and generated measures are a single
                  melodic line.
        """
        m1_elements = stream.Voice()
        currOffset = 0.0 # running position in the measure, in quarter notes
        prevElement = None
        for ix, grammarElement in enumerate(m1_grammar.split(' ')):
            terms = grammarElement.split(',')
            position = currOffset
            if len(terms) > 1:
                if sequential:
                    position = currOffset              # start where the previous element ended ...
                    currOffset += float(terms[1])      # ... and move the running position past this one
                else:
                    currOffset += float(terms[1])      # original: move past this element first ...
                    position = currOffset              # ... and start it there (its own end)

            # Case 1: it's a rest. Just append
            if terms[0] == 'R':
                rNote = note.Rest(quarterLength = float(terms[1]))
                m1_elements.insert(position, rNote)
                continue

            # Get the last chord first so you can find chord note, scale note, etc.
            try: 
                lastChord = [n for n in m1_chords if n.offset <= position][-1]
            except IndexError:
                m1_chords[0].offset = 0.0
                lastChord = [n for n in m1_chords if n.offset <= position][-1]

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
                m1_elements.insert(position, insertNote)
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
                        # int(): numpy's Generator.choice returns numpy.int64, which music21's transpose() rejects
                        # (AttributeError: 'numpy.int64' object has no attribute 'pitch').
                        insertNote = prevElement.transpose(int(rng.choice([-2,2])))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(position, insertNote)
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
                        # int(): numpy's Generator.choice returns numpy.int64, which music21's transpose() rejects
                        # (AttributeError: 'numpy.int64' object has no attribute 'pitch').
                        insertNote = prevElement.transpose(int(rng.choice([-2,2])))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(position, insertNote)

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
                        # int(): numpy's Generator.choice returns numpy.int64, which music21's transpose() rejects
                        # (AttributeError: 'numpy.int64' object has no attribute 'pitch').
                        insertNote = prevElement.transpose(int(rng.choice([-2,2])))
                    if not insertNote.octave or insertNote.octave < 3:
                        insertNote.octave = 3
                    insertNote.quarterLength = float(terms[1])
                    m1_elements.insert(position, insertNote)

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
        aNote = sNote.transpose(int(rng.choice([1, -1])))   # int(): see the note in _unparse_grammar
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
        That is what lets the model improvise over any chord progression, including ones it was not trained on.

        Music as a sequence of values
        * This python module will obtain a dataset of values, and will use an RNN model to generate sequences of values.
        * The default sections give 218 unique values; ORIGINAL_SECTIONS gives 87.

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
        self._grammar_measures = list(measures.keys())   # song measure number of each abstract grammar, same order
        # 3. The corpus is the concatenation of all values; the vocabulary is the set of unique values. The vocabulary is
        #    built from ALL measures, including the validation ones, so every held-out value can be one-hot encoded.
        self._corpus, values, self._tones_indices, self._indices_tones = self._get_corpus_data(self._abstract_grammars)
        self._N_values = len(values)
        # 4. Split whole measures into training and validation (see NUMBER OF EPOCHS at the top).
        val_measures = self._validation_split(len(self._abstract_grammars))
        train_corpus = [t for i, g in enumerate(self._abstract_grammars) if i not in val_measures for t in g.split(' ')]
        val_corpus = [t for i, g in enumerate(self._abstract_grammars) if i in val_measures for t in g.split(' ')]
        if len(val_corpus) < self._Tx:
            if val_measures:
                print(f"Validation measures give only {len(val_corpus)} values (< Tx = {self._Tx}): no early stopping.")
            val_measures, train_corpus, val_corpus = set(), self._corpus, []
        # 5. Cut the corpora into windows of Tx values.
        #    m = batch_size random windows for the final training on all data. batch_size None: scale m with the corpus,
        #    60 windows per 211 values. Phase 1 (--early-stopping) uses proportionally fewer windows.
        if not self._batch_size:
            self._batch_size = max(60, round(60 * len(self._corpus) / 211))
        self._X_all, self._Y_all = self._data_processing(self._corpus, self._batch_size)
        if val_measures:
            m_train = max(1, round(self._batch_size * len(train_corpus) / len(self._corpus)))
            self._X, self._Y = self._data_processing(train_corpus, m_train)
            self._X_val, self._Y_val = self._data_processing(val_corpus, stride=VALIDATION_STRIDE)
        else:
            self._X, self._Y = self._X_all, self._Y_all
            self._X_val = self._Y_val = None
        held_out = [self._grammar_measures[i] for i in sorted(val_measures)]   # song measure numbers, for the log
        print(f"Validation split (used only with --early-stopping): {len(val_measures)} of {len(self._abstract_grammars)} measures held out {held_out} "
              f"({len(val_corpus)} values, {0 if self._X_val is None else self._X_val.shape[0]} windows)")
        """
        Expected output with current music21:
                                     abstract grammars  corpus length  unique values  X (m, Tx, values)
        ORIGINAL_SECTIONS                   18               211             87        (60, 30, 87)
        FULL_SOLO + THEME_SECTIONS          86               922            218        (262, 30, 218)   (m scaled)
        (FULL_SOLO starts with 2 measures before any harmony sounds; they are dropped, so 70 + 16 = 86 measures.)
        """
        print(f'measures/chords: {len(self._chords)}, abstract grammars: {len(self._abstract_grammars)}')
        print(f'corpus length: {len(self._corpus)}')
        print(f'number of training examples: {self._X_all.shape[0]} (phase 1: {self._X.shape[0]})')
        print(f'Tx (length of sequence): {self._X.shape[1]}')
        print(f'total # of unique values: {self._N_values}')
        print(f'X: {self._X_all.shape}')
        print(f'Y: {self._Y_all.shape}')
        print(f'first values of the corpus: {self._corpus[:5]}')

    def _harmony_stream(self, parts):
        """
        Build the harmony used to label melody notes (and played back as the accompaniment), as flat streams of Chords.

        The original only used the PIANO's chords. That works for the accompanied solo (beats 476-548), but during the first
        part of the solo (beats 260-476) the piano is nearly silent and the harmony is carried by the strings and the bass.
        So, per measure:
          1. If the piano plays chords in the measure, use them (this keeps the original 18 measures exactly as before).
          2. Otherwise derive the harmony from HARMONY_PARTS (piano + bass + strings) with _segment_harmony().

        An earlier version used music21's chordify() for step 2: one Chord per slice of everything sounding at once. Those
        slices typically held 5-7 distinct pitch names (e.g. D F G A C E: almost every white key), because passing notes in
        the bass and strings and long slices spanning chord changes all ended up in the same "chord". With that many pitches,
        80% of melody notes were labelled chord tones (C) in those measures against 65% under piano chords, so the C / S / A
        labels the model learns from lost most of their meaning, and the backing played those clusters.

        Returns:
        piano_chords   -- flat stream of the piano's Chord objects
        harmony_chords -- flat stream of the segment Chords from _segment_harmony()
        """
        piano_chords = parts[CHORD_PART].flatten().getElementsByClass(chord.Chord).stream()
        harmony_chords = self._segment_harmony([parts[i].flatten() for i in HARMONY_PARTS], parts[BASS_PART].flatten())
        return piano_chords, harmony_chords

    def _segment_harmony(self, part_flats, bass_flat):
        """
        Duration-weighted harmony: split the song into segments of HARMONY_SEGMENT quarter notes (half a 4/4 measure, the
        typical rate of chord changes here) and, for each segment:
          1. Weight every pitch class by how long it actually SOUNDS inside the segment, summed over all HARMONY_PARTS.
             A note that started earlier but is still held counts for the part that overlaps the segment; a 16th-note
             passing tone counts for 0.25 at most. This is what filters out the passing notes that made chordify() dense.
          2. Keep the pitch classes that sound for at least HARMONY_MIN_SHARE of the segment, strongest first, at most
             HARMONY_MAX_PITCHES of them. 4 is enough for a seventh chord, the typical jazz harmony unit.
          3. Always keep the bass: the lowest bass-part note sounding longest in the segment is the chord's root or
             inversion, and it is the most important note for hearing the harmony.
          4. Segments with fewer than MIN_HARMONY_PITCHES pitch classes are skipped (no clear chord: _parse_midi() then
             carries the previous chord over). A segment whose pitch classes equal the previous segment's extends that
             chord instead of starting a new one, so held chords are not re-struck in the backing.
        The chord is voiced compactly for playback: the bass note in octave 2, the other pitch classes in ascending order
        from octave 3/4, i.e. a clean left-hand-and-right-hand voicing instead of the original cluster of registers.

        Returns a flat Stream of Chord objects with absolute offsets.
        """
        # (start, end, midi pitch) for every sounding pitch of the harmony parts; chords contribute each of their pitches.
        spans = []
        for pf in part_flats:
            for el in pf.notes:
                start, end = float(el.offset), float(el.offset + el.quarterLength)
                for p in el.pitches:
                    spans.append((start, end, p.midi))
        bass_spans = [(float(n.offset), float(n.offset + n.quarterLength), n.pitch.midi) for n in bass_flat.notes
                      if isinstance(n, note.Note)]
        song_end = max((e for _, e, _ in spans), default=0.0)

        harmony = stream.Stream()
        previous, seg = None, 0.0
        while seg < song_end:
            seg_end = seg + HARMONY_SEGMENT
            # 1. sounding time of each pitch class within [seg, seg_end)
            weight = {}
            for start, end, midi in spans:
                overlap = min(end, seg_end) - max(start, seg)
                if overlap > 0:
                    weight[midi % 12] = weight.get(midi % 12, 0.0) + overlap
            # 3. bass note: the bass-part note with the longest overlap (lowest pitch breaks ties)
            bass = None
            overlaps = [(min(e, seg_end) - max(s, seg), -m, m) for s, e, m in bass_spans if min(e, seg_end) - max(s, seg) > 0]
            if overlaps:
                bass = max(overlaps)[2]
            # 2. strongest pitch classes held for at least HARMONY_MIN_SHARE of the segment
            strong = [pc for pc, w in sorted(weight.items(), key=lambda kv: -kv[1]) if w >= HARMONY_MIN_SHARE * HARMONY_SEGMENT]
            if bass is not None:
                strong = [bass % 12] + [pc for pc in strong if pc != bass % 12]
            strong = strong[:HARMONY_MAX_PITCHES]
            if len(strong) >= MIN_HARMONY_PITCHES:
                pcs = frozenset(strong)
                if previous is not None and previous[0] == pcs and previous[1].offset + previous[1].quarterLength == seg:
                    # 4. same harmony as the previous segment: extend it instead of re-striking
                    previous[1].quarterLength += HARMONY_SEGMENT
                else:
                    # Voicing: bass in octave 2 (MIDI 36-47), the rest ascending from just above MIDI 52 (E3).
                    root = 36 + strong[0]
                    upper, last = [], 52
                    for pc in strong[1:]:
                        midi = last + ((pc - last) % 12 or 12)
                        upper.append(midi)
                        last = midi
                    c = chord.Chord([root] + upper)
                    c.quarterLength = HARMONY_SEGMENT
                    harmony.insert(seg, c)
                    previous = (pcs, c)
            seg = seg_end
        return harmony

    def _parse_midi(self, sections = None):
        """
        Port of deepjazz's preprocess.__parse_midi() to current music21 (see the NOTE ON MUSIC21 VERSIONS at the top),
        extended from the single 18-measure window to any list of sections of the song.

        sections -- list of (start, end) quarter-note offsets, end excluded. Default: self._sections.

        Measures are identified by their REAL measure number in the song, int(offset / 4) in 4/4 time, not by a running
        count. The original renumbered measures 0, 1, 2, ... in the order groupby() produced them; inside 476-548 every
        measure has melody and chords so that was harmless, but across wider sections a measure where the guitar rests
        would be skipped on the melody side only, shifting every following melody measure against the wrong chords
        WITHOUT any error (wrong C / S / A labels, silently worse training data).

        Returns:
        measures -- OrderedDict {measure number: [Note / Rest, ...]}: guitar melody, offsets absolute (e.g. 476.0). Only
                    measures in which the guitar plays at least one single note are included.
        chords   -- OrderedDict {measure number: [Chord, ...]}: harmony of EVERY measure in the sections that has one (piano
                    chords, else derived harmony (_segment_harmony), else the previous measure's last chord carried over). Used to label
                    the melody here and as the accompaniment to improvise over in generate_music().
        """
        sections = sections or self._sections
        score = converter.parse(self._path)
        # Fix #1: score.parts contains only the Parts. score[0] would be the Metadata object.
        parts = list(score.parts)
        # Fix #2: flattening the guitar Part merges the notes of every per-measure Voice into one timeline, which is what
        # the original "insert melody2 into melody1" loop did with the two Part-level Voices of old music21.
        melody_flat = parts[MELODY_PART].flatten()
        piano_chords, harmony_chords = self._harmony_stream(parts)

        measures, chords = OrderedDict(), OrderedDict()
        last_chord = None        # most recent chord heard, carried into measures where nothing new is played
        for start, end in sections:
            for m in range(start // 4, end // 4):
                m_start, m_end = m * 4.0, m * 4.0 + 4.0
                # Elements that START in this measure. mustBeginInSpan=True so a note held over the bar line belongs only
                # to the measure it started in; includeEndBoundary=False so beat m_end belongs to the next measure (this
                # also replaces the original's "delete the comp's extra last measure" fix).
                def in_measure(s):
                    return s.getElementsByOffset(m_start, m_end, includeEndBoundary=False, mustBeginInSpan=True)

                # ---- Harmony of this measure (fallback chain, see _harmony_stream) ----
                measure_chords = list(in_measure(piano_chords))
                derived = False
                if not measure_chords:
                    measure_chords = list(in_measure(harmony_chords))
                    derived = True
                if not measure_chords and last_chord is not None:
                    # Nothing new sounds in this measure: the previous chord is (musically) still in effect. Use a copy
                    # placed at the start of this measure; the original object belongs to the previous measure.
                    carried = copy.deepcopy(last_chord)
                    carried.offset = m_start
                    measure_chords = [carried]
                if derived and measure_chords:
                    # Derived and carried chords can be held for several measures (a 12-beat chord, say). Cut them at the
                    # bar line: the following measures get their own (carried) copy, and generate_music() plays each
                    # measure's chords, so an untrimmed chord would be re-struck on top of itself. Piano chords are left
                    # as they are, so the original 18 measures stay identical.
                    trimmed = []
                    for c in measure_chords:
                        c = copy.deepcopy(c)
                        c.offset = max(float(c.offset), m_start)
                        c.quarterLength = min(float(c.quarterLength), m_end - c.offset)
                        trimmed.append(c)
                    measure_chords = trimmed
                if measure_chords:
                    chords[m] = measure_chords
                    last_chord = measure_chords[-1]

                # ---- Melody of this measure ----
                melody = list(in_measure(melody_flat).notesAndRests)
                for el in melody:
                    if el.quarterLength == 0.0:
                        el.quarterLength = 0.25      # zero-length grace notes would break the grammar durations
                # Keep the measure only if the guitar plays at least one single note: rests-only measures teach nothing,
                # and _parse_melody() drops guitar chords (double stops), so a chords-only measure would be empty too.
                if any(isinstance(el, note.Note) for el in melody):
                    measures[m] = melody

        # Every melody measure must have harmony to be labelled against. A melody measure without chords can only happen
        # if a section starts with melody before any harmony has sounded; drop those few measures rather than fail.
        dropped = [m for m in measures if m not in chords]
        for m in dropped:
            del measures[m]
        if dropped:
            print(f"Dropped melody measures with no harmony yet: {dropped}")
        assert all(m in chords for m in measures), "every melody measure needs the chords of the same measure"
        print(f"Sections {sections}: {len(measures)} melody measures, {len(chords)} chord measures")
        return measures, chords

    def _get_abstract_grammars(self, measures, chords):
        """
        Convert each melody measure, together with the chords of THE SAME measure number, into one abstract grammar string
        using _parse_melody(). Pairing by measure number (not by position in the two dicts) is what keeps melody and
        harmony aligned when some measures have no melody.
        """
        abstract_grammars = []
        for m_num, melody in measures.items():
            m = stream.Voice()
            for i in melody:
                m.insert(i.offset, i)
            c = stream.Voice()
            for j in chords[m_num]:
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

    def _validation_split(self, n):
        """
        Choose which of the n measures (indices into self._abstract_grammars) are held out for validation.

        About VALIDATION_SHARE of them, in blocks of up to VALIDATION_BLOCK consecutive measures, with the blocks spread
        evenly through the measure list so validation covers different parts of the solo rather than just its end.
        Deterministic (no randomness), so the same sections always give the same split.
        E.g. 86 measures -> 13 to hold out -> 3 blocks of 4 = 12 measures; 18 measures -> 1 block of 3.
        Returns a set of indices (empty if there are too few measures to spare any).
        """
        n_val = round(n * VALIDATION_SHARE)
        if n_val < 2:
            return set()
        blocks = max(1, round(n_val / VALIDATION_BLOCK))
        size = max(2, round(n_val / blocks))
        spacing = n / blocks
        held_out = set()
        for b in range(blocks):
            start = int(spacing * (b + 0.5) - size / 2)        # centre each block in its share of the list
            start = min(max(start, 0), n - size)
            held_out.update(range(start, start + size))
        return held_out

    def _data_processing(self, corpus, m = None, stride = None):
        """
        Cut a corpus into windows of Tx values and one-hot encode them.

        corpus -- list of grammar values
        m      -- number of RANDOM windows (training): semi-redundant, randomly placed, possibly overlapping.
                  Fresh random placement every run.
        stride -- instead of m: cut windows every `stride` values from the start (validation), so the validation set is
                  the same for every epoch and every run with the same sections.

        X[i, t] is the one-hot of the t-th value of window i, EXCEPT X[i, 0], which stays all zeros: it is the "start"
        input, the same zero vector predict_and_sample() starts generation from.
        Y[i, t] is the one-hot of the value the model should predict at step t, i.e. X shifted left by one step
        (Y[i, t] = X[i, t + 1]). The last step's target stays zero.
        Y is returned as (Tx, m, N_values): the training model has Tx separate outputs (one Dense per step), and
        model.fit() expects one target array per output, so list(Y) gives Tx arrays of shape (m, N_values).
        """
        if stride:
            starts = list(range(0, len(corpus) - self._Tx + 1, stride))
        else:
            # rng.choice(k) picks from 0..k-1; max(1, ...) keeps a corpus of exactly Tx values usable
            starts = [int(rng.choice(max(1, len(corpus) - self._Tx))) for _ in range(m)]
        X = numpy.zeros((len(starts), self._Tx, self._N_values), dtype=numpy.float32)
        Y = numpy.zeros((len(starts), self._Tx, self._N_values), dtype=numpy.float32)
        for i, start in enumerate(starts):
            corp_data = corpus[start:(start + self._Tx)]
            for j in range(len(corp_data)):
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

        Why the previous mid2wav() (which this method used to copy) sounded so bad:
        * Its _ticks_to_ms() did math.ceil((60000 / tempo) / ticks_per_beat). music21 writes 10080 ticks per quarter note,
          so that is ceil(461.5 / 10080) = 1 ms per tick instead of 0.0458 ms. Every note started and lasted ~22x too long,
          while the output buffer was sized from the real length (mid.length), so only the first second or two of notes
          survived, smeared into long overlapping drones.
        * note_to_freq(msg.note, 500) tuned A4 to 500 Hz instead of 440 Hz (~2.2 semitones sharp).
        * Pure sine waves.

        This method uses FluidSynth with a General MIDI soundfont when both are available (real piano / guitar sounds).
        Install e.g. `sudo apt install fluidsynth fluid-soundfont-gm`, or set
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
        python -m Sequence.LSTM_Jazz_Solo                                    # full solo + theme, all measures, clipped
        python -m Sequence.LSTM_Jazz_Solo -m 32 -t 0.7                       # improvise over 32 measures (~1 min) at temperature 0.7
        python -m Sequence.LSTM_Jazz_Solo --no-clip                          # let measures overlap (2-3 melodic lines at once)
        python -m Sequence.LSTM_Jazz_Solo -r -s original --early-stopping    # accompanied part of the solo only, epochs found per run
    Changing -s changes the vocabulary; a saved model trained on another vocabulary is detected and retrained automatically.
    """
    parser = argparse.ArgumentParser(description='LSTM Jazz Solo Music Generation')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    parser.add_argument('-e', '--epochs', type=int, default=None, help=f'Training epochs. Default {DEFAULT_EPOCHS}, the optimum measured for the default sections (see NUMBER OF EPOCHS at the top). With --early-stopping: the upper limit (default {MAX_EPOCHS}).')
    parser.add_argument('--early-stopping', action='store_true', help='Find the number of epochs per run on held-out measures, then retrain on all measures. Use when changing -s or other settings the default was not tuned for.')
    parser.add_argument('-s', '--sections', choices=['full', 'solo', 'original'], default='full',
                        help='full = whole guitar solo + theme (default), solo = whole guitar solo, original = only the accompanied part of the solo (18 measures)')
    parser.add_argument('-t', '--temperature', type=float, default=0.75, help='0 = always the most likely value (argmax); >0 samples (e.g. 0.7) for more varied measures')
    parser.add_argument('-m', '--measures', type=int, default=None, help='Accompaniment measures to improvise over. Default: all measures with harmony in the -s sections (86 for full, 70 for solo, 18 for original); larger values are capped with a message.')
    # Clipping (default): each measure's notes are chosen to fit that measure's chords, so they should end at its bar line.
    # Unclipped, the ~7-8 beats generated per measure keep sounding over the next measure's chords and past the end of the
    # accompaniment; see generate_music() for the measurements. --no-clip is for a denser, layered texture, or to hear
    # everything the model generated. BooleanOptionalAction adds --no-clip; -c / --clip are still accepted.
    parser.add_argument('-c', '--clip', action=argparse.BooleanOptionalAction, default=True,
                        help='Default: end each generated measure at its bar line, so every note sounds over the chords it was chosen for '
                             'and the melody ends with the accompaniment. --no-clip: let each measure run on over the next 1-2 measures '
                             '(about 5x the notes, up to 6-7 sounding at once, clashing with the following chords); use it for a dense, '
                             'layered texture or to hear everything the model generated.')
    # Note placement within a measure (default: sequential). The grammar stores each note's duration, not its start time,
    # so start times are rebuilt by adding up durations. Round trip of the 86 training measures (grammar -> notes, start
    # times vs the real melody):         sequential (default)   --no-sequential-notes (original placement)
    #   start times exactly right               46%                    5%
    #   first note of the measure          on the beat            0.58 beats late
    #   overlapping notes                     0 of 568               89 of 568
    # Not exact either way: _parse_melody() records each note's LENGTH rather than the time to the next note, so where the
    # real guitar notes overlap or leave gaps, the rebuilt start times drift. In generated music (with clipping) sequential
    # placement gives a single melodic line: 0% overlapping notes, against 17% with the original placement.
    parser.add_argument('--sequential-notes', action=argparse.BooleanOptionalAction, default=True,
                        help='Default: start each generated note where the previous one ends, so every note ends within its own slot '
                             '(no overlapping notes, a single melodic line) and the first note is on the beat. It also rebuilds the real '
                             'melody\'s rhythm more faithfully (46%% of note start times exact, against 5%%). --no-sequential-notes: the '
                             'original placement, where each note starts at its own end and a long note followed by a short one overlaps it.')
    args = parser.parse_args()

    sections = {'full': FULL_SOLO + THEME_SECTIONS, 'solo': FULL_SOLO, 'original': ORIGINAL_SECTIONS}[args.sections]
    # LSTM_Jazz_Solo(name, path, model_path, inference_model_path, tx, hidden_dim, values, learning_rate, batch_size, sections)
    # values=None: no expected vocabulary size to check (it is 87 for 'original', 218 for 'full').
    # batch_size=None: number of training windows scaled to the corpus (60 for 'original', ~262 for 'full').
    jazz = LSTM_Jazz_Solo("LSTM_Jazz_Solo", "data/original_metheny.mid", "models/LSTM_Jazz_Solo.keras", "models/LSTM_Jazz_Solo_Inference.keras", 30, 64, None, 0.01, None, sections)
    # Previously BuildTrainModel(300, args.retrain): the flag landed in the `verbose` parameter, so -r never retrained.
    jazz.BuildTrainModel(args.epochs, retrain=args.retrain, early_stopping=args.early_stopping)
    # Ty = 50 values per measure (100 made every measure spill ~15 beats into the following ones).
    jazz.BuildInferenceModel(50, args.retrain)
    results, indices = jazz.predict_and_sample()
    print(f"numpy.argmax(results[12]): {numpy.argmax(results[12])}")
    print(f"numpy.argmax(results[17]): {numpy.argmax(results[17])}")
    print(f"list(indices[12:18]): {list(indices[12:18].reshape(-1))}")
    jazz.generate_music("output/lstm_jazz.midi", temperature=args.temperature, measures=args.measures, clip=args.clip, sequential=args.sequential_notes)
