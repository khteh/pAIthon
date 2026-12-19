from keras import saving
from keras.activations import log_softmax
from keras.layers import Dense, Embedding, GRU, Input
from keras.models import Model
from keras.regularizers import l2

@saving.register_keras_serializable()
class GRULanguageModel(Model):
    """
    A GRU-based language model that maps from a tensor of tokens to activations over a vocabulary.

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
        - `activation`: It must be set to `log_softmax` function as described in the next line.
    ___

    - `keras.activations.log_softmax`: Log of the output probabilities. [docs](https://keras.io/api/layers/activations/#logsoftmax-function)
        - You don't need to set any parameters, just set the activation parameter as `activation=log_softmax`.
        - The loss must then be SparseCategoricalCrossentropy(from_logits=True): from_logits=False expects probabilities (0 to 1), and log probabilities are negative.
          from_logits=True applies log_softmax to its input a second time, which changes nothing: log_softmax subtracts log(sum of exp(input)) from every value,
          and for log probabilities that sum is 1, so it subtracts log(1) = 0. It is wasted work, not a wrong loss. Without the activation, the model would output
          raw logits, and the loss would apply log_softmax once (as NLPTransformer does).
    ___

    Args:
        vocab_size (int, optional): Size of the vocabulary. Defaults to 256.
        embedding_dim (int, optional): Depth of embedding. Defaults to 256.
        rnn_units (int, optional): Number of units in the GRU cell. Defaults to 128.

    Returns:
        keras.Model: A GRULM language model.
    """
    _vocab_size:int = None
    _embedding_dim:int = None
    _rnn_units: int = None
    def __init__(self, vocab_size, embedding_dim, rnn_units, **kwargs):
        super().__init__(**kwargs)
        self._vocab_size = vocab_size
        self._embedding_dim = embedding_dim
        self._rnn_units = rnn_units
        # Create an embedding layer to map token indices to embedding vectors
        self.embedding = Embedding(vocab_size, embedding_dim)
        # Define a GRU (Gated Recurrent Unit) layer for sequence modeling
        self.gru = GRU(rnn_units, return_sequences=True, return_state=True)
        # Apply a dense layer with log-softmax activation to predict next tokens
        self.dense = Dense(vocab_size, activation=log_softmax, kernel_regularizer=l2(0.001))  # Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
    
    def call(self, inputs, states=None, return_state=False, training=False):
        x = inputs
        # Map input tokens to embedding vectors
        x = self.embedding(x, training=training)
        # With states=None the GRU starts from a zero state
        x, states = self.gru(x, initial_state=states, training=training)
        # Predict the next tokens and apply log-softmax activation
        x = self.dense(x, training=training)
        return (x, states) if return_state else x

    def build_graph(self, seq_length: int):
        """
        Returns a functional model that shares this model's layers, for plot_model() and summary().
        Keras cannot trace the inside of a subclassed model, so plot_model(self) only shows a single box with unknown shapes.
        """
        inputs = Input(shape=(seq_length,), dtype="int32", name="char_ids") # int32: JAX uses 32-bit integers unless 64-bit is turned on
        x = self.embedding(inputs)
        x, states = self.gru(x)
        outputs = self.dense(x)
        return Model(inputs=inputs, outputs=[outputs, states], name=self.name)

    def get_config(self):
        """
        get_config(): This method should return a dictionary containing all the arguments needed to reconstruct an instance of your class.
        The default from_config(), cls(**config), rebuilds the model from it. Keras 3 makes the config itself for a Layer, but not for a Model subclass.
        """
        return {**super().get_config(),
            "vocab_size": self._vocab_size,
            "embedding_dim": self._embedding_dim,
            "rnn_units": self._rnn_units,
        }
