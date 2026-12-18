import numpy
from keras import Input, ops, saving
from keras.layers import Dense
from keras.losses import SparseCategoricalCrossentropy
from keras.models import Model
from keras.regularizers import l2
from keras.utils import plot_model
from Transformer.Encoder import Encoder
from Transformer.Decoder import Decoder
from Transformer.masks import create_look_ahead_mask, create_padding_mask
from utils.TermColour import bcolors

@saving.register_keras_serializable()
class NLPTransformer(Model):
    """
    Complete transformer with an Encoder and a Decoder

    It trains with compile() and fit(), on any backend (JAX, TensorFlow, PyTorch):
    - The input is a tuple: (input_sentence, output_sentence), the token ids of the document and of the summary so far (the target shifted right).
      fit() takes a dataset of ((input_sentence, output_sentence), target) - TrainingDataset() makes it from (input, target) pairs.
    - The masks are made in call() from the token ids, so callers no longer pass them:
      - encoder padding mask and decoder padding mask: from input_sentence (id 0 is padding). Both are the same mask.
      - look-ahead mask: from the length of output_sentence.
    - The output is logits (no softmax in the final layer).
    - Loss(): SparseCategoricalCrossentropy with from_logits=True and ignore_class=0, which leaves the padding out of the loss: the mean over the real target tokens of the batch,
      as the masked loss of the TensorFlow version computed.
    """
    _num_layers: int = None
    _embedding_dim: int = None
    _num_heads: int = None
    _fully_connected_dim: int = None
    _input_vocab_size: int = None
    _target_vocab_size: int = None
    _max_positional_encoding_input: int = None
    _max_positional_encoding_target: int = None
    _dropout_rate: float = None
    _layernorm_eps: float = None
    _encoder: Encoder = None
    _decoder: Decoder = None
    _final_layer: Dense = None
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, target_vocab_size, max_positional_encoding_input, max_positional_encoding_target, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
        super().__init__(**kwargs)
        self._num_layers = num_layers
        self._embedding_dim = embedding_dim
        self._num_heads = num_heads
        self._fully_connected_dim = fully_connected_dim
        self._input_vocab_size = input_vocab_size
        self._target_vocab_size = target_vocab_size
        self._max_positional_encoding_input = max_positional_encoding_input
        self._max_positional_encoding_target = max_positional_encoding_target
        self._dropout_rate = dropout_rate
        self._layernorm_eps = layernorm_eps
        self._encoder = Encoder(num_layers=self._num_layers,
                               embedding_dim=self._embedding_dim,
                               num_heads=self._num_heads,
                               fully_connected_dim=self._fully_connected_dim,
                               input_vocab_size=self._input_vocab_size,
                               maximum_position_encoding=self._max_positional_encoding_input,
                               dropout_rate=self._dropout_rate,
                               layernorm_eps=self._layernorm_eps)
        self._decoder = Decoder(num_layers=self._num_layers, 
                               embedding_dim=self._embedding_dim,
                               num_heads=self._num_heads,
                               fully_connected_dim=self._fully_connected_dim,
                               target_vocab_size=self._target_vocab_size, 
                               maximum_position_encoding=self._max_positional_encoding_target,
                               dropout_rate=self._dropout_rate,
                               layernorm_eps=self._layernorm_eps)
        # No activation: the layer outputs logits, and the loss (from_logits=True) applies the softmax itself, fused with the log, which is numerically stable.
        # argmax(logits) = argmax(softmax(logits)), so NextWord() predicts the same word. Use ops.softmax(output) where the probabilities are needed
        self._final_layer = Dense(self._target_vocab_size, kernel_regularizer=l2(1e-4)) # Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected

    def call(self, inputs, training=False, return_attention_weights=False):
        """
        Forward pass for the entire Transformer
        Arguments:
            inputs (tuple): (input_sentence, output_sentence)
                input_sentence (Tensor): Tensor of shape (batch_size, input_seq_len)
                              An array of the indexes of the words in the input sentence
                output_sentence (Tensor): Tensor of shape (batch_size, target_seq_len)
                              An array of the indexes of the words in the output sentence
            training (bool): Boolean, set to true to activate
                        the training mode for dropout layers. fit() sets it.
            return_attention_weights (bool): also return the attention weights of the decoder
        Returns:
            final_output (Tensor): shape (batch_size, target_seq_len, target_vocab_size), the logits of the next word at every target position (ops.softmax() gives the probabilities)
            attention_weights (dict[str: Tensor]): only with return_attention_weights=True: Dictionary of tensors containing all the attention weights for the decoder
                                each of shape Tensor of shape (batch_size, num_heads, target_seq_len, input_seq_len)
        """
        input_sentence, output_sentence = inputs
        # Create masks
        enc_padding_mask = create_padding_mask(input_sentence)
        look_ahead_mask = create_look_ahead_mask(ops.shape(output_sentence)[1])
        dec_padding_mask = enc_padding_mask # Notice that both encoder and decoder padding masks are equal

        # call self.encoder with the appropriate arguments to get the encoder output
        # def call(self, x, training, padding_mask):
        enc_output = self._encoder(input_sentence, training=training, padding_mask=enc_padding_mask)
        
        # call self.decoder with the appropriate arguments to get the decoder output
        # dec_output.shape == (batch_size, tar_seq_len, fully_connected_dim)
        # def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
        dec_output, attention_weights = self._decoder(output_sentence, enc_output=enc_output, training=training, look_ahead_mask=look_ahead_mask, padding_mask=dec_padding_mask)
        
        # pass decoder output through a linear layer and softmax (~1 line)
        final_output = self._final_layer(dec_output)
        return (final_output, attention_weights) if return_attention_weights else final_output

    @staticmethod
    def Loss():
        """
        The loss for compile(): the final layer outputs logits, hence from_logits=True: the loss computes log(softmax(z)) in one step, as z[true word] - log(sum(exp(z))),
        and never takes the log of a tiny probability. With probabilities and from_logits=False, Keras clips them to [1e-7, 1 - 1e-7] before the log instead.
        ignore_class=0: the padding (id 0) of the target is left out, and the loss is the mean over the real target tokens of the batch.
        """
        return SparseCategoricalCrossentropy(from_logits=True, ignore_class=0)

    @staticmethod
    def TrainingDataset(dataset):
        """
        Turns a tf.data.Dataset of (input, target) token ids into the ((input, target[:, :-1]), target[:, 1:]) that fit() takes:
        the decoder reads the target up to the last-but-one token (tar_inp) and learns to predict the target from the second token on (tar_real), one position ahead.
        """
        return dataset.map(lambda inp, tar: ((inp, tar[:, :-1]), tar[:, 1:]))

    def get_config(self):
        """
        The constructor arguments, to rebuild the model when it is loaded. Keras 3 makes this itself for a Layer (EncoderLayer, Encoder, Decoder...),
        but not for a Model subclass: save() fails without it. The default from_config(), cls(**config), rebuilds the model from it.
        """
        return {**super().get_config(),
            "num_layers": self._num_layers,
            "embedding_dim": self._embedding_dim,
            "num_heads": self._num_heads,
            "fully_connected_dim": self._fully_connected_dim,
            "input_vocab_size": self._input_vocab_size,
            "target_vocab_size": self._target_vocab_size,
            "max_positional_encoding_input": self._max_positional_encoding_input,
            "max_positional_encoding_target": self._max_positional_encoding_target,
            "dropout_rate": self._dropout_rate,
            "layernorm_eps": self._layernorm_eps,
        }

    def NextWord(self, encoder_input, output):
        """
        Helper function for summarization that uses the model to predict just the next word.
        Arguments:
            encoder_input (Tensor): Input data to summarize
            output (Tensor): (incomplete) target (summary)
        Returns:
            predicted_id (Tensor): The id of the predicted word
        """
        # Run the prediction of the next word with the transformer model. call() makes the masks
        predictions = self((encoder_input, output), training=False)
        predictions = predictions[: ,-1:, :]
        predicted_id = ops.cast(ops.argmax(predictions, axis=-1), "int32")
        return predicted_id

    def FunctionalView(self, encoder_length:int, decoder_length:int):
        """
        A functional model made of this model's own encoder, decoder and final layer (the same layers and weights), called on keras.Input()s of known lengths,
        the way call() calls them. plot_model() and summary() can't see inside a subclassed Model's call(): they show one box with "?" shapes.
        This view shows the graph and the shapes. Encoder and Decoder are subclassed Layers too, so they stay single boxes.
        Arguments:
            encoder_length (int): length of the input sentence (the document), e.g. encoder_maxlen
            decoder_length (int): length of the output sentence (the summary so far), e.g. decoder_maxlen - 1
        """
        input_sentence = Input(shape=(encoder_length,), dtype="int32", name="input_sentence")
        output_sentence = Input(shape=(decoder_length,), dtype="int32", name="output_sentence")
        enc_padding_mask = create_padding_mask(input_sentence)
        look_ahead_mask = create_look_ahead_mask(decoder_length)
        enc_output = self._encoder(input_sentence, training=False, padding_mask=enc_padding_mask)
        dec_output, _ = self._decoder(output_sentence, enc_output=enc_output, training=False, look_ahead_mask=look_ahead_mask, padding_mask=enc_padding_mask)
        return Model([input_sentence, output_sentence], self._final_layer(dec_output), name=f"{self.name}_view")

    def Plot(self, encoder_length:int, decoder_length:int, to_file:str = "output/TransformerSummarizer.png"):
        """
        Plots FunctionalView(encoder_length, decoder_length) to to_file, and prints its summary().
        """
        view = self.FunctionalView(encoder_length, decoder_length)
        view.summary()
        plot_model(
            view,
            to_file=to_file,
            show_shapes=True,
            show_dtype=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            show_layer_activations=True)

def NLPTransformerTests():
    """
    1. The course's shape test.
    2. The masks, through the whole model, with 2 documents of 7 token ids having padding at the end ([2, 3, 1, 3, 0, 0, 0] and [5, 6, 0, 0, 0, 0, 0]):
       - padding mask: the embedding of the padding id 0 is changed, and the output must not change.
       - look-ahead mask: the summary ids at positions 4-6 are changed, and the output at positions 0-3 must not change.
    3. The loss: Loss() on a target with padding equals the mean of the cross-entropy, -log(softmax(logits)[true word]), over the real target tokens.
    4. compile() and fit() on 2 batches of different lengths: the loss goes down.
    """
    print(f"\n=== {NLPTransformerTests.__name__} ===")
    # Test your function!
    n_layers = 3
    emb_d = 13
    n_heads = 17
    fully_connected_dim = 8
    input_vocab_size = 300
    target_vocab_size = 350
    max_positional_encoding_input = 12
    max_positional_encoding_target = 12

    transformer = NLPTransformer(n_layers, 
        emb_d, 
        n_heads, 
        fully_connected_dim, 
        input_vocab_size, 
        target_vocab_size, 
        max_positional_encoding_input,
        max_positional_encoding_target)

    # 0 is the padding value
    sentence_a = numpy.array([[2, 3, 1, 3, 0, 0, 0]])
    sentence_b = numpy.array([[1, 3, 4, 0, 0, 0, 0]])

    test_summary, att_weights = transformer((sentence_a, sentence_b), training=False, return_attention_weights=True)

    print(f"Using num_layers={n_layers}, target_vocab_size={target_vocab_size} and num_heads={n_heads}:\n")
    print(f"sentence_a has shape:{sentence_a.shape}")
    print(f"sentence_b has shape:{sentence_b.shape}")

    print(f"\nOutput of transformer (summary) has shape:{test_summary.shape}\n")
    print("Attention weights:")
    for name, tensor in att_weights.items():
        print(f"{name} has shape:{tensor.shape}")
    assert tuple(test_summary.shape) == (1, 7, target_vocab_size), f"{bcolors.FAIL}Wrong output shape: {test_summary.shape}{bcolors.DEFAULT}"
    assert len(att_weights) == 2 * n_layers, f"{bcolors.FAIL}Expected {2 * n_layers} attention weights, got {len(att_weights)}{bcolors.DEFAULT}"

    # The masks
    documents = numpy.array([[2, 3, 1, 3, 0, 0, 0], [5, 6, 0, 0, 0, 0, 0]])
    summaries = numpy.array([[1, 3, 4, 7, 8, 9, 2], [1, 5, 6, 2, 9, 8, 7]])
    run = lambda documents, summaries: ops.convert_to_numpy(transformer((documents, summaries), training=False))
    out = run(documents, summaries)
    # call() makes the padding mask from the token ids, so changing the padded ids would also unmask them. Change the embedding of the padding id 0 instead:
    # the same mask, other vectors at the padded positions
    embeddings = transformer._encoder._embedding.embeddings
    saved = ops.convert_to_numpy(embeddings)
    changed = saved.copy()
    changed[0] = 99.
    embeddings.assign(changed)
    largest_change_padding = numpy.abs(out - run(documents, summaries)).max()
    embeddings.assign(saved)
    summaries_future_changed = summaries.copy()
    summaries_future_changed[:, 4:] = 11
    largest_change_future = numpy.abs(out - run(documents, summaries_future_changed))[:, :4].max()
    print(f"\nLargest change in the output when the embedding of the padding of the documents changes (padding mask): {largest_change_padding:.6f}")
    print(f"Largest change at summary positions 0-3 when the ids at positions 4-6 change (look-ahead mask): {largest_change_future:.6f}")
    assert largest_change_padding < 1e-5, f"{bcolors.FAIL}The padding of the documents leaks into the output: largest change {largest_change_padding}{bcolors.DEFAULT}"
    assert largest_change_future < 1e-5, f"{bcolors.FAIL}Summary positions see later ones: largest change {largest_change_future}{bcolors.DEFAULT}"

    # The loss
    target = numpy.array([[3, 4, 0, 0], [5, 0, 0, 0]])
    logits = ops.convert_to_numpy(transformer((documents, numpy.ones_like(target)), training=False))
    probabilities = ops.convert_to_numpy(ops.softmax(logits, axis=-1))
    real = target != 0
    expected = -numpy.log(numpy.take_along_axis(probabilities, target[..., None], axis=-1)[..., 0])[real].mean()
    loss = float(ops.convert_to_numpy(NLPTransformer.Loss()(target, logits)))
    print(f"\nLoss over the {real.sum()} real target tokens: {loss:.6f}, expected {expected:.6f}")
    assert numpy.isclose(loss, expected, rtol=1e-5), f"{bcolors.FAIL}The loss does not leave the padding out: {loss}, expected {expected}{bcolors.DEFAULT}"

    # compile() and fit()
    transformer.compile(optimizer="adam", loss=NLPTransformer.Loss())
    rng = numpy.random.default_rng(0)
    for length in (6, 8):
        inputs = rng.integers(1, input_vocab_size, size=(8, length))
        targets = rng.integers(1, target_vocab_size, size=(8, length))
        history = transformer.fit((inputs, targets[:, :-1]), targets[:, 1:], epochs=5, verbose=0)
        losses = history.history["loss"]
        print(f"fit() with sequences of {length} token ids: loss {losses[0]:.4f} -> {losses[-1]:.4f}")
        assert losses[-1] < losses[0], f"{bcolors.FAIL}The loss does not go down: {losses}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    NLPTransformerTests()
