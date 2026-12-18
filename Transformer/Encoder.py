import numpy
from keras import ops, saving
from keras.layers import Dropout, Embedding, Layer
from Transformer.EncoderLayer import EncoderLayer
from Transformer.masks import create_padding_mask
from Transformer.positional_encoding import positional_encoding
from utils.TermColour import bcolors
@saving.register_keras_serializable()
class Encoder(Layer):
    """
    The entire Encoder starts by passing the input to an embedding layer 
    and using positional encoding to then pass the output through a stack of
    encoder Layers
    """
    _embedding_dim : int = None
    _num_layers: int = None
    _embedding: Embedding = None
    _pos_encoding = None
    _enc_layers = None
    _dropout = None
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, maximum_position_encoding, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
        super().__init__(**kwargs) # Keras 3 records the constructor arguments itself (get_config()), as they are plain numbers: saving and loading need nothing more
        self._embedding_dim = embedding_dim
        self._num_layers = num_layers
        self._embedding = Embedding(input_vocab_size, self._embedding_dim)
        # A backend tensor, not the NumPy array positional_encoding() returns: call() slices it with the sequence length. When the TensorFlow backend
        # traces the model for batches of different lengths, that length is a symbolic tensor, and slicing a NumPy array with it fails
        # ("'SymbolicTensor' object cannot be interpreted as an integer")
        self._pos_encoding = ops.convert_to_tensor(positional_encoding(maximum_position_encoding, self._embedding_dim))
        self._enc_layers = [EncoderLayer(embedding_dim=self._embedding_dim,
                                        num_heads=num_heads,
                                        fully_connected_dim=fully_connected_dim,
                                        dropout_rate=dropout_rate,
                                        layernorm_eps=layernorm_eps) 
                           for _ in range(self._num_layers)]
        self._dropout = Dropout(dropout_rate)
        
    def call(self, x, training, padding_mask):
        """
        Forward pass for the Encoder
        
        Arguments:
            x (Tensor): Tensor of shape (batch_size, seq_len): the token ids
            training (bool): Boolean, set to true to activate
                        the training mode for dropout layers
            padding_mask (Tensor): shape (batch_size, 1, seq_len), 1 for a token and 0 for padding (masks.create_padding_mask),
                    to ensure that the padding is not treated as part of the input. Passed to every EncoderLayer.

        Returns:
            x (Tensor): Tensor of shape (batch_size, seq_len, embedding dim)
        """
        seq_len = ops.shape(x)[1]
        
        # Pass input through the Embedding layer
        x = self._embedding(x)  # (batch_size, input_seq_len, embedding_dim)
        # Scale embedding by multiplying it by the square root of the embedding dimension
        x *= ops.sqrt(ops.cast(self._embedding_dim, x.dtype))
        # Add the position encoding to embedding
        x += self._pos_encoding[:, :seq_len, :]
        # Pass the encoded embedding through a dropout layer
        # use `training=training`
        x = self._dropout(x, training=training)
        # Pass the output through the stack of encoding layers 
        for i in range(self._num_layers):
            x = self._enc_layers[i](x, training=training, padding_mask=padding_mask)
        return x  # (batch_size, input_seq_len, embedding_dim)

def EncoderTests():
    """
    1. Shapes: two sequences of 5 token ids give an output of shape (2, 5, embedding_dim).
    2. Padding: the token ids are [3, 4, 5, 0, 0] and [1, 2, 0, 0, 0]. The ids at the padded positions are then changed, to 7 and 9, with the same padding mask,
       and the outputs at the real tokens must not change: through the embedding, the positional encoding and every EncoderLayer, no real token sees the padding.
    """
    print(f"\n=== {EncoderTests.__name__} ===")
    num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, maximum_position_encoding = 2, 8, 2, 16, 10, 20
    token_ids = numpy.array([[3, 4, 5, 0, 0], [1, 2, 0, 0, 0]])
    real_tokens = token_ids != 0
    padding_mask = create_padding_mask(token_ids)
    encoder_test = Encoder(num_layers=num_layers, embedding_dim=embedding_dim, num_heads=num_heads, fully_connected_dim=fully_connected_dim,
                           input_vocab_size=input_vocab_size, maximum_position_encoding=maximum_position_encoding)
    out = ops.convert_to_numpy(encoder_test(token_ids, training=False, padding_mask=padding_mask))

    token_ids_padding_changed = token_ids.copy()
    token_ids_padding_changed[0, ~real_tokens[0]] = 7
    token_ids_padding_changed[1, ~real_tokens[1]] = 9
    out_padding_changed = ops.convert_to_numpy(encoder_test(token_ids_padding_changed, training=False, padding_mask=padding_mask))
    largest_change = numpy.abs(out - out_padding_changed)[real_tokens].max()

    print(f"Using num_layers={num_layers}, embedding_dim={embedding_dim}, num_heads={num_heads}, fully_connected_dim={fully_connected_dim}, "
          f"input_vocab_size={input_vocab_size} and maximum_position_encoding={maximum_position_encoding}:\n")
    print(f"token ids have shape: {token_ids.shape}, padding mask has shape: {tuple(padding_mask.shape)}")
    print(f"Output of encoder has shape: {out.shape}")
    print(f"Largest change at a real token when the token ids at the padded positions change: {largest_change:.6f}")
    assert out.shape == (*token_ids.shape, embedding_dim), f"{bcolors.FAIL}Wrong output shape: {out.shape}{bcolors.DEFAULT}"
    assert largest_change < 1e-5, f"{bcolors.FAIL}The padding leaks into the real tokens: largest change {largest_change}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    EncoderTests()
