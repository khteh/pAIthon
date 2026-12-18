import numpy
from keras import ops, saving
from keras.layers import Layer, Embedding, Dropout
from Transformer.positional_encoding import positional_encoding
from Transformer.masks import create_look_ahead_mask, create_padding_mask
from Transformer.DecoderLayer import DecoderLayer
from numpy.random import Generator, PCG64DXSM
from utils.TermColour import bcolors
rng = Generator(PCG64DXSM())

@saving.register_keras_serializable()
class Decoder(Layer):
    """
    The entire Decoder starts by passing the target input to an embedding layer 
    and using positional encoding to then pass the output through a stack of
    decoder Layers
    """ 
    _embedding_dim : int = None
    _num_layers: int = None
    _embedding: Embedding = None
    _pos_encoding = None
    _dec_layers = None
    _dropout = None
    def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, target_vocab_size, maximum_position_encoding, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
        super().__init__(**kwargs) # Keras 3 records the constructor arguments itself (get_config()), as they are plain numbers: saving and loading need nothing more
        self._embedding_dim = embedding_dim
        self._num_layers = num_layers
        self._embedding = Embedding(target_vocab_size, self._embedding_dim)
        # A backend tensor, not the NumPy array positional_encoding() returns: call() slices it with the sequence length. When the TensorFlow backend
        # traces the model for batches of different lengths, that length is a symbolic tensor, and slicing a NumPy array with it fails
        # ("'SymbolicTensor' object cannot be interpreted as an integer")
        self._pos_encoding = ops.convert_to_tensor(positional_encoding(maximum_position_encoding, self._embedding_dim))
        self._dec_layers = [DecoderLayer(embedding_dim=self._embedding_dim,
                                        num_heads=num_heads,
                                        fully_connected_dim=fully_connected_dim,
                                        dropout_rate=dropout_rate,
                                        layernorm_eps=layernorm_eps) 
                           for _ in range(self._num_layers)]
        self._dropout = Dropout(dropout_rate)
    
    def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
        """
        Forward  pass for the Decoder
        
        Arguments:
            x (Tensor): Tensor of shape (batch_size, target_seq_len): the target token ids
            enc_output (Tensor):  Tensor of shape(batch_size, input_seq_len, fully_connected_dim)
            training (bool): Boolean, set to true to activate
                        the training mode for dropout layers
            look_ahead_mask (Tensor): shape (1, target_seq_len, target_seq_len), 1 on and below the diagonal (masks.create_look_ahead_mask):
                        each target position attends only to itself and the positions before it. Passed to every DecoderLayer.
            padding_mask (Tensor): shape (batch_size, 1, input_seq_len), 1 for a token and 0 for padding of the encoder input (masks.create_padding_mask):
                        no target position attends to a padded encoder position. Passed to every DecoderLayer.
        Returns:
            x (Tensor): Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            attention_weights (dict[str: Tensor]): Dictionary of tensors containing all the attention weights
                                each of shape Tensor of shape (batch_size, num_heads, target_seq_len, input_seq_len)
        """
        seq_len = ops.shape(x)[1]
        attention_weights = {}
        
        # create word embeddings 
        x = self._embedding(x)
        
        # scale embeddings by multiplying by the square root of their dimension
        x *= ops.sqrt(ops.cast(self._embedding_dim, x.dtype))
        
        # add positional encodings to word embedding
        x += self._pos_encoding[:,:seq_len,:]

        # apply a dropout layer to x
        # use `training=training`
        x = self._dropout(x, training=training)

        # use a for loop to pass x through a stack of decoder layers and update attention_weights (~4 lines total)
        for i in range(self._num_layers):
            # pass x and the encoder output through a stack of decoder layers and save the attention weights
            # of block 1 and 2 (~1 line)
            # def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
            x, block1, block2 = self._dec_layers[i](x, enc_output=enc_output, training=training, look_ahead_mask=look_ahead_mask, padding_mask=padding_mask)

            #update attention_weights dictionary with the attention weights of block 1 and block 2
            attention_weights['decoder_layer{}_block1_self_att'.format(i+1)] = block1
            attention_weights['decoder_layer{}_block2_decenc_att'.format(i+1)] = block2
        
        # x.shape == (batch_size, target_seq_len, fully_connected_dim)
        return x, attention_weights

def DecoderTests():
    """
    1. The course's shape test: 3 target sequences of 4 token ids, an encoder output of 7 positions, 5 decoder layers.
    2. The two masks, through the embedding, the positional encoding and the stack of DecoderLayers, with 2 target sequences of 6 token ids and encoder
       outputs of 5 positions, the encoder inputs having padding at the end (token ids [3, 4, 5, 0, 0] and [1, 2, 0, 0, 0]):
       - look-ahead mask: the target token ids at positions 3-5 are changed, and the outputs at positions 0-2 must not change.
       - padding mask: the encoder output at the padded positions is changed, to 99 and -50, and no output may change.
    """
    print(f"\n=== {DecoderTests.__name__} ===")
    # Test your function!
    n_layers = 5
    emb_d = 13
    n_heads = 17
    fully_connected_dim = 16
    target_vocab_size = 300
    maximum_position_encoding = 6

    x = numpy.array([[3, 2, 1, 1], [2, 1, 1, 0], [2, 1, 1, 0]])

    encoder_test_output = rng.uniform(size=(3, 7, 9)).astype("float32")

    look_ahead_mask = create_look_ahead_mask(x.shape[1])

    decoder_test = Decoder(n_layers, emb_d, n_heads, fully_connected_dim, target_vocab_size,maximum_position_encoding)
    outd, att_weights = decoder_test(x, encoder_test_output, training=False, look_ahead_mask=look_ahead_mask, padding_mask=None)

    print(f"Using num_layers={n_layers}, embedding_dim={emb_d} and num_heads={n_heads}:\n")
    print(f"x has shape:{x.shape}")
    print(f"Output of encoder has shape:{encoder_test_output.shape}\n")

    print(f"Output of decoder has shape:{outd.shape}\n")
    print("Attention weights:")
    for name, tensor in att_weights.items():
        print(f"{name} has shape:{tensor.shape}")
    assert tuple(outd.shape) == (3, 4, emb_d), f"{bcolors.FAIL}Wrong output shape: {outd.shape}{bcolors.DEFAULT}"
    assert len(att_weights) == 2 * n_layers, f"{bcolors.FAIL}Expected {2 * n_layers} attention weights, got {len(att_weights)}{bcolors.DEFAULT}"
    for i in range(1, n_layers + 1):
        assert tuple(att_weights[f"decoder_layer{i}_block1_self_att"].shape) == (3, n_heads, 4, 4), f"{bcolors.FAIL}Wrong shape of decoder_layer{i}_block1_self_att{bcolors.DEFAULT}"
        assert tuple(att_weights[f"decoder_layer{i}_block2_decenc_att"].shape) == (3, n_heads, 4, 7), f"{bcolors.FAIL}Wrong shape of decoder_layer{i}_block2_decenc_att{bcolors.DEFAULT}"

    # The masks
    num_layers, embedding_dim, num_heads, fully_connected_dim, target_vocab_size, maximum_position_encoding = 2, 8, 2, 16, 10, 20
    target_ids = rng.integers(1, target_vocab_size, size=(2, 6))
    encoder_ids = numpy.array([[3, 4, 5, 0, 0], [1, 2, 0, 0, 0]])
    real_tokens = encoder_ids != 0
    look_ahead_mask = create_look_ahead_mask(target_ids.shape[1])
    padding_mask = create_padding_mask(encoder_ids)
    enc_output = rng.uniform(size=(*encoder_ids.shape, embedding_dim)).astype("float32")
    decoder_masks = Decoder(num_layers, embedding_dim, num_heads, fully_connected_dim, target_vocab_size, maximum_position_encoding)
    run = lambda target_ids, enc_output: ops.convert_to_numpy(decoder_masks(target_ids, enc_output, training=False, look_ahead_mask=look_ahead_mask, padding_mask=padding_mask)[0])
    out = run(target_ids, enc_output)

    target_ids_future_changed = target_ids.copy()
    target_ids_future_changed[:, 3:] = (target_ids[:, 3:] % (target_vocab_size - 1)) + 1  # other ids, still in 1..target_vocab_size-1
    largest_change_future = numpy.abs(out - run(target_ids_future_changed, enc_output))[:, :3].max()

    enc_padding_changed = enc_output.copy()
    enc_padding_changed[0, ~real_tokens[0]] = 99.
    enc_padding_changed[1, ~real_tokens[1]] = -50.
    largest_change_padding = numpy.abs(out - run(target_ids, enc_padding_changed)).max()

    print(f"\nUsing num_layers={num_layers}, embedding_dim={embedding_dim}, num_heads={num_heads}, fully_connected_dim={fully_connected_dim} and {target_ids.shape[1]} target positions:")
    print(f"Largest change at target positions 0-2 when the ids at positions 3-5 change (look-ahead mask): {largest_change_future:.6f}")
    print(f"Largest change in the output when the padded encoder positions change (padding mask): {largest_change_padding:.6f}")
    assert largest_change_future < 1e-5, f"{bcolors.FAIL}Target positions see later ones: largest change {largest_change_future}{bcolors.DEFAULT}"
    assert largest_change_padding < 1e-5, f"{bcolors.FAIL}The encoder padding leaks into the output: largest change {largest_change_padding}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    DecoderTests()
