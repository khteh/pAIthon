import numpy
from keras import saving
from keras.models import Sequential
from keras.layers import Dense, Dropout, Layer, MultiHeadAttention, LayerNormalization
from keras.regularizers import l2
from keras import ops
from Transformer.masks import create_look_ahead_mask, create_padding_mask
from numpy.random import Generator, PCG64DXSM
from utils.TermColour import bcolors
rng = Generator(PCG64DXSM())

@saving.register_keras_serializable()
class DecoderLayer(Layer):
    """
    The decoder layer is composed by two multi-head attention blocks, 
    one that takes the new input and uses self-attention, and the other 
    one that combines it with the output of the encoder, followed by a
    fully connected block. 
    """
    def __init__(self, embedding_dim, num_heads, fully_connected_dim, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
        super().__init__(**kwargs) # Keras 3 records the constructor arguments itself (get_config()), as they are plain numbers: saving and loading need nothing more
        self.mha1 = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embedding_dim,
            dropout=dropout_rate
        )
        self.mha2 = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embedding_dim,
            dropout=dropout_rate
        )
        self.ffn = Sequential([
                Dense(fully_connected_dim, activation='relu', kernel_regularizer=l2(1e-4)),  # (batch_size, seq_len, d_model). Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
                Dense(embedding_dim, kernel_regularizer=l2(1e-4))  # (batch_size, seq_len, d_model)
            ])
        self.layernorm1 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm2 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm3 = LayerNormalization(epsilon=layernorm_eps)
        self.dropout_ffn = Dropout(dropout_rate)
    
    def call(self, x, enc_output, training, look_ahead_mask, padding_mask):
        """
        Forward pass for the Decoder Layer
        
        Arguments:
            x (Tensor): Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            enc_output (Tensor): Tensor of shape(batch_size, input_seq_len, fully_connected_dim)
            training (bool): Boolean, set to true to activate
                        the training mode for dropout layers
            look_ahead_mask (Tensor): shape (1, target_seq_len, target_seq_len), 1 on and below the diagonal (masks.create_look_ahead_mask):
                        in the self-attention of block 1, each target position attends only to itself and the positions before it.
                        stops a target position from seeing later ones, in block 1
            padding_mask (Tensor): shape (batch_size, 1, input_seq_len), 1 for a token and 0 for padding of the encoder input (masks.create_padding_mask):
                        in the attention of block 2 over the encoder output, no position attends to a padded one.
                        hides the encoder's padded positions, in block 2.
        Returns:
            out3 (Tensor): Tensor of shape (batch_size, target_seq_len, fully_connected_dim)
            attn_weights_block1 (Tensor): Tensor of shape (batch_size, num_heads, target_seq_len, target_seq_len)
            attn_weights_block2 (Tensor): Tensor of shape (batch_size, num_heads, target_seq_len, input_seq_len)
        """
        # enc_output.shape == (batch_size, input_seq_len, fully_connected_dim)
        
        # BLOCK 1
        # calculate self-attention and return attention scores as attn_weights_block1.
        # Dropout will be applied during training (~1 line).
        mult_attn_out1, attn_weights_block1 = self.mha1(x,x,x, attention_mask=look_ahead_mask, return_attention_scores=True, training=training)
        
        # apply layer normalization (layernorm1) to the sum of the attention output and the input (~1 line)
        Q1 = self.layernorm1(mult_attn_out1 + x)

        # BLOCK 2
        # calculate self-attention using the Q from the first block and K and V from the encoder output. 
        # Dropout will be applied during training
        # Return attention scores as attn_weights_block2 (~1 line)
        #print(f"enc_output: {enc_output.shape}")
        mult_attn_out2, attn_weights_block2 = self.mha2(query=Q1, key=enc_output,value=enc_output, return_attention_scores=True, training=training, attention_mask=padding_mask)
        
        # # apply layer normalization (layernorm2) to the sum of the attention output and the Q from the first block (~1 line)
        mult_attn_out2 = self.layernorm2(mult_attn_out2 + Q1)
                
        #BLOCK 3
        # pass the output of the second block through a ffn
        ffn_output = self.ffn(mult_attn_out2)
        
        # apply a dropout layer to the ffn output
        # use `training=training`
        ffn_output = self.dropout_ffn(ffn_output, training=training)
        
        # apply layer normalization (layernorm3) to the sum of the ffn output and the output of the second block
        out3 = self.layernorm3(ffn_output + mult_attn_out2)
        return out3, attn_weights_block1, attn_weights_block2

def DecoderLayerTests():
    """
    1. The course's shape test: one target sequence of 15 positions, and an encoder output of 7 positions.
    2. The two masks, with two target sequences of 6 positions and encoder outputs of 5, the encoder inputs having padding at the end (token ids
       [3, 4, 5, 0, 0] and [1, 2, 0, 0, 0]):
       - look-ahead mask (block 1): target positions 3-5 are changed, and the outputs at positions 0-2 must not change, as no position sees later ones.
       - padding mask (block 2): the encoder output at the padded positions is changed, to 99 and -50, and no output may change.
    """
    print(f"\n=== {DecoderLayerTests.__name__} ===")
    # Test your function!
    key_dim = 12
    n_heads = 16

    decoderLayer_test = DecoderLayer(embedding_dim=key_dim, num_heads=n_heads, fully_connected_dim=32)

    q = numpy.ones((1, 15, key_dim), dtype="float32")
    encoder_test_output = rng.uniform(size=(1, 7, 8)).astype("float32")
    look_ahead_mask = create_look_ahead_mask(q.shape[1])

    out, attn_w_b1, attn_w_b2 = decoderLayer_test(q, encoder_test_output, training=False, look_ahead_mask=look_ahead_mask, padding_mask=None)

    print(f"Using embedding_dim={key_dim} and num_heads={n_heads}:\n")
    print(f"q has shape:{q.shape}")
    print(f"Output of encoder has shape:{encoder_test_output.shape}\n")

    print(f"Output of decoder layer has shape:{out.shape}")
    print(f"Att Weights Block 1 has shape:{attn_w_b1.shape}")
    print(f"Att Weights Block 2 has shape:{attn_w_b2.shape}")
    assert tuple(out.shape) == (1, 15, key_dim) and tuple(attn_w_b1.shape) == (1, n_heads, 15, 15) and tuple(attn_w_b2.shape) == (1, n_heads, 15, 7), "Wrong output shapes"

    # The masks
    embedding_dim, num_heads, fully_connected_dim, target_seq_len = 8, 2, 16, 6
    token_ids = numpy.array([[3, 4, 5, 0, 0], [1, 2, 0, 0, 0]]) # The encoder inputs
    real_tokens = token_ids != 0
    padding_mask = create_padding_mask(token_ids)               # (batch_size, 1, input_seq_len)
    look_ahead_mask = create_look_ahead_mask(target_seq_len)    # (1, target_seq_len, target_seq_len)
    x = rng.uniform(size=(token_ids.shape[0], target_seq_len, embedding_dim)).astype("float32")
    enc_output = rng.uniform(size=(*token_ids.shape, embedding_dim)).astype("float32")
    decoderLayer_masks = DecoderLayer(embedding_dim=embedding_dim, num_heads=num_heads, fully_connected_dim=fully_connected_dim)
    run = lambda x, enc_output: ops.convert_to_numpy(decoderLayer_masks(x, enc_output, training=False, look_ahead_mask=look_ahead_mask, padding_mask=padding_mask)[0])
    out = run(x, enc_output)

    x_future_changed = x.copy()
    x_future_changed[:, 3:] += 50.
    largest_change_future = numpy.abs(out - run(x_future_changed, enc_output))[:, :3].max()

    enc_padding_changed = enc_output.copy()
    enc_padding_changed[0, ~real_tokens[0]] = 99.
    enc_padding_changed[1, ~real_tokens[1]] = -50.
    largest_change_padding = numpy.abs(out - run(x, enc_padding_changed)).max()

    print(f"\nUsing embedding_dim={embedding_dim}, num_heads={num_heads}, fully_connected_dim={fully_connected_dim} and {target_seq_len} target positions:")
    print(f"Largest change at target positions 0-2 when positions 3-5 change (look-ahead mask): {largest_change_future:.6f}")
    print(f"Largest change in the output when the padded encoder positions change (padding mask): {largest_change_padding:.6f}")
    assert largest_change_future < 1e-5, f"{bcolors.FAIL}Target positions see later ones: largest change {largest_change_future}{bcolors.DEFAULT}"
    assert largest_change_padding < 1e-5, f"{bcolors.FAIL}The encoder padding leaks into the output: largest change {largest_change_padding}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    DecoderLayerTests()
