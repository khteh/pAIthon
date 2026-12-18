import numpy
from keras import ops, saving
from keras.models import Sequential
from keras.layers import Dense, Dropout, Layer, MultiHeadAttention, LayerNormalization
from keras.regularizers import l2
from Transformer.masks import create_padding_mask
from utils.TermColour import bcolors
@saving.register_keras_serializable()
class EncoderLayer(Layer):
    """
    The encoder layer is composed by a multi-head self-attention mechanism,
    followed by a simple, positionwise fully connected feed-forward network. 
    This architecture includes a residual connection around each of the two 
    sub-layers, followed by layer normalization.
    """
    def __init__(self, embedding_dim, num_heads, fully_connected_dim, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
        super().__init__(**kwargs) # Keras 3 records the constructor arguments itself (get_config()), as they are plain numbers: saving and loading need nothing more
        self.mha = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embedding_dim,
            dropout=dropout_rate
        )
        self.ffn = Sequential([
                Dense(fully_connected_dim, activation='relu', kernel_regularizer=l2(1e-4)),  # (batch_size, seq_len, d_model). Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
                Dense(embedding_dim, kernel_regularizer=l2(1e-4))  # (batch_size, seq_len, d_model). Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
            ])
        self.layernorm1 = LayerNormalization(epsilon=layernorm_eps)
        self.layernorm2 = LayerNormalization(epsilon=layernorm_eps)
        self.dropout_ffn = Dropout(dropout_rate)
    
    def call(self, x, training, padding_mask):
        """
        Forward pass for the Encoder Layer.
        The two masks:
                                                            What it says	                                                        Shape
        Padding mask, from masks.create_padding_mask	    which tokens are real: 1 for a token, 0 for padding	                    (batch, 1, input_seq_len)
        attention_mask, the MultiHeadAttention parameter	which query-key pairs may attend to each other: 1 = may, 0 = may not	(batch, query_len, key_len), or anything that broadcasts to it

        Passing the padding mask as attention_mask works because of its middle dimension of 1. It broadcasts over all query positions, and the result is "no query position may attend to a padded key position". 
        So the padding mask is one particular attention mask, one that blocks columns. The look-ahead mask in DecoderLayer is another, one that blocks the upper triangle.
        Arguments:
            x (Tensor): Tensor of shape (batch_size, input_seq_len, fully_connected_dim)
            training (bool): Boolean, set to true to activate the training mode for dropout layers
            padding_mask (Tensor): shape (batch_size, 1, input_seq_len), 1 for a token and 0 for padding (masks.create_padding_mask), to ensure that the padding is not treated as part of the input
        Returns:
            encoder_layer_out (Tensor): Tensor of shape (batch_size, input_seq_len, embedding_dim)
        """
        # calculate self-attention using mha(~1 line).
        # Dropout is added by Keras automatically if the dropout parameter is non-zero during training
        # Keras 3 MultiHeadAttention.call(query, value, key=None, query_mask=None, value_mask=None, key_mask=None, attention_mask=None, ...)
        # attention_mask= by name: the 4th positional parameter is query_mask, so passing the mask 4th left the padding unmasked
        # The padding mask is used as the attention mask: its middle dimension of 1 broadcasts over all query positions, so that no position attends to a padded one
        self_mha_output = self.mha(x, x, x, attention_mask=padding_mask, training=training)  # Self attention (batch_size, input_seq_len, fully_connected_dim)
        
        # skip connection
        # apply layer normalization on sum of the input and the attention output to get the  
        # output of the multi-head attention layer
        skip_x_attention = self.layernorm1(x + self_mha_output)  # (batch_size, input_seq_len, fully_connected_dim)

        # pass the output of the multi-head attention layer through a ffn
        ffn_output = self.ffn(skip_x_attention)  # (batch_size, input_seq_len, fully_connected_dim)
        
        # apply dropout layer to ffn output during training
        # use `training=training`
        ffn_output = self.dropout_ffn(ffn_output, training=training)
        
        # apply layer normalization on sum of the output from multi-head attention (skip connection) and ffn output
        # to get the output of the encoder layer
        encoder_layer_out = self.layernorm2(skip_x_attention + ffn_output)  # (batch_size, input_seq_len, embedding_dim)
        return encoder_layer_out

def EncoderLayerTests():
    """
    Two input sequences with padding at the end, token ids [3, 4, 5, 0, 0] and [1, 2, 0, 0, 0]: the values at the padded positions are then changed,
    to 99 and -50, and the outputs at the real tokens must not change. They would, by up to 4.08 here, if the padding mask were not applied as the attention mask
    (as when it was passed as MultiHeadAttention's 4th positional argument, query_mask).
    """
    print(f"\n=== {EncoderLayerTests.__name__} ===")
    embedding_dim, num_heads, fully_connected_dim = 8, 2, 16
    rng = numpy.random.default_rng(0)
    token_ids = numpy.array([[3, 4, 5, 0, 0], [1, 2, 0, 0, 0]])
    real_tokens = token_ids != 0                       # (batch_size, input_seq_len): True at the real tokens
    padding_mask = create_padding_mask(token_ids)      # (batch_size, 1, input_seq_len)
    x = rng.uniform(size=(*token_ids.shape, embedding_dim)).astype("float32")

    encoderLayer_test = EncoderLayer(embedding_dim=embedding_dim, num_heads=num_heads, fully_connected_dim=fully_connected_dim)
    out = ops.convert_to_numpy(encoderLayer_test(x, training=False, padding_mask=padding_mask))

    x_padding_changed = x.copy()
    x_padding_changed[0, ~real_tokens[0]] = 99.
    x_padding_changed[1, ~real_tokens[1]] = -50.
    out_padding_changed = ops.convert_to_numpy(encoderLayer_test(x_padding_changed, training=False, padding_mask=padding_mask))

    largest_change = numpy.abs(out - out_padding_changed)[real_tokens].max()
    print(f"Using embedding_dim={embedding_dim}, num_heads={num_heads} and fully_connected_dim={fully_connected_dim}:\n")
    print(f"x has shape: {x.shape}, padding mask has shape: {tuple(padding_mask.shape)}")
    print(f"Output of encoder layer has shape: {out.shape}")
    print(f"Largest change at a real token when the padded positions change: {largest_change:.6f}")
    assert out.shape == x.shape, f"{bcolors.FAIL}Wrong output shape: {out.shape}, expected {x.shape}{bcolors.DEFAULT}"
    assert numpy.allclose(out[real_tokens], out_padding_changed[real_tokens], atol=1e-5), f"{bcolors.FAIL}The padding leaks into the real tokens: largest change {largest_change}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

if __name__ == "__main__":
    EncoderLayerTests()
