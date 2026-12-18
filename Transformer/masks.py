from keras import ops
def create_look_ahead_mask(sequence_length):
    """
    Returns a lower triangular matrix filled with ones. This helps softmax computation give the appropriate weights to the words in the input sequence.
    
    Arguments:
        sequence_length (int): matrix size
    
    Returns:
        mask (Tensor): float32 binary tensor of size (1, sequence_length, sequence_length)
    """
    return ops.tril(ops.ones((1, sequence_length, sequence_length), dtype="float32"))

def create_padding_mask(decoder_token_ids):
    """
    Creates a matrix mask for the padding cells. This helps softmax computation give the appropriate weights to the words in the input sequence.
    
    Arguments:
        decoder_token_ids (matrix like): matrix of size (n, m)
    
    Returns:
        mask (Tensor): float32 binary tensor of size (n, 1, m): 0 where the token id is 0 (padding), 1 elsewhere
    """    
    seq = 1 - ops.cast(ops.equal(decoder_token_ids, 0), "float32")

    # add extra dimensions to add the padding to the attention logits. 
    # this will allow for broadcasting later when comparing sequences
    return ops.expand_dims(seq, axis=1)
