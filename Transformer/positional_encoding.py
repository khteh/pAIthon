import numpy
def positional_encoding(positions, d_model):
    """
    Precomputes a matrix with all the positional encodings.
    
    Arguments:
        positions (int): Maximum number of positions to be encoded 
        d_model (int): Encoding size 
    
    Returns:
        pos_encoding (numpy.ndarray): A float32 matrix of shape (1, position, d_model) with the positional encodings.
            A NumPy array works with every Keras backend: Keras ops and layers take it as a constant.
    """
    position = numpy.arange(positions)[:, numpy.newaxis]
    k = numpy.arange(d_model)[numpy.newaxis, :]
    i = k // 2
    
    # initialize a matrix angle_rads of all the angles
    # So for dimension pair i (dimensions 2i and 2i + 1), the angle at position pos is:
    # angle = pos × ω_i, with ω_i = 1 / 10000^(2i / d_model)
    # ω_i is how fast that dimension turns per position. Its wavelength, the number of positions for one full cycle, is 2π / ω_i = 2π × 10000^(2i / d_model). With d_model = 512:

    # Dimension d (= 2i)	ω, radians per position	Wavelength, in positions	Over your 50 positions
    # 0	                    1	                    6.3	                        about 8 full cycles: the fast stripes on the left
    # 116	                0.12	                50	                        about one cycle
    # 256	                0.01	                628	                        less than a tenth of a cycle
    # 510	                0.0001	                about 60,600	            0.005 radians: sin stays about 0, cos about 1, the flat band on the right

    # The wavelength grows by the same factor with every step in d, from 2π up to about 10,000 × 2π. That matches your heat map: the stripes run out around d = 120–200, where the wavelength passes the 50 positions plotted.
    # The authors chose this on purpose:
    # - Each position gets its own pattern, like the hands of a clock running at very different speeds: the fast dimensions tell nearby positions apart, and the slow ones still differ over long distances.
    # - Relative offsets are easy to learn. For any fixed offset k, the encoding of pos + k is a fixed rotation of the encoding of pos, the same for every pos. So attention can learn "three words back" once, rather than for every position.
    # - 10,000 is a design choice, not a mathematical necessity. It sets the longest wavelength, so that sequences far longer than the training data still get distinct positions.    
    angle_rates = 1 / numpy.power(10000, (2 * i) / numpy.float32(d_model))
    angle_rads = position * angle_rates

    # apply sin to even indices in the array; 2i
    angle_rads[:, 0::2] = numpy.sin(angle_rads[:, 0::2])

    # apply cos to odd indices in the array; 2i+1
    angle_rads[:, 1::2] = numpy.cos(angle_rads[:, 1::2])
    
    pos_encoding = angle_rads[numpy.newaxis, ...]
    return pos_encoding.astype(numpy.float32)

def PositionalEncodingTests():
    """
    Checks the positional encodings of 50 positions with d_model = 512, and saves their heat map to output/PositionalEncoding.png:
    one row per position, one column per dimension. The low dimensions change fast from row to row (high frequencies), the high ones slowly,
    so every row is a different pattern: that's how the model tells the positions apart.
    """
    # Imported here, not at the top: Encoder and Decoder import this module, and only the test draws
    import matplotlib.pyplot as plt
    from utils.FigureUtils import SaveOrShow
    from utils.TermColour import bcolors
    print(f"\n=== {PositionalEncodingTests.__name__} ===")
    pos_encoding = positional_encoding(50, 512)
    print(f"pos_encoding: {pos_encoding.shape}, {pos_encoding.dtype}")
    assert pos_encoding.shape == (1, 50, 512) and pos_encoding.dtype == numpy.float32, f"{bcolors.FAIL}Wrong shape or dtype: {pos_encoding.shape}, {pos_encoding.dtype}{bcolors.DEFAULT}"
    assert numpy.abs(pos_encoding).max() <= 1, f"{bcolors.FAIL}sin and cos values should lie in [-1, 1]: {numpy.abs(pos_encoding).max()}{bcolors.DEFAULT}"
    # Position 0: every angle is 0, so the even dimensions are sin(0) = 0 and the odd ones cos(0) = 1
    assert numpy.allclose(pos_encoding[0, 0, 0::2], 0) and numpy.allclose(pos_encoding[0, 0, 1::2], 1), f"{bcolors.FAIL}Position 0 should be 0, 1, 0, 1, ...: {pos_encoding[0, 0, :6]}{bcolors.DEFAULT}"
    assert len(numpy.unique(pos_encoding[0], axis=0)) == 50, f"{bcolors.FAIL}Every position should have its own encoding{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}Shape (1, 50, 512), float32, values in [-1, 1], position 0 is 0, 1, 0, 1, ..., and all 50 positions are different{bcolors.DEFAULT}")

    fig = plt.figure(figsize=(16, 8)) # figsize = (width, height)
    plt.pcolormesh(pos_encoding[0], cmap='RdBu')
    plt.xlabel('d')
    plt.xlim((0, 512))
    plt.ylabel('Position')
    plt.title("Positional encoding: 50 positions, d_model = 512")
    plt.colorbar()
    SaveOrShow(fig, "output/PositionalEncoding.png")

if __name__ == "__main__":
    PositionalEncodingTests()
