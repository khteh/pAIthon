import os
# BigGAN runs on Keras 3. The backend must be chosen before anything imports keras.
os.environ.setdefault("KERAS_BACKEND", "jax")
import keras, numpy
from keras import ops
from keras.initializers import Orthogonal
from keras.models import Model, Sequential
from keras.layers import Input, Conv2D, Activation, ReLU, Embedding, Dense, BatchNormalization, AveragePooling2D, MaxPool2D, Layer, SpectralNormalization, UpSampling2D
from keras.optimizers import Adam
from keras.utils import plot_model
from utils.GPU import UseCPU
from utils.TermColour import bcolors

def orthogonal_regularization(weight):
    """
    Function for computing the orthogonal regularization term for a given weight matrix.

    ## The Truncation Trick and Orthogonal Regularization
    Truncates the range of values of random noise z. Truncation to values close to 0 increases fidelity but decreases variety. Truncation to values further from 0 does the opposite.
    Truncation results in a different distribution of z values from the one seen in training, which can cause saturation artifacts. 
    The authors address this by making G well-defined, or *smooth*, on the full distribution of z values.

    To do this, they employ orthogonal regularization, first introduced in [Neural Photo Editing with Introspective Adversarial Networks](https://arxiv.org/abs/1609.07093) (Brock et al. 2017). 
    The authors modify this regularization technique for BigGAN and formulate it as

    R_beta(W) = beta||(W.T @ W) * (1 - I)||^2_F,

    where 1 denotes a matrix of 1's, I the identity matrix (ops.eye: 1 on the diagonal, 0 elsewhere), @ matrix multiplication and * cell-by-cell multiplication. This regularization term removes the diagonal terms from the regularization and aims to minimize the pairwise cosine similarity between filters without constraining their norm.
    Refer to the StyleGAN notebook for the truncation trick code.

    weight: a Conv2D or Dense kernel. Keras stores the filters in the last dimension.
    Returns the term without beta. It is 0 when all filters are orthogonal (perpendicular) to each other. Not called yet: this module doesn't train.

    Example: 3 filters with 2 weights each, one filter per column: a = (1, 0), b = (0, 2), c = (1, 1)

    weight           similarity = W.T @ W     with the diagonal set to 0    squared
         a  b  c          a  b  c                  a  b  c                       a  b  c
       [[1, 0, 1],   a  [[1, 0, 1],           a  [[0, 0, 1],                a  [[0, 0, 1],
        [0, 2, 1]]   b   [0, 4, 2],           b   [0, 0, 2],                b   [0, 0, 4],
                     c   [1, 2, 2]]           c   [1, 2, 0]]                c   [1, 4, 0]]

    W has the shape (2, 3): 2 weights per filter, 3 filters. W.T's shape is (3, 2), with one filter per row:

    W, shape (2, 3)          W.T, shape (3, 2)
         a  b  c
       [[1, 0, 1],           a  [[1, 0],
        [0, 2, 1]]           b   [0, 2],
                             c   [1, 1]]

    W.T @ W then multiplies every row of W.T (a filter) with every column of W (also a filter). That gives one dot product for each pair of filters, so the shape is (3, 2) x (2, 3) = (3, 3):

            a                  b                  c
    a   1*1 + 0*0 = 1      1*0 + 0*2 = 0      1*1 + 0*1 = 1
    b   0*1 + 2*0 = 0      0*0 + 2*2 = 4      0*1 + 2*1 = 2
    c   1*1 + 1*0 = 1      1*0 + 1*2 = 2      1*1 + 1*1 = 2

    W.T @ W: What it does is list every pair in two places, because it compares all filters with all filters. The matrix is symmetric: the part above the diagonal is a mirror image of the part below.

    Result: the sum of the last matrix = 1 + 4 + 1 + 4 = 10
    - a and b are orthogonal: their dot product is 1 * 0 + 0 * 2 = 0, so they add nothing.
    - a and c point partly in the same direction: 1 * 1 + 0 * 1 = 1. So do b and c: 0 * 1 + 2 * 1 = 2. Every pair counts twice: (a, c) and (c, a) when the function adds up all the cells.
    - The diagonal is each filter with itself (its squared length: 1, 4 and 2). It is set to 0, so a filter's length adds nothing by itself.
    Without c, the result would be 0.
    """
    # ops.reshape first puts each filter's weights into one column.
    weight = ops.reshape(weight, [-1, weight.shape[-1]])   # One column per filter
    similarity = ops.matmul(ops.transpose(weight), weight) # (filters, filters): the dot product of each pair of filters
    # 1. ops.eye(3) makes a 3x3 matrix with 1 on the diagonal and 0 elsewhere. The 3 is weight.shape[-1], the number of filters.

    # [[1, 0, 0],
    #  [0, 1, 0],
    #  [0, 0, 1]]

    # 2. 1 - ops.eye(3) turns that around: 0 on the diagonal, 1 elsewhere.

    # [[0, 1, 1],
    #  [1, 0, 1],
    #  [1, 1, 0]]

    # 3. similarity * (...) multiplies cell by cell. This sets the diagonal to 0: a cell times 0 becomes 0, and a cell times 1 stays as it is.

    # similarity         times              result
    # [[1, 0, 1],       [[0, 1, 1],       [[0, 0, 1],
    #  [0, 4, 2],        [1, 0, 1],        [0, 0, 2],
    #  [1, 2, 2]]        [1, 1, 0]]        [1, 2, 0]]

    # 4. ops.square(...) squares each cell. The 1 for a · c stays 1 in both places, because 1 * 1 = 1, and the 2 for b · c becomes 4 in both places.

    # [[0, 0, 1],
    #  [0, 0, 4],
    #  [1, 4, 0]]

    # 5. ops.sum(...) adds up all the cells: 1 + 4 + 1 + 4 = 10. Only here do the two copies of each pair come together.
    return ops.sum(ops.square(similarity * (1 - ops.eye(weight.shape[-1]))))

def orthogonal_regularization_test():
    '''
    Tests orthogonal_regularization with weights whose result is known.
    '''
    print(f"\n=== {orthogonal_regularization_test.__name__} ===")
    # 1. Orthogonal filters: every pair has a dot product of 0. The filters' lengths (1, 2 and 3) don't matter, because the diagonal is left out.
    # array([[1.,  0,  0],
    #        [ 0, 2.,  0],
    #        [ 0,  0, 3.]]) shape: (3, 3)
    result = float(orthogonal_regularization(ops.convert_to_tensor(numpy.diag([1., 2., 3.]), dtype="float32")))
    assert result == 0, f"{bcolors.FAIL}Orthogonal filters: expected 0, got {result}{bcolors.DEFAULT}"

    # 2. Filters 0 and 1 are the same, filter 2 is orthogonal to both. The pairs (0, 1) and (1, 0) count 1 * 1 each: 2 in total.
    weight = ops.convert_to_tensor([[1., 1., 0.], [0., 0., 1.]], dtype="float32") # One column per filter
    result = float(orthogonal_regularization(weight))
    assert result == 2, f"{bcolors.FAIL}Two identical filters: expected 2, got {result}{bcolors.DEFAULT}"

    # 3. A random Conv2D kernel (height, width, input channels, filters), compared with the same sum written as a loop over all pairs of filters.
    kernel = numpy.random.default_rng(0).normal(size=(3, 3, 4, 8)).astype("float32")
    filters = kernel.reshape(-1, 8)
    expected = sum(numpy.dot(filters[:, i], filters[:, j]) ** 2 for i in range(8) for j in range(8) if i != j)
    result = float(orthogonal_regularization(ops.convert_to_tensor(kernel)))
    assert numpy.isclose(result, expected, rtol=1e-4), f"{bcolors.FAIL}Random kernel: expected {expected}, got {result}{bcolors.DEFAULT}"

    # 4. A Conv2D kernel created with the Orthogonal() initializer, as in this module. Not exactly 0 because of rounding.
    result = float(orthogonal_regularization(Orthogonal(seed=0)((3, 3, 16, 32))))
    assert result < 1e-6, f"{bcolors.FAIL}Orthogonal() kernel: expected almost 0, got {result}{bcolors.DEFAULT}"
    print(f"{bcolors.OKGREEN}All tests passed!{bcolors.DEFAULT}")

class ClassConditionalBatchNorm2d(Layer):
    '''
    Class-conditional Batch Normalization

    Recall that batch norm aims to normalize activation statistics to a standard gaussian distribution (via an exponential moving average of minibatch mean and variances) but also applies trainable parameters, gamma and beta, to invert this operation if the model sees fit:
    y = ((x - miu^) / (alpha^ + epsilon)) * gamma + beta

    BigGAN injects class-conditional information by parameterizing gamma and beta as linear transformations of the class embedding, c. Recall that BigGAN also concatenates c with z skip connections (denoted [c, z]), so
    gamma := Wgamma.T * [c,z]
    beta := Wbeta.T * [c,z]

    The idea is actually very similar to the adaptive instance normalization (AdaIN) module that you implemented in the StyleGAN notebook.

    Values:
    in_channels: the dimension of the class embedding (c) + noise vector (z), a scalar
    out_channels: the dimension of the activation tensor to be normalized, a scalar
    '''
    _bn: BatchNormalization = None
    _class_scale_transform: SpectralNormalization = None
    _class_shift_transform: SpectralNormalization = None
    def __init__(self, in_channels, out_channels):
        super().__init__()
        #self._input = Input(shape=(in_channels, ))
        self._bn = BatchNormalization()
        self._class_scale_transform = SpectralNormalization(Dense(out_channels, use_bias=False, kernel_initializer=Orthogonal()))
        self._class_shift_transform = SpectralNormalization(Dense(out_channels, use_bias=False, kernel_initializer=Orthogonal()))

    def call(self, x, y):
        #x = self._input(x)
        # print(f"ClassConditionalBatchNorm2d() x: {x.shape}") # x: (5, 4, 4, 1536)
        normalized_image = self._bn(x)
        class_scale = (1 + self._class_scale_transform(y))[:, None, None, :] # Insert a new dimension of size 1 at axis=1 and axis=2
        class_shift = self._class_shift_transform(y)[:, None, None, :] # Insert a new dimension of size 1 at axis=1 and axis=2
        # print(f"class_scale: {class_scale.shape}, class_shift: {class_shift.shape}") # class_scale: (5, 1, 1, 1536), class_shift: (5, 1, 1, 1536)
        transformed_image = class_scale * normalized_image + class_shift
        return transformed_image

class AttentionBlock(Layer):
    '''
    Self-attention has been a successful technique in helping models learn arbitrary, long-term dependencies. [Self-Attention Generative Adversarial Networks](https://arxiv.org/abs/1805.08318) (Zhang et al. 2018) first introduced the self-attention mechanism into the GAN architecture. BigGAN augments its residual blocks with these attention blocks.
    **A Quick Primer on Self-Attention**
    Self-attention is just **scaled dot product attention**. Given a sequence S (with images, S is just the image flattened across its height and width), the model learns mappings to query (Q), key (K), and value (V) matrices:

        Q := W_q.T * S
        K := W_k.T * S
        V := W_v.T * S

    where W_q, W_k, and W_v are learned parameters. The subsequent self-attention mechanism is then computed as Attention(Q, K, V) = softmax((Q*K.T) / sqrt(d_k)) * V
    where d_k is the dimensionality of the Q, K matrices (SA-GAN and BigGAN both omit this term). Intuitively, you can think of the *query* matrix as containing the representations of each position with respect to itself and the *key* matrix as containing the representations of each position with respect to the others. 
    How important two positions are to each other is measured by dot product as Q * K.T, hence **dot product attention**. A softmax is applied to convert these relative importances to a probability distribution over all positions.
    Intuitively, the *value* matrix provides the importance weighting of the attention at each position, hence **scaled dot product attention**. Relevant positions should be assigned larger weight and irrelevant ones should be assigned smaller weight.

    Values:
    channels: number of channels in input
    '''
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.theta = SpectralNormalization(Conv2D(channels // 8, kernel_size=1, padding="valid", use_bias=False, kernel_initializer=Orthogonal()))
        self.phi = SpectralNormalization(Conv2D(channels // 8, kernel_size=1, padding="valid", use_bias=False, kernel_initializer=Orthogonal()))
        self.g = SpectralNormalization(Conv2D(channels // 2, kernel_size=1, padding="valid", use_bias=False, kernel_initializer=Orthogonal()))
        self.o = SpectralNormalization(Conv2D(channels, kernel_size=1, padding="valid", use_bias=False, kernel_initializer=Orthogonal()))
        # A trainable weight. It starts at 0, so an untrained attention block returns its input unchanged.
        self.gamma = self.add_weight(name="gamma", shape=(), initializer="zeros", trainable=True)

    def call(self, x):
        spatial_size = x.shape[1] * x.shape[2]

        # Apply convolutions to get query (theta), key (phi), and value (g) transforms
        theta = self.theta(x)
        phi = MaxPool2D((2,2))(self.phi(x))
        g = MaxPool2D((2,2))(self.g(x))

        # Reshape spatial size for self-attention
        """
        spatial_size: 64, theta: (5, 8, 8, 192)
        theta: (5, 64, 192), phi: (5, 4, 4, 192)
        phi: (5, 16, 192), g: (5, 4, 4, 768)
        g: (5, 16, 768)
        theta: (5, 64, 192), transposed: (5, 192, 64), phi: (5, 16, 192)
        g: (5, 16, 768), beta: (5, 64, 16)
        tmp: (5, 64, 768)
        """
        # print(f"spatial_size: {spatial_size}, theta: {theta.shape}")
        theta = ops.reshape(theta, [-1, spatial_size, self.channels // 8])
        # print(f"theta: {theta.shape}, phi: {phi.shape}")
        phi = ops.reshape(phi, [-1, spatial_size // 4, self.channels // 8])
        # print(f"phi: {phi.shape}, g: {g.shape}")
        g = ops.reshape(g, [-1, spatial_size // 4, self.channels // 2])
        # print(f"g: {g.shape}")
        # Compute dot product attention with query (theta) and key (phi) matrices
        phi_transposed = ops.transpose(phi, axes=[0, 2, 1])
        # print(f"theta: {theta.shape}, phi: {phi.shape}, transposed: {phi_transposed.shape}, ")
        beta = ops.softmax(ops.matmul(theta, phi_transposed), axis=-1)

        # Compute scaled dot product attention with value (g) and attention (beta) matrices
        # print(f"g: {g.shape}, beta: {beta.shape}")
        tmp = ops.matmul(beta, g)
        # print(f"tmp: {tmp.shape}")
        tmp = ops.reshape(tmp, [-1, x.shape[1], x.shape[2], self.channels // 2])
        o = self.o(tmp)

        # Apply gain and residual
        return self.gamma * o + x
    
class GResidualBlock(Layer):
    '''
    ### Generator Residual Block

    As with many state-of-the-art computer vision models, BigGAN employs skip connections in the form of residual blocks to map random noise to a fake image. You can think of BigGAN residual blocks as having 3 steps. Given input $x$ and class embedding y:
    1. h := bn-relu-upsample-conv(x, y)
    2. h := bn-relu-conv(h, y)
    3. x := upsample-conv(x)

    after which you can apply a residual connection and return h + x.

    Values:
    c_dim: the dimension of conditional vector [c, z], a scalar
    in_channels: the number of channels in the input, a scalar
    out_channels: the number of channels in the output, a scalar
    '''
    def __init__(self, c_dim, in_channels, out_channels):
        super().__init__()

        self.conv1 = SpectralNormalization(Conv2D(out_channels, kernel_size=3, padding="same", kernel_initializer=Orthogonal()))
        self.conv2 = SpectralNormalization(Conv2D(out_channels, kernel_size=3, padding="same", kernel_initializer=Orthogonal()))

        self.bn1 = ClassConditionalBatchNorm2d(c_dim, in_channels)
        self.bn2 = ClassConditionalBatchNorm2d(c_dim, out_channels)

        self.activation = ReLU()
        self.upsample_fn = UpSampling2D(size=2)     # upsample occurs in every gblock

        self.mixin = (in_channels != out_channels)
        if self.mixin:
            self.conv_mixin = SpectralNormalization(Conv2D(out_channels, kernel_size=1, padding="valid", kernel_initializer=Orthogonal()))

    def call(self, x, y):
        # print(f"GResidualBlock() x: {x.shape}")
        # h := upsample(x, y)
        h = self.bn1(x, y)
        h = self.activation(h)
        h = self.upsample_fn(h)
        h = self.conv1(h)

        # h := conv(h, y)
        h = self.bn2(h, y)
        h = self.activation(h)
        h = self.conv2(h)

        # x := upsample(x)
        x = self.upsample_fn(x)
        if self.mixin:
            x = self.conv_mixin(x)
        return h + x
    
class Generator():
    '''
    Generator Class
    Values:
    z_dim: the dimension of random noise sampled, a scalar
    shared_dim: the dimension of shared class embeddings, a scalar
    base_channels: the number of base channels, a scalar
    bottom_width: the height/width of image before it gets upsampled, a scalar
    n_classes: the number of image classes, a scalar
    '''
    _base_channels: int = None
    _bottom_width:int = None
    _z_dim:int = None
    _n_chunks: int = None
    _z_chunk_size: int = None
    _shared_dim:int = None
    shared_emb = None
    _classes:int = None
    _g_blocks = None
    _proj_z = None
    _proj_o = None
    model = None
    optimizer = None
    def __init__(self, base_channels=96, bottom_width=4, z_dim=120, shared_dim=128, n_classes=1000):
        #super().__init__()
        self._base_channels = base_channels
        self._bottom_width = bottom_width
        self._z_dim = z_dim
        self._shared_dim = shared_dim
        self._classes = n_classes
 
        self._n_chunks = 6    # 5 (generator blocks) + 1 (generator input)
        self._z_chunk_size = z_dim // self._n_chunks
 
        # No spectral normalization on embeddings, which authors observe to cripple the generator
        self.shared_emb = Embedding(n_classes, shared_dim, embeddings_initializer=Orthogonal())
 
        self._proj_z = Dense(16 * base_channels * bottom_width ** 2, kernel_initializer=Orthogonal())

        # Can't use one big Sequential since we are adding class+noise at each block
        self._g_blocks = []
        self._g_blocks.append([
                GResidualBlock(shared_dim + self._z_chunk_size, 16 * base_channels, 16 * base_channels),
                AttentionBlock(16 * base_channels),
            ])
        self._g_blocks.append([
                GResidualBlock(shared_dim + self._z_chunk_size, 16 * base_channels, 8 * base_channels),
                AttentionBlock(8 * base_channels),
            ])
        self._g_blocks.append([
                GResidualBlock(shared_dim + self._z_chunk_size, 8 * base_channels, 4 * base_channels),
                AttentionBlock(4 * base_channels),
            ])
        self._g_blocks.append([
                GResidualBlock(shared_dim + self._z_chunk_size, 4 * base_channels, 2 * base_channels),
                AttentionBlock(2 * base_channels),
            ])
        self._g_blocks.append([
                GResidualBlock(shared_dim + self._z_chunk_size, 2 * base_channels, base_channels),
                AttentionBlock(base_channels),
            ])
        self._proj_o = Sequential([
            BatchNormalization(),
            ReLU(),
            SpectralNormalization(Conv2D(3, kernel_size=1, padding="valid", kernel_initializer=Orthogonal())),
            Activation("tanh")
        ])
        z = Input(shape=(z_dim,), name="noise")
        y = Input(shape=(shared_dim,), name="class_embedding")
        self.model = Model([z, y], self.forward(z, y), name="Generator")
        self.optimizer = Adam(learning_rate=1e-4, beta_1=0.0, beta_2=0.999, epsilon=1e-6) # Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.

    def forward(self, z, y):
        '''
        z: random noise with size self.z_dim
        y: class embeddings with size self.shared_dim
            = NOTE =
            y should be class embeddings from self.shared_emb, not the raw class labels
        '''
        # Chunk z and concatenate to shared class embeddings
        zs = ops.split(z, self._n_chunks, axis=1) # 6 chunks of 20 values each
        z = zs[0]
        ys = [ops.concatenate([y, z], axis=1) for z in zs[1:]]
 
        # Project noise and reshape to feed through generator blocks
        h = self._proj_z(z)
        # print(f"h: {h.shape}")
        h = ops.reshape(h, [-1, self._bottom_width, self._bottom_width, 16 * self._base_channels])
        # print(f"h: {h.shape}")

        # Feed through generator blocks
        for idx, g_block in enumerate(self._g_blocks):
            h = g_block[0](h, ys[idx])
            h = g_block[1](h)
 
        # Project to 3 RGB channels with tanh to map values to [-1, 1]
        return self._proj_o(h)

class DResidualBlock(Layer):
    '''
    Discriminator residual block, which is simpler than the generator's. Note that the last residual block does not apply downsampling.
    1. h := relu-conv-relu-conv-downsample(x)
    2. x := conv-downsample(x)

    In the official BigGAN implementation, the architecture is slightly different for the first discriminator residual block, since it handles the raw image as input:
    1. h := conv-relu-conv-downsample(x)
    2. x := downsample-conv(x)

    After these two steps, you can return the residual connection h + x. You might notice that there is no class information in these residual blocks. 
    The authors inject class-conditional information after the final hidden layer (and before the output layer) via channel-wise dot product.

    Values:
    in_channels: the number of channels in the input, a scalar
    out_channels: the number of channels in the output, a scalar
    downsample: whether to apply downsampling
    use_preactivation: whether to apply an activation function before the first convolution
    '''
    _in_channels:int = None
    _out_channels: int = None
    _conv1: SpectralNormalization =  None
    _conv2: SpectralNormalization =  None
    _use_preactivation:bool = None
    _activation = None
    _downsample: bool = None
    _downsample_fn = None
    _mixin:bool = None
    _conv_mixin: SpectralNormalization = None
    def __init__(self, in_channels, out_channels, downsample=True, use_preactivation=False):
        super().__init__()
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._use_preactivation = use_preactivation  # apply preactivation in all except first dblock
        self._downsample = downsample    # downsample occurs in all except last dblock

    def build(self, input_shape):
        """
        When creating custom Keras layers by subclassing keras.layers.Layer, it is common practice to implement a build() method. 
        This method is where you define and create the layer's weights and biases, often depending on the input shape.
        """
        self._conv1 = SpectralNormalization(Conv2D(self._out_channels, kernel_size=3, padding="same", kernel_initializer=Orthogonal()))
        self._conv2 = SpectralNormalization(Conv2D(self._out_channels, kernel_size=3, padding="same", kernel_initializer=Orthogonal()))

        self._activation = ReLU()
        if self._downsample:
            self._downsample_fn = AveragePooling2D(2)
        self._mixin = (self._in_channels != self._out_channels) or self._downsample
        if self._mixin:
            self._conv_mixin = SpectralNormalization(Conv2D(self._out_channels, kernel_size=1, padding="valid", kernel_initializer=Orthogonal()))
        super().build(input_shape)

    def _residual(self, x):
        if self._use_preactivation:
            if self._mixin:
                x = self._conv_mixin(x)
            if self._downsample:
                x = self._downsample_fn(x)
        else:
            if self._downsample:
                x = self._downsample_fn(x)
            if self._mixin:
                x = self._conv_mixin(x)
        return x

    def call(self, x):
        # Apply preactivation if applicable
        h = ops.relu(x) if self._use_preactivation else x
        h = self._conv1(h)
        h = self._activation(h)
        h = self._conv2(h) # The notebook creates conv2 but never calls it. The paper's block (Figure 15c) has both convolutions.
        if self._downsample:
            h = self._downsample_fn(h)
        return h + self._residual(x)
    
class Discriminator():
    '''
    Discriminator Class
    Values:
    base_channels: the number of base channels, a scalar
    n_classes: the number of image classes, a scalar
    '''
    _base_channels:int = None
    _classes:int = None
    shared_emb = None
    _d_blocks = None
    _proj_o = None
    model = None
    optimizer = None
    def __init__(self, base_channels=96, n_classes=1000):
        #super().__init__()
        self._base_channels = base_channels
        self._classes = n_classes
        # For adding class-conditional evidence
        self.shared_emb = SpectralNormalization(Embedding(n_classes, 16 * base_channels, embeddings_initializer=Orthogonal()))
        self._d_blocks = [
            DResidualBlock(3, base_channels, downsample=True, use_preactivation=False),
            AttentionBlock(base_channels),

            DResidualBlock(base_channels, 2 * base_channels, downsample=True, use_preactivation=True),
            AttentionBlock(2 * base_channels),

            DResidualBlock(2 * base_channels, 4 * base_channels, downsample=True, use_preactivation=True),
            AttentionBlock(4 * base_channels),

            DResidualBlock(4 * base_channels, 8 * base_channels, downsample=True, use_preactivation=True),
            AttentionBlock(8 * base_channels),

            DResidualBlock(8 * base_channels, 16 * base_channels, downsample=True, use_preactivation=True),
            AttentionBlock(16 * base_channels),

            DResidualBlock(16 * base_channels, 16 * base_channels, downsample=False, use_preactivation=True),
            AttentionBlock(16 * base_channels),

            ReLU(),
        ]
        self._proj_o = SpectralNormalization(Dense(1, kernel_initializer=Orthogonal()))
        x = Input(shape=(128, 128, 3), name="image")
        y = Input(shape=(), dtype="int32", name="class_label")
        self.model = Model([x, y], self.forward(x, y), name="Discriminator")
        self.optimizer = Adam(learning_rate=4e-4, beta_1=0.0, beta_2=0.999, epsilon=1e-6)

    def forward(self, x, y=None):
        h = x
        for d_block in self._d_blocks:
            h = d_block(h)
        # print(f"h: {h.shape}") # h: (5, 4, 4, 1536)
        h = ops.sum(h, axis=[1, 2])
        # print(f"h: {h.shape}") # h: (5, 1536)
        # Class-unconditional output
        uncond_out = self._proj_o(h)
        if y is None:
            return uncond_out

        # Class-conditional output
        # SpectralNormalization casts its output to the type of its input. With integer labels, the embedding values, which are
        # small fractions, would all become 0 and the class would have no effect. So the labels go in as float; Embedding casts them back to int.
        cond_out = ops.sum(self.shared_emb(ops.cast(y, "float32")) * h, axis=-1, keepdims=True)
        return uncond_out + cond_out
    
class BigGAN():
    """
    [Large Scale GAN Training for High Fidelity Natural Image Synthesis](https://arxiv.org/abs/1809.11096) (Brock et al. 2019). 
    BigGAN performs a conditional generation task, so unlike StyleGAN, it conditions on a certain class to generate results. 
    BigGAN is based mainly on empirical results and shows extremely good results when trained on ImageNet and its 1000 classes.

    The authors propose several changes that improve state-of-the-art Inception Score (IS) and Frechet Inception Distance (FID), including:
    - **Increasing batch size by a factor of 8**, which improves IS by 46% and improves FID by 35%, but also induces complete mode collapse in training.
    - **Increasing the number of convolutional channels by 1.5x**, which improves IS by 21% and FID by 23%.
    - **Using shared class-conditional embeddings $c$ in BatchNorm layers**, which reduces the number of parameters and increases IS by 2% and FID by 4%.
    - **Adding skip connections from latent noise $z$** by concatenating chunks of $z$ to $c$. This improves IS by 1% and FID by 5%.

    The weights of both networks take about 630 MB. The attention block does it: it compares every pixel with a 2x2-pooled copy of the image, and the generator's last block does that at 128x128:

    Pixels                                  128 x 128 = 16,384
    Pixels after pooling                    64 x 64 = 4,096
    Attention scores per image              16,384 x 4,096 = 67 million
    Memory for 5 images, 4 bytes per score  1.34 GB
    """
    _generator:Generator = None
    _discriminator:Discriminator = None
    _classes:int = None
    _z_dim:int = None
    def __init__(self, base_channels, z_dim, n_classes, shared_dim):
        self._classes = n_classes
        self._z_dim = z_dim
        self._generator = Generator(base_channels=base_channels, bottom_width=4, z_dim=z_dim, shared_dim=shared_dim, n_classes=n_classes)
        self._discriminator = Discriminator(base_channels=base_channels, n_classes=n_classes)
        # The weights start orthogonal: every Conv2D, Dense and Embedding layer is created with the Orthogonal() initializer.
        # The Adam optimizers are created in Generator and Discriminator. They aren't used yet: this module doesn't train.
        for model in (self._generator.model, self._discriminator.model):
            model.summary()
            plot_model(model, to_file=f"output/BigGAN_{model.name}.png", show_shapes=True, show_dtype=True, show_layer_names=True, rankdir="TB", expand_nested=True, show_layer_activations=True)

    def SampleForwardPass(self):
        batch_size = self._classes
        z = keras.random.normal((batch_size, self._z_dim))        # Generate random noise (z)
        y = ops.arange(self._classes, dtype="int32")              # Generate a batch of labels (y), one for each class
        y_emb = self._generator.shared_emb(y)                     # Retrieve class embeddings (y_emb) from generator
        #print(f"z: {z.shape}, y: {y.shape}, y_emb: {y_emb.shape}") # z: (5, 120), y: (5,), y_emb: (5, 128)
        #print(f"y: {y}, y_emb: {y_emb}")
        # training=True, as in the notebook: batch normalization and spectral normalization only take full effect in training mode
        x_gen = self._generator.model([z, y_emb], training=True)  # Generate fake images from z and y_emb
        # A score is the discriminator's opinion on "is this a real image of this class?". It adds up two parts: how real the image looks in general, and how well it fits the class label.
        # It isn't a probability. It can be any number, positive or negative.
        # In a trained BigGAN, higher means "more likely real". Training pushes the scores of real images above 1 and those of fake images below -1.
        score = self._discriminator.model([x_gen, y], training=True) # Score each fake image: how real it looks for its class label y. Higher = more real        
        # x_gen: (5, 128, 128, 3), score: (5, 1)
        print(f"x_gen: {x_gen.shape}, score: {score.shape} {score}")

if __name__ == "__main__":
    # Initialize models
    base_channels = 96
    z_dim = 120
    n_classes = 5   # 5 classes is used instead of the original 1000, for efficiency
    shared_dim = 128
    UseCPU() # It will OOM due to the size of BigGAN if using GPU.
    orthogonal_regularization_test()
    biggan = BigGAN(base_channels, z_dim, n_classes, shared_dim)
    biggan.SampleForwardPass()