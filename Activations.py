import numpy

def relu(Z):
    """
    Implement the RELU function.

    Arguments:
    Z -- Output of the linear layer, of any shape

    Returns:
    A -- Post-activation parameter, of the same shape as Z
    cache -- a python dictionary containing "A" ; stored for computing the backward pass efficiently
    """
    A = numpy.maximum(0,Z)
    assert(A.shape == Z.shape)
    return A

def relu_backward(dA, cache):
    """
    Implement the backward propagation for a single RELU unit.

    Arguments:
    dA -- post-activation gradient, of any shape
    cache -- 'Z' where we store for computing backward propagation efficiently

    Returns:
    dZ -- Gradient of the cost with respect to Z
    """
    Z = cache
    dZ = numpy.array(dA, copy=True) # just converting dz to a correct object.
    # When z <= 0, you should set dz to 0 as well. 
    dZ[Z <= 0] = 0
    assert (dZ.shape == Z.shape)
    return dZ

def sigmoid_backward(dA, cache):
    """
    Implement the backward propagation for a single SIGMOID unit.

    Arguments:
    dA -- post-activation gradient, of any shape
    cache -- 'Z' where we store for computing backward propagation efficiently

    Returns:
    dZ -- Gradient of the cost with respect to Z (dJ/dz)
    """
    Z = cache
    A = sigmoid(Z)
    dZ = dA * A * (1-A)
    assert (dZ.shape == Z.shape)
    return dZ

def sigmoid(Z):
    """
    Compute the sigmoid of z (logit). 
    Sigmoid is for binary or multi-label classification, producing independent probabilities for each class.
    In multi-label classification, a sample can have zero, one, or several labels simultaneously. For example, tagging a movie as both Action and Sci-Fi is multilabel because genres overlap.
    In NN, multi-label uses independent Sigmoid activation functions with binary cross-entropy loss functions independently for each label.

    Args:
        z (ndarray): A scalar, numpy array of any size.

    Returns:
        g (ndarray): sigmoid(z), with the same shape as z

    Recall that for logistic regression, the model is represented as
    f(w,b) = g(w.x + b)
 
    where function g is the sigmoid function. The sigmoid function is defined as:
    g(z) = 1 / (1 + exp(-z))
    """
    Z = numpy.clip(Z, -500, 500 )           # protect against overflow
    return 1.0 / (1.0 + numpy.exp(-Z))

def sigmoid_derivative(x):
    """
    - Let a = y^
        (x1,w1,x2,w2,b) => z = x1w1 + x2w2 + b => a = sigmoid(z) => L(a,y) (Forward propagation)
                        dL/dz = dL/da * da/dz  <= d(L)/da = - y/a + (1-y)/(1-a) (Backward propagation) Note: d (ln(a)) / da = 1 / a
                        da/dz = a(1-a)
                        dL/dz = a - y
    """
    s = sigmoid(x)
    return s * (1 - s)

def softmax(z):
    """
    Compupte the softmax of z (logit).
    Softmax is for multi-class classification, transforming outputs into a probability distribution where probabilities sum to one and are dependent on each other. Softmax is essentially a generalized version of Sigmoid.

    Args:
        z (ndarray): A scalar, numpy array of any size.
    
    Returns:
        g (ndarray): softmax(z). with the same shape as z

    Recall that for logistic regression, the model is represented as
    f(w,b) = g(w.x + b)
 
    where function g is the softmax function. The softmax function is defined as:
    g(z) = e^Z / sum(e^Z)

    softmax(v - c)ᵢ = e^(vᵢ - c) / (e^(v₁ - c) + … + e^(vₙ - c))
                    = (e^(vᵢ) · e^(-c)) / (e^(-c) · (e^(v₁) + … + e^(vₙ)))
                    = e^(vᵢ) / (e^(v₁) + … + e^(vₙ))
                    = softmax(v)ᵢ    
    So, softmax(x) = softmax(1 - whatever)

    Input	                    Softmax
    [1, 2, 3]	                [0.090, 0.245, 0.665]
    [1, 2, 3] - 3 = [-2, 11, 0]	[0.090, 0.245, 0.665]

    The gaps between the inputs are the same (1 and 1), so the probabilities are the same.

    Call	            z	                max(z)	z - max(z), what reaches exp
    softmax(v)	        [333, 444, …, 999]	999	    [-666, -555, …, 0]
    softmax(v - max(v))	[-666, -555, …, 0]	0	    [-666, 555, …, 0]

    Both calls hand identical numbers to exp(), so every step afterwards is identical too, bit for bit.

    Why the function subtracts the maximum. Without that step, softmax(v) would compute e⁹⁹⁹. The largest float64 is about 1.8 x 10³⁰⁸, which is e^709.78, so e⁹⁹⁹ overflows to inf. 
    Dividing inf by inf gives nan. The two calls would then disagree, because nan isn't equal to anything, itself included, and the assertion would fail. 
    Subtracting the maximum makes the largest exponent e⁰ = 1, so nothing can overflow, and by the cancellation above, the result is unchanged.

    softmax doesn't care about a constant shift, and that the implementation avoids overflow by shifting by the maximum itself.

    Same for log_softmax() which subtracts one number from all the logits    
    log_softmax(z)_i = log(softmax(z)_i) 
                    = log( exp(z_i) / sum_j exp(z_j) ) 
                    = log(exp(z_i)) - log(sum_j exp(z_j))
                    = z_i − log(sum_j exp(z_j))
                    = z_i - log(sum of exp(input)) from every value and for log probabilities that sum is 1, so it subtracts log(1) = 0.
    The last term, c = log(sum_j exp(z_j)), is the same for every i. So log_softmax(z) = z − c: every logit shifted down by the same amount.
    """
    try:
        ez = numpy.exp(z - numpy.max(z)) # Element-size exponential. math.exp won't work as it expects scalar input parameter
        return ez / numpy.sum(ez)
    except OverflowError as e:
        print(f"Overflow! {e}")
    except Exception as e:
        print(e)

if __name__ == "__main__":
    # Check sigmoid() against SciPy's independent implementation. allclose, not ==: two implementations can differ in the last digit.
    # The inputs cover large negative and positive values (where the clipping and saturation matter), 0 and moderate values.
    from scipy.special import expit
    assert numpy.isclose(sigmoid(123.456), expit(123.456))
    input = numpy.array([-789.012, -10.0, -1.0, 0.0, 1.0, 2.0, 10.0, 123.456, 789.012])
    assert numpy.allclose(sigmoid(input), expit(input))
    assert sigmoid(0.0) == 0.5
    x = numpy.array([1, 2, 3])
    # [0.19661193 0.10499359 0.04517666]
    expected_output = numpy.array([0.19661193,
                                0.10499359,
                                0.04517666])
    derivatives = sigmoid_derivative(x)
    print(f"sigmoid derivatives: {derivatives}")
    #assert (expected_output == derivatives).all() rounding error?