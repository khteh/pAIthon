import keras
from keras import ops
from keras.optimizers.schedules import LearningRateSchedule

@keras.saving.register_keras_serializable(package="Transformer")
class CustomSchedule(LearningRateSchedule):
    """
    The learning rate schedule of "Attention Is All You Need": a linear warm-up for warmup_steps steps, then a decay with the inverse square root of the step:
        lr(step) = embedding_dim^-0.5 * min(step^-0.5, step * warmup_steps^-1.5)
    It peaks at step = warmup_steps, at embedding_dim^-0.5 * warmup_steps^-0.5.

    1. The constructor's signature is entirely up to the subclass.
    Keras 3's LearningRateSchedule has no __init__ of its own. It only declares three methods:

    | Method                     | In the base class           | What a subclass must do                                                     |
    |----------------------------|-----------------------------|-----------------------------------------------------------------------------|
    | __call__(self, step)       | raises NotImplementedError  | must override: return the learning rate for step                            |
    | get_config(self)           | raises NotImplementedError  | override if the model is saved: return the constructor arguments as a dict  |
    | from_config(cls, config)   | return cls(**config)        | nothing: it calls your constructor with the saved dict                      |

    (The def __init__(self, initial_learning_rate) in the base class's source is only inside its docstring example.)
    So __init__(self, embedding_dim, warmup_steps=4000) is this class's own choice. There's one rule linking it to get_config(): from_config() rebuilds the
    schedule as cls(**config), so the keys get_config() returns must match the constructor's parameter names. That's why it returns
    {"embedding_dim": ..., "warmup_steps": ...}. If you renamed a parameter, the key would have to change with it.

    2. embedding_dim is an integer, not a model.
    It's the Transformer's embedding size, the length of the vector each token is represented by. The paper calls it d_model, and every layer's input and output
    has this width (512 there). In this repo, it's embedding_dim: TextSummarizer.py defaults to _embedding_dim = 128, and passes it as CustomSchedule(embedding_dim).
    In the schedule, it scales the whole learning-rate curve by embedding_dim^-0.5. A wider model gets a smaller learning rate, since its larger weight matrices
    react more strongly to each update. For 128 that factor is 128^-0.5 ≈ 0.088, which gives a peak of 1.4e-3 at step 4,000.
    """
    def __init__(self, embedding_dim, warmup_steps=4000):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.warmup_steps = warmup_steps

    def __call__(self, step):
        step = ops.cast(step, "float32")
        arg1 = ops.rsqrt(step)
        arg2 = step * (self.warmup_steps ** -1.5)
        return ops.rsqrt(ops.cast(self.embedding_dim, "float32")) * ops.minimum(arg1, arg2)

    def get_config(self):
        # Keras 3 saves the optimizer, and with it its learning rate schedule, in model.save(): a schedule without get_config() can't be saved
        return {"embedding_dim": self.embedding_dim, "warmup_steps": self.warmup_steps}
