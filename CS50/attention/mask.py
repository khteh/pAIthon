import numpy, os, sys
from pathlib import Path
os.environ.setdefault("KERAS_BACKEND", "jax")
import keras_hub
from huggingface_hub import hf_hub_download
from keras import ops
from keras.layers import Dense, LayerNormalization
from keras.models import Model
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open
from transformers import AutoTokenizer
from utils.GPU import InitializeGPU
"""
$ uv run python -m CS50.attention.mask
$ uv run check50 --local ai50/projects/2024/x/attention

https://www.cloudskillsboost.google/course_templates/538
Bidirectional Encoder Representations from Transformers (BERT)
BERT is a transformer model that was developed by Google in 2018
It is an Encoder-only model
It is used to solve many natural language processing tasks, such as question answering, text classification, and natural language inference.
Today, BERT powers Google Search.

Overview:
(1) Trained in 2 variations (see the following)
(2) Able to handle long input context
(3) Trained on entire Wikipedia and BookCorpus
(4) Trained for 1 million steps
(5) Targete at multi-task objective
(6) Trained on TPU
(7) Works on both token- and sentence-level tasks
(8) Fined tuned for many different tasks

Trained on 2 different tasks:
(1) Masked Language Modeling (MLM)
    - Mask out k% of input words, and then predict the masked words.
    - Recommendation use k = 15%
    - Too little masking => Too expansive to train
    - Too much masking => Not enough context
(2) Next sentence Prediction (NSP)
    - Binary classification task
    - Learn the relationships between sentences and predict the next sentence given the previous one.

output/Attention/:
Take one row: that's the word that is looking. The bright cells in that row are the words it looks at. White means a lot of attention, black almost none.
Each row's scores should add up to 1.
Signs of a mistake:
1. All diagrams look the same, or like random noise: the pretrained weights weren't loaded.
2. Everything is black or everything is white: the scores or the colours are wrong.
3. A row has no light at all: each row's scores should add up to 1. In the 36 diagrams I checked, they add up to between 0.96 and 1.00. The small loss comes from rounding down to whole grey levels.
"""
# Pre-trained masked language model
MODEL = "google-bert/bert-base-uncased"

# Number of predictions to generate
K = 3

# Constants for generating attention diagrams
FONT = ImageFont.truetype("CS50/attention/assets/fonts/OpenSans-Regular.ttf", 28)
GRID_SIZE = 40
PIXELS_PER_WORD = 200
OUTPUT = Path("output/Attention") # One diagram for each head of each layer: 12 x 12 = 144

def main():
    text = input("Text: ")

    # Tokenize input
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    inputs = tokenizer(text, return_tensors="np")
    mask_token_index = get_mask_token_index(tokenizer.mask_token_id, inputs)
    if mask_token_index is None:
        sys.exit(f"Error! Input must include mask token {tokenizer.mask_token}!")

    # Use model to process input
    logits, attentions = run_model(inputs)

    # Generate predictions
    mask_token_logits = logits[0, mask_token_index]
    top_tokens = numpy.argsort(-mask_token_logits)[:K]
    for token in top_tokens:
        print(text.replace(tokenizer.mask_token, tokenizer.decode([token])))

    # Visualize attentions
    visualize_attentions(inputs.tokens(), attentions)

def run_model(inputs):
    """
    Run BERT on the tokenized text. Return two outputs:
    - the logits: a score for every word of the vocabulary, at every position. Shape (1, #tokens, vocabulary)
    - the attention scores: a list with one array for each layer. Shape (1, #heads, #tokens, #tokens)
    """
    backbone = keras_hub.models.BertBackbone.from_preset(f"hf://{MODEL}")

    # The backbone doesn't return its attention scores, so run its layers one by one, and ask each for them
    embeddings = Model(backbone.input, backbone.get_layer("embeddings_dropout").output)
    x = embeddings({"token_ids": inputs.input_ids, "segment_ids": inputs.token_type_ids, "padding_mask": inputs.attention_mask})
    attentions = []
    for layer in backbone.transformer_layers:
        x, scores = layer(x, padding_mask=inputs.attention_mask, return_attention_scores=True)
        attentions.append(ops.convert_to_numpy(scores))

    # The layers that predict the masked word. KerasHub only loads the backbone's pretrained weights, not those of these layers:
    # they would stay random, and so would the predictions. So load them here, from the same file.
    dense = Dense(backbone.hidden_dim, activation="gelu")
    norm = LayerNormalization(epsilon=1e-12)
    output = Dense(backbone.vocabulary_size)
    for layer in (dense, norm, output):
        layer.build(x.shape) # Creates the weights. The input always has the size of hidden_dim
    with safe_open(hf_hub_download(MODEL, "model.safetensors"), framework="numpy") as weights:
        # .T: Hugging Face stores the weights of a dense layer as (outputs, inputs), Keras as (inputs, outputs)
        dense.set_weights([weights.get_tensor("cls.predictions.transform.dense.weight").T, weights.get_tensor("cls.predictions.transform.dense.bias")])
        norm.set_weights([weights.get_tensor("cls.predictions.transform.LayerNorm.gamma"), weights.get_tensor("cls.predictions.transform.LayerNorm.beta")])
        # BERT uses the same table to turn words into vectors and vectors back into words
        output.set_weights([weights.get_tensor("bert.embeddings.word_embeddings.weight").T, weights.get_tensor("cls.predictions.bias")])
    return ops.convert_to_numpy(output(norm(dense(x)))), attentions

def get_mask_token_index(mask_token_id, inputs):
    """
    Return the index of the token with the specified `mask_token_id`, or
    `None` if not present in the `inputs`.

    inputs: {'input_ids': array([[ 101, 2059, 1045, 3856, 2039, 1037,  103, 2013, 1996, 2795, 1012, 102]]),
             'token_type_ids': array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]),
             'attention_mask': array([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])}
    """
    #print(f"mask_token_id: {mask_token_id}, input ids: {inputs.input_ids}")
    for ids in inputs.input_ids:
        index = 0
        for id in ids:
            if id == mask_token_id:
                return index
            index += 1
    return None

def get_color_for_attention_score(attention_score):
    """
    Return a tuple of three integers representing a shade of gray for the
    given `attention_score`. Each value should be in the range [0, 255].
    """
    return (int(attention_score * 255),int(attention_score * 255),int(attention_score * 255))

def visualize_attentions(tokens, attentions):
    """
    Produce a graphical representation of self-attention scores.

    For each attention layer, one diagram should be generated for each
    attention head in the layer. Each diagram should include the list of
    `tokens` in the sentence. The filename for each diagram should
    include both the layer number (starting count from 1) and head number
    (starting count from 1).

    To index into the attentions value to get a specific attention head’s values, you can do so as attentions[i][j][k], where i is the index of the attention layer, j is the index of the beam number (always 0 in our case), and k is the index of the attention head in the layer.    
attentions: [ # 12 arrays with the shape (1, 12, 11, 11)
array([[[[3.62220705e-02, 5.82316928e-02, 2.76106466e-02, ...,
          8.89380723e-02, 2.87756119e-02, 1.85958862e-01],
         [1.29470080e-01, 6.55574948e-02, 9.98986438e-02, ...,
          5.04852198e-02, 8.23077187e-02, 8.15437585e-02],
         [1.40034065e-01, 4.85403873e-02, 1.57218903e-01, ...,
          3.91530320e-02, 1.33768111e-01, 7.21059516e-02],
         ...,
         [6.40155673e-02, 6.72601163e-02, 1.01721503e-01, ...,
          1.10172629e-01, 5.50704226e-02, 6.41582012e-02],
         [2.92556342e-02, 7.52940550e-02, 1.43501610e-01, ...,
          6.31291494e-02, 1.09347329e-01, 1.20522656e-01],
         [8.30162391e-02, 4.55733351e-02, 7.41427764e-02, ...,
          1.00928277e-01, 6.89814761e-02, 1.28097951e-01]],
]]), ...]
    """
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(attentions)} layers, {len(attentions[0])} beams, {len(attentions[0][0])} heads")
    #print(f"attentions: {attentions}")
    for l in range(len(attentions)):
        for b in range(len(attentions[0])):
            for h in range(len(attentions[l][b])):
                generate_diagram(
                    l+1,
                    h+1,
                    tokens,
                    attentions[l][b][h]
                )

def generate_diagram(layer_number, head_number, tokens, attention_weights):
    """
    Generate a diagram representing the self-attention scores for a single
    attention head. The diagram shows one row and column for each of the
    `tokens`, and cells are shaded based on `attention_weights`, with lighter
    cells corresponding to higher attention scores.

    The diagram is saved with a filename that includes both the `layer_number`
    and `head_number`.
    """
    # Create new image
    image_size = GRID_SIZE * len(tokens) + PIXELS_PER_WORD
    img = Image.new("RGBA", (image_size, image_size), "black")
    draw = ImageDraw.Draw(img)

    # Draw each token onto the image
    for i, token in enumerate(tokens):
        # Draw token columns
        token_image = Image.new("RGBA", (image_size, image_size), (0, 0, 0, 0))
        token_draw = ImageDraw.Draw(token_image)
        token_draw.text(
            (image_size - PIXELS_PER_WORD, PIXELS_PER_WORD + i * GRID_SIZE),
            token,
            fill="white",
            font=FONT
        )
        token_image = token_image.rotate(90)
        img.paste(token_image, mask=token_image)

        # Draw token rows
        _, _, width, _ = draw.textbbox((0, 0), token, font=FONT)
        draw.text(
            (PIXELS_PER_WORD - width, PIXELS_PER_WORD + i * GRID_SIZE),
            token,
            fill="white",
            font=FONT
        )

    # Draw each word
    for i in range(len(tokens)):
        y = PIXELS_PER_WORD + i * GRID_SIZE
        for j in range(len(tokens)):
            x = PIXELS_PER_WORD + j * GRID_SIZE
            color = get_color_for_attention_score(attention_weights[i][j])
            draw.rectangle((x, y, x + GRID_SIZE, y + GRID_SIZE), fill=color)

    # Save image
    img.save(OUTPUT / f"Attention_Layer{layer_number}_Head{head_number}.png")

"""
Only executes when this file is run as a script
Does NOT execute when this file is imported as a module
__name__ stores the name of a module when it is loaded. It is set to either the string of "__main__" if it's in the top-level or the module's name if it is being imported.
"""
if __name__ == "__main__":
    InitializeGPU()
    main()
