import os, numpy, pandas as pd
os.environ.setdefault("KERAS_BACKEND", "jax")
from pathlib import Path
from utils.FileUtil import Download, Unzip, Rename
from utils.GPU import InitializeGPU
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from keras import ops
from keras.regularizers import l2
from keras.layers import Dense, Embedding, Conv1D, GlobalMaxPool1D, Input, BatchNormalization, SpatialDropout1D
from keras.losses import BinaryCrossentropy
from keras.optimizers import Adam
from sklearn.metrics import accuracy_score
import keras.models as models
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TextTokenizer import TextTokenizer
from utils.TrainingUtils import CreateCircuitBreakerCallback

"""
(1) Using word embeddings:
O(c) -> E -> e(c) = E @ O(c) -> Average(e(w)) -> softmax (1 - 5) -> y^
- Drawback: Ignore word ordering in the sentence.

(2) RNN:
O(c) -> E -> e(c) = E @ O(c) -> One-to-many RNN -> softmax (1 - 5) -> y^
"""
def BagOfWords():
    """
    Text sentence vectorization
    Each unique word will be assigned a unique index which is used to identify the words during training.
    Each sentence is converted into a list of numbers using the indices mapped in the vocabulary. This produces a feature vector for each sentence, a numerical representation of a sentence.
    Example:
    Vocabulary: {'John': 0, 'likes': 5, 'ice': 4, 'cream': 2, 'hates': 3, 'chocolate': 1}
    vector for 'John likes ice cream': [1,0,1,0,1,1] <- '1' indicates presence of the word; '0' indicates absence of the word in the array index which maps to the Vocabulary above
    vector for 'John hates chocolate': [1,1,0,1,0,0] <- '1' indicates presence of the word; '0' indicates absence of the word in the array index which maps to the Vocabulary above
    Problems with sparse matrix: If the vocabulary is huge, there is storage and memory waste since more of the sentences won't use most of the vocabulary and every sentence / vector produce has to have the length of the vocabulary
    Logistic regression can be used to simpkify / solve this sparse matrix issue.
    CountVectorizer creates a vector which has the size of the vocabulary
    """
    print(f"=== {BagOfWords.__name__} ===")
    sentences = ['John likes ice cream', 'John hates chocolate']
    # https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html
    vectorizer = CountVectorizer(min_df=1, lowercase=False) # Convert all to lowercase before tokenizing
    vectorizer.fit(sentences)
    print(f"Vocabulary: {vectorizer.vocabulary_}")
    data = vectorizer.transform(sentences).toarray() # This produces a sparse matrix
    print(f"\ndata ({id(data)}), ndim: {data.ndim}, size: {data.size}, shape: {data.shape}")
    print(data)

def OneHotEncoding():
    """
    Word vectorization.
    The labels of the words maps to the index of the vector.
    Vocabulary: {"London": 1, "Berlin": 0, "New York": 2}
    Each vector has the same length as the voacbulary (unique wordss). A '1' maps to the label of the word.
    vector for "London": [0, 1, 0]
    vector for "Berlin": [1, 0, 0]
    vector for "New York": [0, 0, 1]
    Tokenizer creates a vector which has the size of the input text/sentence.
    """
    print(f"\n=== {OneHotEncoding.__name__} ===")
    cities = numpy.array(['London', 'Berlin', 'Berlin', 'New York', 'London']) # 3 unique words.
    label_encoder = LabelEncoder()
    result = label_encoder.fit_transform(cities)
    print(f"Word labels (LabelEncoder): {result}")

    onehot_encoder = OneHotEncoder(sparse_output=False) # Turn categories (non-numerical) into numbers
    cities1 = cities.reshape((-1,1))
    result = onehot_encoder.fit_transform(cities1)
    print(f"Word labels (OneHotEncoder): {result}")

def CustomEmbeddingLayer(url:str, path:str, epochs:int):
    print(f"\n=== {CustomEmbeddingLayer.__name__} ===")
    Download(url, Path(path))
    Unzip(Path(path), "/tmp")
    Rename(Path("/tmp/sentiment labelled sentences"), "/tmp/sentiment_data")
    filepath_dict = {
        'yelp': '/tmp/sentiment_data/yelp_labelled.txt',
        'amazon': '/tmp/sentiment_data/amazon_cells_labelled.txt',
        'imdb': '/tmp/sentiment_data/imdb_labelled.txt'
    }
    dataframes = []
    columns = ["sentence", "label"]
    for source, path in filepath_dict.items():
        df = pd.read_csv(path, names=columns, sep="\t")
        df["source"] = source
        dataframes.append(df)
    # Combine data from all sources into a single DF
    data = pd.concat(dataframes).reset_index(drop=True)
    print(f"\ndata ({id(data)}), ndim: {data.ndim}, size: {data.size}, shape: {data.shape}")
    data.info()
    #print(data.head(20))
    sentences = data["sentence"]
    labels = data["label"]
    print(f"\nsentences ({id(sentences)}), ndim: {sentences.ndim}, size: {sentences.size}, shape: {sentences.shape}")
    # Get 70% of the dataset as the training set. Put the remaining 30% in temporary variables: x_ and y_.
    sentences_train, x_, y_train, y_ = train_test_split(sentences, labels, test_size=0.30, random_state=5678)

    # Split the 30% subset above into two: one half for cross validation and the other for the test set
    sentences_val, sentences_test, y_val, y_test = train_test_split(x_, y_, test_size=0.50, random_state=5678)

    tokenizer = TextTokenizer(max_tokens=5000) # Assign an integer value to the 4998 most frequently used words; the rarer ones become [UNK]
    tokenizer.BuildVocabulary(sentences_train) # From the training sentences only
    # Create a vector for each sentence in the datasets. Since the sentences have different lengths, they are padded with zeroes (at the end) to make axis-1 of the shape uniform
    x_train = tokenizer.Encode(sentences_train, 512)
    x_val = tokenizer.Encode(sentences_val, 512)
    x_test = tokenizer.Encode(sentences_test, 512)
    # x_train is in the order of sentences_train: its i-th row belongs to the i-th sentence, whose DataFrame index (after the shuffled split) is indices[i]
    indices = sentences_train.index.tolist()
    for i in range(10):
        print(f"sentences_train[{indices[i]}]: {sentences_train[indices[i]]}")
        print(f"xtrain[{i}]         : {x_train[i][x_train[i] != 0]}") # without the padding
    # Add a custom embedding layer
    model = models.Sequential([
        Embedding(
            input_dim=tokenizer.VocabularySize, 
            output_dim=100, 
        ),
        # The CNN memorised the training sentences within 4 epochs (training accuracy 1.0). During training, SpatialDropout1D(0.3) zeroes 30% of the
        # embedding dimensions, the same ones at every position of a sentence, so the convolution can't rely on any single dimension. Plain Dropout
        # would zero values independently per position, and the neighbouring positions would still carry much of the same information.
        # It is only active in training: predict() and evaluate() use all the dimensions.
        SpatialDropout1D(0.3),
        # Low accuracy and high loss. Add a global pooling layer after the embedding layer in the model in order to
        # consider the order of the values in the vectors. Inside the pooling layer, the max values in each dimension
        # will be selected. There are also average pooling  The max pooling layer will highlight large values.
        # L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
        # L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
        #                           Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
        #                           Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
        # L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
        #                           Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
        #                           Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
        Conv1D(128, 5, activation='relu'),
        BatchNormalization(),
        GlobalMaxPool1D(),
        #Flatten(), # transforms the shape of the data from a n-dimensional array to a one-dimensional array.
        Dense(10, activation='relu', name="L1", kernel_regularizer=l2(0.01)), # Decrease to fix high bias; Increase to fix high variance. Densely connected, or fully connected
        Dense(1, activation='linear', name="L2") # Just compute z. Puts both the activation function g(z) and cross entropy loss into the specification of the loss function below. This gives less roundoff error.
    ]) 
    """
    In TensorFlow Keras, the from_logits argument in cross-entropy loss functions determines how the input predictions are interpreted. When from_logits=True, the loss function expects raw, unscaled output values (logits) from the model's last layer. 
    These logits are then internally converted into probabilities using the sigmoid or softmax function before calculating the cross-entropy loss. Conversely, when from_logits=False, the loss function assumes that the input predictions are already probabilities, typically obtained by applying a sigmoid or softmax activation function in the model's output layer.
    Using from_logits=True can offer numerical stability and potentially improve training, as it avoids the repeated application of the sigmoid or softmax function, which can lead to precision errors. 
    It is crucial to match the from_logits setting with the model's output activation to ensure correct loss calculation and effective training.
    More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
    In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
    """
    model.compile(optimizer=Adam(0.001), # 0.001, Adam's default: 0.01 made the training and validation losses jump from epoch to epoch. Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
                loss=BinaryCrossentropy(from_logits=True), # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to sigmoid activation which is typically used for binary classification
                metrics=['accuracy'])
    # Epochs and batches
    # In the fit statement above, the number of epochs was set to 10. This specifies that the entire data set should be applied during training 10 times. During training, you see output describing the progress of training that looks like this:
    # Epoch 1/10
    # 6250/6250 [==============================] - 6s 910us/step - loss: 0.1782
    # The first line, Epoch 1/10, describes which epoch the model is currently running. For efficiency, the training data set is broken into 'batches'. The default size of a batch in Tensorflow is 32. 
    # So, for example, if there are 200000 examples in our data set, there will be 6250 batches. The notation on the 2nd line 6250/6250 [==== is describing which batch has been executed.
    # Or, epochs = how many steps of a learning algorithm like gradient descent to run
    history = model.fit(
        x_train, 
        y_train, 
        epochs=epochs,
        shuffle=True, # shuffle: Boolean, whether to shuffle the training data before each epoch. This argument is ignored when x is a generator or a tf.data.Dataset.
        validation_freq=1,
        validation_data=(x_val, y_val),
        # Stop when the validation loss hasn't improved for 10 epochs, and keep the weights of the epoch with the lowest validation loss: epochs is an upper limit
        callbacks=[CreateCircuitBreakerCallback(monitor="val_loss", mode="min", patience=10)]
    )
    # Predict using linear activation with from_logits=True
    # This produces linear regression output (z). NOT g(z).
    logits = model.predict(x_test)
    f_x = ops.sigmoid(logits) # g(z)
    print("Model Summary:") # This has to be done AFTER fit as there is no explicit Input layer added
    model.summary()
    train_loss, train_accuracy = model.evaluate(x_train, y_train, verbose=2)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f'Training accuracy: {train_accuracy:.4f}, loss: {train_loss:.4f}')
    print(f'Testing accuracy: {test_accuracy:.4f}, loss: {test_loss:.4f}')
    PlotModelHistory("CNN", history, to_file="output/SentimentAnalysis_CNN_history.png")
    """
    Training a real-world embedded layer takes a lot more time and attention. Better use pre-trained word embedding
    Some popular pretrained embeddings include Word2Vec from Google and GloVe from the NLP team at Standord Uni.
    """

def SentimentAnalysis(url:str, path:str, epochs:int):
    """
    Each unique word will be assigned a unique index which is used to identify the words during training.
    Each sentence is converted into a list of numbers using the indices mapped in the vocabulary. This produces a feature vector for each sentence, a numerical representation of a sentence.
    """
    print(f"\n=== {SentimentAnalysis.__name__} ===")
    Download(url, Path(path))
    Unzip(Path(path), "/tmp")
    Rename(Path("/tmp/sentiment labelled sentences"), "/tmp/sentiment_data")
    filepath_dict = {
        'yelp': '/tmp/sentiment_data/yelp_labelled.txt',
        'amazon': '/tmp/sentiment_data/amazon_cells_labelled.txt',
        'imdb': '/tmp/sentiment_data/imdb_labelled.txt'
    }
    dataframes = []
    columns = ["sentence", "label"]
    for source, path in filepath_dict.items():
        df = pd.read_csv(path, names=columns, sep="\t")
        df["source"] = source
        dataframes.append(df)
    # Combine data from all sources into a single DF
    data = pd.concat(dataframes).reset_index(drop=True)
    print(f"data ({id(data)}), ndim: {data.ndim}, size: {data.size}, shape: {data.shape}")
    data.info()
    print(data)
    sentences = data["sentence"]
    labels = data["label"]
    # Get 70% of the dataset as the training set. Put the remaining 30% in temporary variables: x_ and y_.
    sentences_train, x_, y_train, y_ = train_test_split(sentences, labels, test_size=0.30, random_state=5678)

    # Split the 30% subset above into two: one half for cross validation and the other for the test set
    sentences_val, sentences_test, y_val, y_test = train_test_split(x_, y_, test_size=0.50, random_state=5678)

    vectorizer = CountVectorizer()
    vectorizer.fit(sentences_train) # The vocabulary from the training sentences only
    x_train = vectorizer.transform(sentences_train).toarray()
    x_val = vectorizer.transform(sentences_val).toarray()
    x_test = vectorizer.transform(sentences_test).toarray()
    # Define the model hyperparameters
    params = {
        "solver": "lbfgs",
        "max_iter": 1000,
        #"multinomial": "auto",
        "random_state": 8888,
    }
    classifier = LogisticRegression(**params)
    classifier.fit(x_train, y_train)
    score = classifier.score(x_test, y_test)
    # Predict on the test set
    y_pred = classifier.predict(x_test)
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"LogisticRegression: {len(sentences)} sentences, train shape: {x_train.shape}, score: {score}, accuracy: {accuracy}")
    # L1 and L2 regularization are techniques used in machine learning to prevent overfitting by adding a penalty to the model's loss function based on the size of its weights.
    # L1 Regularization (Lasso): Penalizes the absolute values of the weights. This can lead to sparsity, driving some weights to exactly zero, effectively performing feature selection by "turning off" less important features or nodes in the network.
    #                           Useful when there are many features and some might be irrelevant, as it can effectively perform feature selection.
    #                           Example: You have a high-dimensional dataset with many irrelevant features and want a sparse, interpretable model that performs feature selection (e.g., text classification with thousands of words).
    # L2 Regularization (Ridge): Penalizes the squared values of the weights. This shrinks the weights but generally doesn't force them to zero. This helps to prevent individual weights from becoming excessively large and dominating the model.
    #                           Generally preferred in deep learning for its ability to smoothly reduce weight magnitudes and improve model generalization without completely removing features.
    #                           Used when you have multicollinearity (correlated features) or want all features to contribute in a stable, balanced way to improve overall prediction accuracy.
    model = models.Sequential([
        Input(shape=(x_train.shape[1],)),  # Specify the input shape. https://keras.io/guides/sequential_model/#specifying-the-input-shape-in-advance
        Dense(10, activation='relu', name="L1", kernel_regularizer=l2(0.01)), # Decrease to fix high bias; Increase to fix high variance.
        Dense(1, activation='linear', name="L2")]) # Just compute z. Puts both the activation function g(z) and cross entropy loss into the specification of the loss function below. This gives less roundoff error.
    print("Model Summary:")
    model.summary()
    """
    In TensorFlow Keras, the from_logits argument in cross-entropy loss functions determines how the input predictions are interpreted. When from_logits=True, the loss function expects raw, unscaled output values (logits) from the model's last layer. 
    These logits are then internally converted into probabilities using the sigmoid or softmax function before calculating the cross-entropy loss. Conversely, when from_logits=False, the loss function assumes that the input predictions are already probabilities, typically obtained by applying a sigmoid or softmax activation function in the model's output layer.
    Using from_logits=True can offer numerical stability and potentially improve training, as it avoids the repeated application of the sigmoid or softmax function, which can lead to precision errors. 
    It is crucial to match the from_logits setting with the model's output activation to ensure correct loss calculation and effective training.
    More stable and accurate results can be obtained if the sigmoid/softmax and loss are combined during training.
    In the preferred organization the final layer has a linear activation. For historical reasons, the outputs in this form are referred to as *logits*. The loss function has an additional argument: `from_logits = True`. This informs the loss function that the sigmoid/softmax operation should be included in the loss calculation. This allows for an optimized implementation.
    """
    model.compile(optimizer=Adam(0.001), # 0.001, Adam's default: 0.01 made the training and validation losses jump from epoch to epoch. Intelligent gradient descent which automatically adjusts the learning rate (alpha) depending on the direction of the gradient descent.
                loss=BinaryCrossentropy(from_logits=True), # Logistic Loss: -ylog(f(X)) - (1 - y)log(1 - f(X)) Defaults to sigmoid activation which is typically used for binary classification
                metrics=['accuracy'])
    # Epochs and batches
    # In the fit statement above, the number of epochs was set to 10. This specifies that the entire data set should be applied during training 10 times. During training, you see output describing the progress of training that looks like this:
    # Epoch 1/10
    # 6250/6250 [==============================] - 6s 910us/step - loss: 0.1782
    # The first line, Epoch 1/10, describes which epoch the model is currently running. For efficiency, the training data set is broken into 'batches'. The default size of a batch in Tensorflow is 32. 
    # So, for example, if there are 200000 examples in our data set, there will be 6250 batches. The notation on the 2nd line 6250/6250 [==== is describing which batch has been executed.
    # Or, epochs = how many steps of a learning algorithm like gradient descent to run
    history = model.fit(
        x_train, 
        y_train, 
        epochs=epochs,
        validation_freq=1,
        validation_data=(x_val, y_val),
        # Stop when the validation loss hasn't improved for 10 epochs, and keep the weights of the epoch with the lowest validation loss: epochs is an upper limit
        callbacks=[CreateCircuitBreakerCallback(monitor="val_loss", mode="min", patience=10)]
    )
    # Predict using linear activation with from_logits=True
    # This produces linear regression output (z). NOT g(z).
    logits = model.predict(x_test)
    f_x = ops.sigmoid(logits)
    train_loss, train_accuracy = model.evaluate(x_train, y_train, verbose=2)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=2)
    print(f'Training accuracy: {train_accuracy:.4f}, loss: {train_loss:.4f}')
    print(f'Testing accuracy: {test_accuracy:.4f}, loss: {test_loss:.4f}')
    PlotModelHistory("CountVectorizer", history, to_file="output/SentimentAnalysis_CountVectorizer_history.png")

if __name__ == "__main__":
    InitializeGPU()
    BagOfWords()
    OneHotEncoding()
    SentimentAnalysis("https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip", "/tmp/sentiment_data.zip", 100)
    CustomEmbeddingLayer("https://archive.ics.uci.edu/ml/machine-learning-databases/00331/sentiment%20labelled%20sentences.zip", "/tmp/sentiment_data.zip", 100)
