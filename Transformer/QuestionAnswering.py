import argparse, json, os, string, textwrap, numpy
os.environ.setdefault("KERAS_BACKEND", "jax")
import tensorflow as tf # tf.data only
# Google's SentencePiece library: reads the same models/sentencepiece.model as tensorflow_text's SentencepieceTokenizer did, and gives the same token ids.
# tensorflow_text has no wheel for Python 3.14. This one is plain Python, so it works with any backend.
import sentencepiece
from pathlib import Path
from keras.models import load_model
from keras.optimizers import Adam
from keras.utils import pad_sequences
from Transformer.NLPTransformer import NLPTransformer
from Transformer.CustomSchedule import CustomSchedule
from utils.GPU import InitializeGPU
from utils.TermColour import bcolors
from utils.TrainingMetricsPlot import PlotModelHistory
from utils.TrainingUtils import CreateCircuitBreakerCallback, CreateTensorBoardCallback
from numpy.random import Generator, PCG64DXSM
rng = Generator(PCG64DXSM())

wrapper = textwrap.TextWrapper(width=70)

class QuestionAnswering():
    """
    Transformer Question Answering, trained from scratch in two phases:
    1. Pretraining on C4 web texts (data/QuestionAnswering/c4-en-10k.jsonl): T5-style masked-span prediction, where the model learns general English.
       95% of the texts train the model, 5% are the validation set.
    2. Fine-tuning on SQuAD 2.0: "question: <Q> context: <P>" -> "answer: <A>".
       SQuAD publishes only train-v2.0.json and dev-v2.0.json; its own test set is hidden. So 5% of the train-v2.0.json articles are held out as the validation set,
       split by article so the same paragraph never appears in both, and dev-v2.0.json is the test set: evaluate() once, after training.
    Each phase stops early when its validation loss stops improving, and keeps the weights of its best epoch.
    """
    _path:str = None
    _model_path:str = None
    _encoder_maxlen: int = None
    _decoder_maxlen: int = None
    _batch_size:int = None
    _buffer_size:int = None
    _validation_fraction: float = 0.05 # share of the C4 texts and of the SQuAD training articles held out as validation sets
    # Length the C4 texts are cut to before masking, shorter than encoder_maxlen: a text of n tokens gives a target of about 0.28 n tokens (the masked 15%, their sentinels
    # and EOS), and targets are cut at decoder_maxlen. Cut to 110 tokens, 99% of the targets have at most 47 tokens, and only 0.2% exceed decoder_maxlen = 50.
    # Cut to 256 tokens, 64% of them would lose their end: the last masked spans, and the EOS that teaches the model where to stop.
    _c4_maxlen: int = 110
    # C4 pretraining data
    _json_dataset = None
    _tokenized_text = None
    _sentinels = None
    _inputs_targets_pairs = None
    _c4_dataset = None
    _c4_val_dataset = None
    # SQuAD fine-tuning data
    _train_data = None
    _train_targets = None
    _val_data = None
    _val_targets = None
    _test_data = None
    _test_targets = None
    _dataset = None
    _val_dataset = None
    _test_dataset = None

    _vocab_size: int = None
    _learning_rate: float = None
    _dropout_rate: float = None
    # Define the model parameters
    _num_layers = 2
    _embedding_dim = 128
    _fully_connected_dim = 128
    _num_heads = 2
    _positional_encoding_length = 256

    _tokenizer: sentencepiece.SentencePieceProcessor = None
    _eos = None
    _circuit_breaker = None
    _model: NLPTransformer = None
    _saved_model: bool = False
    def __init__(self, path, model_path:str, num_layers:int, embedding_dim:int, fully_connected_dim:int, num_heads:int, positional_encoding_length:int, learning_rate: float, dropout_rate:float, encoder_maxlen:int, decoder_maxlen:int, batch_size: int, buffer_size:int):
        self._path = path
        self._model_path = model_path
        # Define the model parameters
        self._num_layers = num_layers
        self._embedding_dim = embedding_dim
        self._fully_connected_dim = fully_connected_dim
        self._num_heads = num_heads
        self._positional_encoding_length = positional_encoding_length
        self._learning_rate = learning_rate
        self._dropout_rate = dropout_rate
        self._batch_size = batch_size
        self._buffer_size = buffer_size
        # Limit the size of the input and output data for being able to run it in this environment.
        self._encoder_maxlen = encoder_maxlen
        self._decoder_maxlen = decoder_maxlen
        # Special tokens: PAD, EOS = 0, 1
        self._tokenizer = sentencepiece.SentencePieceProcessor(model_file="models/sentencepiece.model")
        self._vocab_size = self._tokenizer.vocab_size()
        self._eos = self._tokenizer.piece_to_id("</s>")
        print(f"Vocabulary: {self._vocab_size}, EOS: {self._eos}")
        self._sentinels = self._get_sentinels(display=True)
        # Stop when the validation loss hasn't improved for 10 epochs, and keep the weights of the epoch with the lowest validation loss
        self._circuit_breaker = CreateCircuitBreakerCallback(monitor="val_loss", mode="min", patience=10)
        # SQuAD is needed for the test set even when a saved model is used. The C4 pretraining data is only prepared when the model trains: see TrainModel()
        self._LoadSquadDataset()
        if self._model_path and len(self._model_path) and Path(self._model_path).exists() and Path(self._model_path).is_file():
            print(f"Using saved model {self._model_path}...")
            self._saved_model = True
            self._model = load_model(self._model_path) # https://github.com/tensorflow/tensorflow/issues/102475

    def BuildModel(self):
        print(f"\n=== {self.BuildModel.__name__} ===")
        if not self._model:
            # Initialize the model
            # def __init__(self, num_layers, embedding_dim, num_heads, fully_connected_dim, input_vocab_size, target_vocab_size, max_positional_encoding_input, max_positional_encoding_target, dropout_rate=0.1, layernorm_eps=1e-6, **kwargs):
            self._model = NLPTransformer(
                self._num_layers, 
                self._embedding_dim, 
                self._num_heads, 
                self._fully_connected_dim,
                self._vocab_size, 
                self._vocab_size, 
                self._positional_encoding_length, 
                self._positional_encoding_length,
                self._dropout_rate
            )
        # A model called with a tuple can't be built from a shape (build()): one call on padding builds the weights
        self._model((numpy.zeros((1, self._encoder_maxlen), dtype="int32"), numpy.zeros((1, self._decoder_maxlen - 1), dtype="int32")))
        # summary() and plot_model() can't see inside the subclassed model ("?" shapes): Plot() prints the summary of its functional view, and plots it
        self._model.Plot(self._encoder_maxlen, self._decoder_maxlen - 1, "output/QuestionAnswering.png")

    def TrainModel(self, pretrain_epochs:int, finetune_epochs:int, retrain:bool = False):
        """
        Trains a fresh model in two phases: pretraining on C4, then fine-tuning on SQuAD. The epochs are upper limits: each phase stops early.
        Then evaluates the model on the test set (dev-v2.0.json).

        Phase	Dataset	                                        Training	                        Validation	                        Test
        1.      Pretraining	C4 (c4-en-10k.jsonl, 10,000 texts)	9,500 texts (95%)	                500 texts (5%)	                    none
        2.      Fine-tuning	SQuAD 2.0	                        420 articles of train-v2.0.json: 	22 articles of train-v2.0.json: 	all of dev-v2.0.json: 
                                                                82,229 question/answer pairs        4,592 pairs                         35 articles, 5,928 pairs
        How to read it:
        1. "5%" means different things in the two datasets. For C4, it's 5% of the texts: 500 of 10,000. For SQuAD, it's 5% of the articles (22 of 442), 
           split by article so the same paragraph is never in both training and validation. Articles have different numbers of questions, 
           so those 22 articles hold 4,592 pairs, 5.3% of the 86,821 answerable pairs.
        2. Only answerable questions are used. _ParseSquad() skips the questions SQuAD 2.0 marks as impossible, so the counts above are answerable pairs only.
        3. C4 has no test set, on purpose. Pretraining isn't the task you want measured. It only prepares the model for fine-tuning, and its validation set exists only to decide when to stop. 
           The one number that measures the result is the test loss on dev-v2.0.json, after fine-tuning.
        4. Both splits are fixed. They use numpy.random.default_rng(0), so every run trains and validates on the same texts and articles, and runs stay comparable. 
           The masking of the C4 texts is still random in each run, since it uses the unseeded rng.

        So in total: 9,500 + 500 C4 texts for pretraining, then 82,229 + 4,592 SQuAD pairs for fine-tuning, and 5,928 SQuAD pairs for the final test.        
        """
        print(f"\n=== {self.TrainModel.__name__} ===")
        if not self._saved_model or retrain:
            self._PrepareData()
            #self._learning_rate = CustomSchedule(self._embedding_dim)
            # 1. Pretraining on C4: masked-span prediction
            self._Fit(self._c4_dataset, self._c4_val_dataset, pretrain_epochs, "QuestionAnswering_C4", "Question Answering C4 Pretraining")
            # 2. Fine-tuning on SQuAD, from the pretrained weights. A new optimizer: its moment estimates from pretraining belong to a different task
            self._Fit(self._dataset, self._val_dataset, finetune_epochs, "QuestionAnswering_SQuAD", "Question Answering SQuAD Fine-tuning")
            if self._model_path:
                self._model.save(self._model_path) #https://github.com/tensorflow/tensorflow/issues/102475
                print(f"Model saved to {self._model_path}.")
        if not self._model.compiled:
            self._model.compile(loss=NLPTransformer.Loss())
        test_loss = self._model.evaluate(NLPTransformer.TrainingDataset(self._test_dataset), verbose=0)
        print(f"Test loss: {test_loss:.4f}")

    def _Fit(self, dataset, val_dataset, epochs:int, log_name:str, title:str):
        """
        One training phase: compile() with a new Adam optimizer, then fit() with early stopping on the validation loss.
        """
        print(f"\n=== {title} ===")
        optimizer = Adam(self._learning_rate, beta_1=0.9, beta_2=0.98, epsilon=1e-9)
        # The loss leaves out the padding (ignore_class=0) and takes the logits of the model (from_logits=True). See NLPTransformer.Loss()
        self._model.compile(optimizer=optimizer, loss=NLPTransformer.Loss())
        # The losses per epoch, for TensorBoard: logs/<log_name>/<date-time>. Run: tensorboard --logdir logs
        tensorboard = CreateTensorBoardCallback(log_name)
        # fit() takes ((input, target[:, :-1]), target[:, 1:]): see NLPTransformer.TrainingDataset()
        history = self._model.fit(NLPTransformer.TrainingDataset(dataset), validation_data=NLPTransformer.TrainingDataset(val_dataset), epochs=epochs, callbacks=[self._circuit_breaker, tensorboard],
                                  shuffle=False) # the training datasets already reshuffle every epoch (.shuffle(reshuffle_each_iteration=True)): fit() can't shuffle a tf.data.Dataset
        PlotModelHistory(title, history)

    def GetTestData(self, index):
        """
        The question with its context, and the expected answer, of a test pair (dev-v2.0.json)
        """
        return self._test_data[index], self._test_targets[index]

    def GetRandomTestData(self):
        return self.GetTestData(rng.choice(len(self._test_data)))

    def answer_question(self, question:str):
        """
        A function for question answering using the transformer model
        Arguments:
            question (str): "question: <Q> context: <P>"
        Returns:
            _ (str): The answer to the question, "answer: <A>"
        """
        # QUESTION SETUP
        # Tokenize the question, and pad or cut it to encoder_maxlen
        padded_question = pad_sequences([self._tokenizer.encode(question)], maxlen=self._encoder_maxlen, padding='post', truncating='post').astype("int32")
        # ANSWER SETUP
        # All answers begin with the string "answer: ". The answer so far is padded to the length the model trained on (decoder_maxlen - 1), so every step runs
        # the same compiled function (predict_on_batch()): an answer that grows by one token per step would compile (JAX) or trace (TensorFlow) once per length.
        # The padding comes after the last token, and the look-ahead mask stops the model from seeing it. See TextSummarizer.Summarize()
        prefix = self._tokenizer.encode("answer: ")
        answer = numpy.zeros((1, self._decoder_maxlen - 1), dtype="int32")
        answer[0, :len(prefix)] = prefix
        length = len(prefix)
        while length < answer.shape[1]:
            # Predict the next token from the logits at the last position of the answer so far
            logits = self._model.predict_on_batch((padded_question, answer)) # (1, decoder_maxlen - 1, vocab_size)
            next_word = int(numpy.argmax(logits[0, length - 1]))
            # The text generation stops if the model predicts the EOS token
            if next_word == self._eos:
                break
            answer[0, length] = next_word
            length += 1
        return self._tokenizer.decode(answer[0, :length].tolist())

    def _PrepareData(self):
        """
        The [C4 dataset](https://www.tensorflow.org/datasets/catalog/c4), also known as the Common Crawl C4 (Common Crawl Corpus C4), is a large-scale dataset of web pages collected by the [Common Crawl organization](https://commoncrawl.org/). 
        It is commonly used for various natural language processing tasks and machine learning research. Each sample in the C4 dataset follows a consistent format, making it suitable for pretraining models like BERT. Here's a short explanation and description of the C4 dataset:
        - Format: Each sample in the C4 dataset is represented as a JSON object, containing several key-value pairs.
        - Content: The 'text' field in each sample contains the actual text content extracted from web pages. This text often includes a wide range of topics and writing styles, making it diverse and suitable for training language models.
        - Metadata: The dataset includes metadata such as 'content-length,' 'content-type,' 'timestamp,' and 'url,' providing additional information about each web page. 'Content-length' specifies the length of the content, 'content-type' describes the type of content (e.g., 'text/plain'), 'timestamp' indicates when the web page was crawled, and 'url' provides the source URL of the web page.
        - Applications: The C4 dataset is commonly used for training and fine-tuning large-scale language models, such as BERT. It serves as a valuable resource for tasks like text classification, named entity recognition, question answering, and more.
        - Size: The C4 dataset is containing more than 800 GiB of text data, making it suitable for training models with billions of parameters.

        For the purpose of pretaining the T5 model, you will only use the `content` of each entry. In the following code, you filter only the field `text` from all the entries in the dataset. This is the data that you will use to create the `inputs` and `targets` of your language model.
        The [SentencePieceTokenizer](https://www.tensorflow.org/text/api_docs/python/text/SentencepieceTokenizer), used in the code snippet, tokenizes text into subword units, enhancing handling of complex word structures, out-of-vocabulary words, and multilingual support. 
        It simplifies preprocessing, ensures consistent tokenization, and seamlessly integrates with machine learning frameworks.
        In this task, a SentencePiece model is loaded from a file, which is used to tokenize text into subwords represented by integer IDs.
        Each text is cut to its first _c4_maxlen tokens before it is masked, so that its target fits in decoder_maxlen tokens: see _c4_maxlen.
        This also keeps every masked span inside the text the encoder reads (_c4_maxlen <= encoder_maxlen).
        """
        print(f"\n=== {self._PrepareData.__name__} ===")
        # Load example jsons
        with open(f'{self._path}/c4-en-10k.jsonl', 'r') as file:
            self._json_dataset = [json.loads(line.strip()) for line in file]

        # Printing the examples to see how the data looks like
        for i in range(5):
            print(f'example number {i+1}: \n\n{self._json_dataset[i]} \n')
        
        # Grab text field from dictionary
        natural_language_texts = [example_json['text'] for example_json in self._json_dataset]

        # Print the first text example
        print(natural_language_texts[0])
        self._tokenized_text = [(self._tokenizer.encode(word), word) for word in natural_language_texts[2].split()]
        # Apply tokenize_and_mask to all the texts
        self._inputs_targets_pairs = [self._tokenize_and_mask(text.encode('utf-8', errors='ignore').decode('utf-8')) for text in natural_language_texts]
        # Print 3 samples. We print inputs with less than 100 tokens. It is just to give you and idea of the process
        self._display_input_target_pairs(filter(lambda x: len(x[0]) < 100, self._inputs_targets_pairs[0:12]), wrapper)
        # Hold out a random validation_fraction of the texts as the validation set
        order = numpy.random.default_rng(0).permutation(len(self._inputs_targets_pairs)) # a fixed seed: the same split in every run
        val_count = int(len(order) * self._validation_fraction)
        val_pairs = [self._inputs_targets_pairs[i] for i in order[:val_count]]
        train_pairs = [self._inputs_targets_pairs[i] for i in order[val_count:]]
        print(f"C4: {len(train_pairs)} training texts, {len(val_pairs)} validation texts")
        self._c4_dataset = self._Dataset([x[0] for x in train_pairs], [x[1] for x in train_pairs]).shuffle(self._buffer_size, reshuffle_each_iteration=True).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._c4_val_dataset = self._Dataset([x[0] for x in val_pairs], [x[1] for x in val_pairs]).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)

    def _LoadSquadDataset(self):
        """
        Now,  you are going to fine tune the pretrained model for Question Answering using the [SQUad 2.0 dataset](https://rajpurkar.github.io/SQuAD-explorer/).

        SQuAD, short for Stanford Question Answering Dataset, is a dataset designed for training and evaluating question answering systems. 
        It consists of real questions posed by humans on a set of Wikipedia articles, where the answer to each question is a specific span of text within the corresponding article.

        SQuAD 1.1, the previous version of the SQuAD dataset, contains 100,000+ question-answer pairs on about 500 articles.
        SQuAD 2.0, contains 50.000 additional questions that are not meant to be answered. This extra set of questions can help to train models to detect unanswerable questions.
        SQuAD publishes only train-v2.0.json and dev-v2.0.json: its test set is hidden. A random validation_fraction of the train-v2.0.json articles is the validation set,
        split by article so the same paragraph never appears in both, and dev-v2.0.json is the test set.
        """
        print(f"\n=== {self._LoadSquadDataset.__name__} ===")
        with open(f'{self._path}/train-v2.0.json', 'r') as f:
            train_json_dataset = json.load(f)['data']
        order = numpy.random.default_rng(0).permutation(len(train_json_dataset)) # a fixed seed: the same split in every run
        val_count = max(1, int(len(order) * self._validation_fraction))
        val_articles = [train_json_dataset[i] for i in order[:val_count]]
        train_articles = [train_json_dataset[i] for i in order[val_count:]]
        print(f'Number of articles: {len(train_articles)} training, {len(val_articles)} validation')
        self._train_data, self._train_targets = self._ParseSquad(train_articles)
        self._val_data, self._val_targets = self._ParseSquad(val_articles)
        print(f"Number of question/answer pairs: {len(self._train_data)} training, {len(self._val_data)} validation")
        print(f'\nFirst Q/A pair:\n\ninputs: {bcolors.OKBLUE}{self._train_data[0]}{bcolors.DEFAULT}')
        print(f'\ntargets (training): {bcolors.OKGREEN}{self._train_targets[0]}{bcolors.DEFAULT}')
        print(f'\nLast Q/A pair:\n\ninputs: {bcolors.OKBLUE}{self._train_data[-1]}{bcolors.DEFAULT}')
        print(f'\ntargets: {bcolors.OKGREEN}{self._train_targets[-1]}{bcolors.DEFAULT}')

        with open(f'{self._path}/dev-v2.0.json', 'r') as f:
            test_json_dataset = json.load(f)['data']
        print('Number of articles (test): ' + str(len(test_json_dataset)))
        self._test_data, self._test_targets = self._ParseSquad(test_json_dataset)
        print("Number of question/answer pairs: " + str(len(self._test_data)))
        print(f'\nFirst Q/A pair:\n\ninputs: {bcolors.OKBLUE}{self._test_data[0]}{bcolors.DEFAULT}')
        print(f'\ntargets (test): {bcolors.OKGREEN}{self._test_targets[0]}{bcolors.DEFAULT}')
        print(f'\nLast Q/A pair:\n\ninputs: {bcolors.OKBLUE}{self._test_data[-1]}{bcolors.DEFAULT}')
        print(f'\ntargets: {bcolors.OKGREEN}{self._test_targets[-1]}{bcolors.DEFAULT}')

        # Tokenize, and end every target with EOS
        tokenize = lambda inputs, targets: (self._tokenizer.encode(inputs), [t + [self._eos] for t in self._tokenizer.encode(targets)])
        self._dataset = self._Dataset(*tokenize(self._train_data, self._train_targets)).shuffle(self._buffer_size, reshuffle_each_iteration=True).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        # The order wouldn't change the loss. So, there is no need to shuffle the validation and test datasets.
        self._val_dataset = self._Dataset(*tokenize(self._val_data, self._val_targets)).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
        self._test_dataset = self._Dataset(*tokenize(self._test_data, self._test_targets)).batch(self._batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)

    def _Dataset(self, inputs, targets):
        """
        The (input, target) token ids as a tf.data.Dataset, not batched yet: padded or cut to encoder_maxlen and decoder_maxlen.
        No .cache(): the arrays are already in memory, so a cache would only hold a second copy of them
        """
        inputs = pad_sequences(inputs, maxlen=self._encoder_maxlen, padding='post', truncating='post').astype("int32")
        targets = pad_sequences(targets, maxlen=self._decoder_maxlen, padding='post', truncating='post').astype("int32")
        return tf.data.Dataset.from_tensor_slices((inputs, targets))

    def _ParseSquad(self, dataset):
        """
        Generate input/output pairs for a Question Answering (QA) model using the SQuAD 2.0 dataset. Each pair follows the structure:

        - inputs: `question: <Q> context: <P>`
        - targets: `answer: <A>`
            
        Here, `<Q>` represents the question in the context of the given paragraph `<P>`, and `<A>` is a possible answer.

        In this notebook, we will focus on a single answer per question. However, it's essential to note that the dataset contains questions with multiple answers. When training a model in real-life scenarios, consider including all available information.

        <a name='ex-2'></a>
        ### Exercise 2 - Parse the SQuaD 2.0 Dataset

        Your task is to implement the parse_squad function, which iterates over all the articles, paragraphs, and questions in the SQuAD dataset. Extract pairs of inputs and targets for the QA model using the provided code template.
        - Start with two empty lists: `inputs` and `targets`.
        - Loop over all the articles in the dataset.
        - For each article, loop over each paragraph.
        - Extract the context from the paragraph.
        - Loop over each question in the given paragraph.
        - Check if the question is not impossible and has at least one answer.
        - If the above condition is met, create the `question_context` sequence as described in the input structure.
        - Create the `answer` sequence using the first answer from the available answers.
        - Append the `question_context` to the `inputs` list.
        - Append the `answer` to the `targets` list.        
        Extract all the answers/questions pairs from the SQuAD dataset

        Args:
            dataset (dict): The imported JSON dataset

        Returns:
            inputs, targets: Two lists containing the inputs and the targets for the QA model
        """
        print(f"\n=== {self._ParseSquad.__name__} ===")
        inputs, targets = [], []
        print(f"dataset: {type(dataset)} {len(dataset)}")
        # Loop over all the articles
        for article in dataset:
            #print(f"article: {article}")
            # Loop over each paragraph of each article
            for paragraph in article['paragraphs']:
                #print(f"paragraph: {paragraph}")
                # Extract context from the paragraph
                context = paragraph['context']
                
                #Loop over each question of the given paragraph
                for qa in paragraph['qas']:
                    
                    # If this question is not impossible and there is at least one answer
                    if len(qa['answers']) > 0 and not(qa['is_impossible']):
                        
                        # Create the question/context sequence
                        question_context = 'question: ' + qa['question'] + ' context: ' + paragraph['context']
                        
                        # Create the answer sequence. Use the text field of the first answer
                        answer = 'answer: ' + qa['answers'][0]['text']
                        
                        # Add the question_context to the inputs list
                        inputs.append(question_context)
                        
                        # Add the answer to the targets list
                        targets.append(answer)
        return inputs, targets

    def _display_input_target_pairs(self, inputs_targets_pairs, wrapper=textwrap.TextWrapper(width=70)):
        for i, inp_tgt_pair in enumerate(inputs_targets_pairs, 1):
            inps, tgts = inp_tgt_pair
            inps = self._pretty_decode(inps)
            tgts = self._pretty_decode(tgts)
            print(f'[{i}]\n\n'
                f'inputs:\n{wrapper.fill(text=inps)}\n\n'
                f'targets:\n{wrapper.fill(text=tgts)}\n\n\n')

    def _tokenize_and_mask(self, text, noise=0.15):
        """
        Tokenizes and masks input words based on a given probability. The probability is controlled by the `noise` parameter, typically set to mask around `15%` of the words in the input text. The function will generate two lists of tokenized sequences following the algorithm outlined below:
        - Start with two empty lists: `inps` and `targs`
        - Tokenize the input text using the given tokenizer.
        - For each `token` in the tokenized sequence:
        - Generate a random number(simulating a weighted coin toss)
        - If the random value is greater than the given threshold(noise):
            - Add the current token to the `inps` list
        - Else:
            - If a new sentinel must be included(read note **):
            - Compute the next sentinel ID using a progression.
            - Add a sentinel into the `inps` and `targs` to mark the position of the masked element.
            - Add the current token to the `targs` list.

        ** There's a special case to consider. If two or more consecutive tokens get masked during the process, you don't need to add a new sentinel to the sequences. To account for this, use the `prev_no_mask` flag, which starts as `True` but is turned to `False` each time you mask a new element. The code that adds sentinels will only be executed if, before masking the token, the flag was in the `True` state.

        Args:
            text (str or bytes): Text input.
            noise (float, optional): Probability of masking a token. Defaults to 0.15.
            randomizer (function, optional): Function that generates random values. Defaults to rng.uniform.
            tokenizer (function, optional): Tokenizer function. Defaults to tokenize.

        Returns:
            inps, targs: Lists of integers associated to inputs and targets.
        """
        # Current sentinel number (starts at 0)
        cur_sentinel_num = 0
        
        # Inputs and targets
        inps, targs = [], []

        # prev_no_mask is True if the previous token was NOT masked, False otherwise
        # set prev_no_mask to True
        prev_no_mask = True
        
        # Tokenize the text, and cut it to _c4_maxlen tokens, so that the target fits in decoder_maxlen tokens: see _c4_maxlen
        tokens = self._tokenizer.encode(text)[:self._c4_maxlen]
        # A random value between 0 and 1 for every token, drawn at once: the same weighted coin flips as one rng.uniform() call per token, much faster
        rnd_vals = rng.uniform(size=len(tokens))
        # Loop over the tokenized text
        for token, rnd_val in zip(tokens, rnd_vals):
            # Check if the noise is greater than a random value (weighted coin flip)
            if noise > rnd_val:
                # Check if previous token was NOT masked
                if prev_no_mask:
                    # Current sentinel increases by 1
                    cur_sentinel_num += 1
                    # Compute end_id by subtracting current sentinel value out of the total vocabulary size
                    end_id = self._vocab_size - cur_sentinel_num
                    # Append end_id at the end of the targets
                    targs.append(end_id)
                    # Append end_id at the end of the inputs
                    inps.append(end_id)
                # Append token at the end of the targets
                targs.append(token)
                # set prev_no_mask accordingly
                prev_no_mask = False
            else:
                # Append token at the end of the inputs
                inps.append(token)
                # Set prev_no_mask accordingly
                prev_no_mask = True
        # Add EOS token to the end of the targets. EOS must be at the end of each target!
        targs.append(self._eos)
        return inps, targs
    
    def _get_sentinels(self, display=False):
        """
        Create `input` and `target` pairs that will allow you to train your model. T5 uses the ids at the end of the vocab file as sentinels. For example, it will replace: 
        - `vocab_size - 1` by `<Z>`
        - `vocab_size - 2` by `<Y>`
        - and so forth. 
        
        It assigns every word a `chr`.
        """
        sentinels = {}
        for i, char in enumerate(reversed(string.ascii_letters), 1):
            decoded_text = self._tokenizer.decode([self._vocab_size - i])
            
            # Sentinels, ex: <Z> - <a>
            sentinels[decoded_text] = f'<{char}>'    
        
            if display:
                print(f'The sentinel is <{char}> and the decoded token is:', decoded_text)
        return sentinels

    def _pretty_decode(self, token_ids):
        """
        Decodes token ids to text, and shows each sentinel as its <Z>, <Y>, ... letter.
        The sentinels are found by their ids (the last ids of the vocabulary), so a sentinel is replaced only where it was a token, not where its text
        happens to appear inside other words. The runs of ids between the sentinels are decoded together, so their subwords join back into words.
        """
        sentinel_ids = {self._vocab_size - i: f"<{char}>" for i, char in enumerate(reversed(string.ascii_letters), 1)}
        parts, run = [], []
        for t in token_ids:
            t = int(t)
            if t in sentinel_ids:
                if run:
                    parts.append(self._tokenizer.decode(run))
                    run = []
                parts.append(sentinel_ids[t])
            else:
                run.append(t)
        if run:
            parts.append(self._tokenizer.decode(run))
        return " ".join(parts)
    
if __name__ == "__main__":
    """
    https://docs.python.org/3/library/argparse.html
    'store_true' and 'store_false' - These are special cases of 'store_const' used for storing the values True and False respectively. In addition, they create default values of False and True respectively:
    """
    parser = argparse.ArgumentParser(description='Transformer Question Answering')
    parser.add_argument('-r', '--retrain', action='store_true', help='Retrain the model')
    args = parser.parse_args()

    InitializeGPU()
    """
    _num_layers = 2
    _embedding_dim = 128
    _fully_connected_dim = 128
    _num_heads = 2
    _positional_encoding_length = 256
    """
    # def __init__(self, path, model_path:str, num_layers:int, embedding_dim:int, fully_connected_dim:int, num_heads:int, positional_encoding_length:int, learning_rate: float, dropout_rate:float, encoder_maxlen:int, decoder_maxlen:int, batch_size: int, buffer_size:int):
    # encoder_maxlen = 256, the most the positional encoding allows (positional_encoding_length): 16% of the SQuAD training inputs are cut, and 2.2% lose their answer.
    # With 150, it was 71% and 17%. If the GPU runs out of memory, halve batch_size to 32
    qa = QuestionAnswering("data/QuestionAnswering", "models/QuestionAnswering.keras", 4, 128, 128, 4, 256, 0.0002, 0.1, 256, 50, 64, 10000)
    qa.BuildModel()
    # Upper limits: each phase stops early when its validation loss stops improving
    qa.TrainModel(100, 100, args.retrain)

    for question, label in (qa.GetTestData(1234), qa.GetTestData(5678), qa.GetRandomTestData()):
        result = qa.answer_question(question)
        print(f"\nQuestion: {question}")
        print(f"Answer: {label}")
        print(f"Prediction: {result}")
