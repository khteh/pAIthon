# pAIthon

Python AI, ML, DL, NLP and GAN exploration playground using Keras 3 with JAX backend and Tensorflow data pipeline.

## Run

- `uv run python -m <module>`
- Some keras models are saved and loaded from `models/` folder.

## Model Diagnostics

### Tensorboard

- `uv run tensorboard --logdir <path>`

## Signs Language Digits Multiclass Classification

| Model                           | Module                          | Approach                                               | Parameters | Accuracy (RGB) | Accuracy (Grayscale) |
| :------------------------------ | :------------------------------ | :----------------------------------------------------- | ---------: | :------------: | :------------------: |
| Small CNN                       | SignsLanguageDigits             | 3 convolution blocks, trained from scratch             |     73,409 |     0.9837     |        0.9673        |
| ResNet-50 (from scratch)        | ResNet50_SignsLanguageDigits    | ResNet-50 built layer by layer, random initial weights | 23,608,209 |     0.9939     |        0.9837        |
| ResNet152V2 (transfer learning) | ResNet152V2_SignsLanguageDigits | ImageNet-pretrained, top 20 layers fine-tuned          | 58,360,330 |     0.9959     |        0.9918        |

## NHANES | Epidemiology Risk Analysis

- Predicting the 10-year risk of death of individuals from the NHANES | epidemiology dataset.
- Features: `'Age', 'Diastolic BP', 'Poverty index', 'Race', 'Red blood cells', 'Sedimentation rate', 'Serum Albumin', 'Serum Cholesterol', 'Serum Iron', 'Serum Magnesium', 'Serum Protein', 'Sex', 'Systolic BP', 'TIBC', 'TS', 'White blood cells', 'BMI', 'Pulse pressure'`
- NHANES cycles used (5):

  |   Cycle    | participants | kept  | died within 10 years | longest follow-up (years) | death share of kept |
  | :--------: | :----------: | :---: | :------------------: | :-----------------------: | :-----------------: |
  | 1999-2000  |     3757     | 3757  |         513          |           20.8            |        13.7%        |
  | 2001-2002  |     4154     | 4154  |         493          |           19.1            |        11.9%        |
  | 2003-2004  |     3890     | 3890  |         490          |           17.1            |        12.6%        |
  | 2005-2006  |     3941     | 3941  |         428          |           15.0            |        10.9%        |
  | 2007-2008  |     5256     | 5256  |         846          |           13.2            |        16.1%        |
  | all cycles |    20998     | 20998 |         2770         |           20.8            |        13.2%        |

  | Plot        | People                                                      | What it shows                                                                                                    |
  | :---------- | :---------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
  | Force       | 1: the test person with the highest predicted risk of death | How each feature moved this one prediction away from the average                                                 |
  | Summary     | All test people (2,100)                                     | One dot per person per feature: which features matter most overall, and whether high values push risk up or down |
  | Dependence  | All test people                                             | One feature's push plotted against its value: Age coloured by gender, and Poverty index coloured by age          |
  | Interaction | Up to 100 randomly chosen test people                       | How pairs of features combine                                                                                    |

- https://medium.com/@khteh/who-is-most-at-risk-predicting-10-year-mortality-from-nhanes-with-three-kinds-of-decision-trees-2d51ff75ff5d

### Decision Tree

- Tree diagram skipped: 69 leaves is too many to read.
- Force Plot:
  ![NHANES / epidemiology Decision Tree risk force plot](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_force.png?raw=true "NHANES / epidemiology Decision Tree risk force plot")
- Summary Plot:
  ![NHANES / epidemiology Decision Tree risk summary plot](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_summary.png?raw=true "NHANES / epidemiology Decision Tree risk summary plot")
- Dependence Plot:
  ![NHANES / epidemiology Decision Tree age-gender dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_dependence_Age_Gender.png?raw=true "NHANES / epidemiology Decision Tree risk age-gender dependence plot")
  ![NHANES / epidemiology Decision Tree poverty index-age dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_dependence_Poverty_index_Age.png?raw=true "NHANES / epidemiology Decision Tree poverty index-age dependence plot")
- Interaction Plot:
  ![NHANES / epidemiology Decision Tree interaction plot](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_interaction.png?raw=true "NHANES / epidemiology Decision Tree interaction plot")
- ROC Curve:
  ![NHANES / epidemiology Decision Tree ROC Curve](images/NHANES/NHANESEpidemiologyDeathFactors_DecisionTree_roc.png?raw=true "NHANES / epidemiology Decision Tree ROC Curve")

### Random Forest

- Force Plot:
  ![NHANES / epidemiology Random Forest risk force plot](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_force.png?raw=true "NHANES / epidemiology Random Forest risk force plot")
- Summary Plot:
  ![NHANES / epidemiology Random Forest risk summary plot](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_summary.png?raw=true "NHANES / epidemiology Random Forest risk summary plot")
- Dependence Plot:
  ![NHANES / epidemiology Random Forest age-gender dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_dependence_Age_Gender.png?raw=true "NHANES / epidemiology Random Forest risk age-gender dependence plot")
  ![NHANES / epidemiology Random Forest poverty index-age dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_dependence_Poverty_index_Age.png?raw=true "NHANES / epidemiology Random Forest poverty index-age dependence plot")
- Interaction Plot:
  ![NHANES / epidemiology Random Forest interaction plot](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_interaction.png?raw=true "NHANES / epidemiology Random Forest interaction plot")
- ROC Curve:
  ![NHANES / epidemiology Random Forest ROC Curve](images/NHANES/NHANESEpidemiologyDeathFactors_RandomForest_roc.png?raw=true "NHANES / epidemiology Random Forest ROC Curve")

### XGBoost

- Force Plot:
  ![NHANES / epidemiology XGBoost risk force plot](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_force.png?raw=true "NHANES / epidemiology XGBoost risk force plot")
- Summary Plot:
  ![NHANES / epidemiology XGBoost risk summary plot](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_summary.png?raw=true "NHANES / epidemiology XGBoost risk summary plot")
- Dependence Plot:
  ![NHANES / epidemiology XGBoost age-gender dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_dependence_Age_Gender.png?raw=true "NHANES / epidemiology XGBoost risk age-gender dependence plot")
  ![NHANES / epidemiology XGBoost poverty index-age dependence plot](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_dependence_Poverty_index_Age.png?raw=true "NHANES / epidemiology XGBoost poverty index-age dependence plot")
- Interaction Plot:
  ![NHANES / epidemiology XGBoost interaction plot](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_interaction.png?raw=true "NHANES / epidemiology XGBoost interaction plot")
- ROC Curve:
  ![NHANES / epidemiology XGBoost ROC Curve](images/NHANES/NHANESEpidemiologyDeathFactors_XGBoost_roc.png?raw=true "NHANES / epidemiology XGBoost ROC Curve")

### Comparisons

| Model                | Cutoff | C-Index (AUC) | Recall (Died) | Survivors flagged | Accuracy |
| :------------------- | -----: | ------------: | ------------: | ----------------: | -------: |
| Decision Tree        | 0.5000 |        0.8223 |        0.2807 |            0.0284 |   0.8781 |
| Decision Tree, tuned | 0.1184 |        0.8223 |        0.7930 |            0.3273 |   0.6890 |
| Random Forest        | 0.5000 |        0.8550 |        0.2596 |            0.0110 |   0.8857 |
| Random Forest, tuned | 0.1596 |        0.8550 |        0.7754 |            0.2099 |   0.7881 |
| XGBoost              | 0.5000 |        0.8584 |        0.3404 |            0.0204 |   0.8838 |
| XGBoost, tuned       | 0.1453 |        0.8584 |        0.7439 |            0.1950 |   0.7967 |

- Cutoff: the predicted risk above which a person counts as "Died". "tuned" cutoffs are chosen on the validation set with Youden's J (Recall (Died) − Survivors flagged).
- Survivors flagged: of the people who survived 10 years, the share the model wrongly warned about.
- C-Index (AUC) uses no cutoff, so it is the same in both rows of each model.
- Recall (Died): of the people who really died within 10 years, the share the model warned about.
- Recall and accuracy use the default 0.5 or tuned (Youden's J on the validation set) probability cutoff.
- The C-Index (AUC) and ROC curve don't change, since they never use a cutoff.
- Survivors make up 86.43% of the test set, so a model that always answered "survived" would score 0.8643 accuracy.

In people (285 deaths and 1,815 survivors in the test set):

| Tuned model   | Deaths caught | Survivors flagged | Share of warnings that were right |
| :------------ | ------------: | ----------------: | --------------------------------: |
| Decision Tree |           226 |               594 |                               28% |
| Random Forest |           221 |               381 |                               37% |
| XGBoost       |           212 |               354 |                               37% |

What it shows:

- All three now catch about three-quarters of deaths, instead of a quarter to a third without tuning (cutoff = 0.5).
- The decision tree catches the most deaths but pays heavily for it. It flags about 210 more survivors than the ensembles to catch 5–14 more deaths. That's its lower C-Index showing up in practice.
- The random forest and XGBoost are close. The random forest catches 9 more deaths and XGBoost raises 27 fewer false alarms. Youden's J just landed them at slightly different points on similar ROC curves.

### Calibration

| Model         | Mean predicted | Observed | Brier score | Better than no-skill |
| :------------ | -------------: | -------: | ----------: | -------------------: |
| Decision Tree |          0.129 |    0.136 |      0.0940 |                19.9% |
| Random Forest |          0.133 |    0.136 |      0.0862 |                26.5% |
| XGBoost       |          0.129 |    0.136 |      0.0874 |                25.5% |

- Mean predicted: the average predicted probability of death within 10 years across the test set.
- Observed: the share of the test set who actually died within 10 years (285 of 2,100).
- Brier score: the mean squared difference between predicted probability and actual outcome (0 or 1). Lower is better.
- No-skill Brier score: 0.1173
  - from a baseline that gives every person the same 13.6% risk (the test set's death rate) and uses no features, a.k.a, always predicting the observed death rate.
- Better than no-skill: 1 − Brier / no-skill Brier.

## Heart Disease Prediction Models

- Features: `'Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak', 'Sex_F', 'Sex_M', 'ChestPainType_ASY', 'ChestPainType_ATA', 'ChestPainType_NAP', 'ChestPainType_TA', 'RestingECG_LVH', 'RestingECG_Normal', 'RestingECG_ST', 'ExerciseAngina_N', 'ExerciseAngina_Y', 'ST_Slope_Down', 'ST_Slope_Flat', 'ST_Slope_Up'`

  | Plot        | Patients                                            | What it shows                                                                                                     |
  | :---------- | :-------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------- |
  | Force       | 1: the test patient with the highest predicted risk | How each feature moved this one prediction away from the average                                                  |
  | Summary     | All test patients (92 for heart disease)            | One dot per patient per feature: which features matter most overall, and whether high values push risk up or down |
  | Dependence  | All test patients                                   | One feature's push plotted against its value, coloured by gender                                                  |
  | Interaction | Up to 100 randomly chosen test patients             | How pairs of features combine                                                                                     |

### Decision Tree

![Heart Disease Decision Tree Model](images/HeartDisease/HeartDisease_DecisionTree_tree.png?raw=true "Heart Disease Decision Tree Model")

- Force Plot:
  ![Heart Disease Decision Tree force plot](images/HeartDisease/HeartDisease_DecisionTree_force.png?raw=true "Heart Disease Decision Tree force plot")
- Summary Plot:
  ![Heart Disease Decision Tree summary plot](images/HeartDisease/HeartDisease_DecisionTree_summary.png?raw=true "Heart Disease Decision Tree summary plot")
- Dependence Plot (MaxHR vs Gender):
  ![Heart Disease Decision Tree dependence plot](images/HeartDisease/HeartDisease_DecisionTree_dependence_MaxHR_Gender.png?raw=true "Heart Disease Decision Tree dependence plot")
- Interaction Plot:
  ![Heart Disease Decision Tree interaction plot](images/HeartDisease/HeartDisease_DecisionTree_interaction.png?raw=true "Heart Disease Decision Tree interaction plot")
- ROC Curve:
  ![Heart Disease Decision Tree ROC Curve](images/HeartDisease/HeartDisease_DecisionTree_roc.png?raw=true "Heart Disease Decision Tree ROC Curve")

### Random Forest

- Force Plot:
  ![Heart Disease Random Forest force plot](images/HeartDisease/HeartDisease_RandomForest_force.png?raw=true "Heart Disease Random Forest force plot")
- Summary Plot:
  ![Heart Disease Random Forest summary plot](images/HeartDisease/HeartDisease_RandomForest_summary.png?raw=true "Heart Disease Random Forest summary plot")
- Dependence Plot (Age vs Gender):
  ![Heart Disease Random Forest dependence plot](images/HeartDisease/HeartDisease_RandomForest_dependence_Age_Gender.png?raw=true "Heart Disease Random Forest dependence plot")
- Interaction Plot:
  ![Heart Disease Random Forest interaction plot](images/HeartDisease/HeartDisease_RandomForest_interaction.png?raw=true "Heart Disease Random Forest interaction plot")
- ROC Curve:
  ![Heart Disease Random Forest ROC Curve](images/HeartDisease/HeartDisease_RandomForest_roc.png?raw=true "Heart Disease Random Forest ROC Curve")

### XGBoost

- Force Plot:
  ![Heart Disease XGBoost force plot](images/HeartDisease/HeartDisease_XGBoost_force.png?raw=true "Heart Disease XGBoost force plot")
- Summary Plot:
  ![Heart Disease XGBoost summary plot](images/HeartDisease/HeartDisease_XGBoost_summary.png?raw=true "Heart Disease XGBoost summary plot")
- Dependence Plot (Age vs Gender):
  ![Heart Disease XGBoost dependence plot](images/HeartDisease/HeartDisease_XGBoost_dependence_Age_Gender.png?raw=true "Heart Disease XGBoost dependence plot")
- Interaction Plot:
  ![Heart Disease XGBoost interaction plot](images/HeartDisease/HeartDisease_XGBoost_interaction.png?raw=true "Heart Disease XGBoost interaction plot")
- ROC Curve:
  ![Heart Disease XGBoost ROC Curve](images/HeartDisease/HeartDisease_XGBoost_roc.png?raw=true "Heart Disease XGBoost ROC Curve")

### Comparisons

| Model         | Accuracy | AUC Score | Recall (Disease) |
| :------------ | -------: | --------: | ---------------: |
| Decision Tree |   0.8696 |    0.9404 |           0.9167 |
| Random Forest |   0.9130 |    0.9495 |           0.9500 |
| XGBoost       |   0.9022 |    0.9667 |           0.9167 |

- Recall (Disease): of the patients who really have heart disease, the share the model flagged.
- Accuracy and recall use the default 0.5 probability cutoff; AUC uses no cutoff.
- 60 of the 92 test patients (65.2%) have heart disease, so a model that always answered "disease" would score 0.6522 accuracy.
- With 92 test patients, one patient is ~1.1% accuracy; small differences between the models are within noise.

## Recommendation System

### Collaborative Filtering

- Dataset: MovieLens 100K
- KNN grid search result:
  ```
  === KNNWithMeansParametersTuning ===
  Score: 0.9426508809191946, params: {'sim_options': {'name': 'msd', 'min_support': 1, 'user_based': False}}
    rmse    mae  rank   name  min_support  user_based
  0.9427 0.7404     1    msd            1       False
  0.9435 0.7403     2    msd            2       False
  0.9441 0.7404     3    msd            3       False
  0.9491 0.7454     4 cosine            2       False
  0.9495 0.7455     5 cosine            3       False
  0.9504 0.7475     6 cosine            1       False
  0.9555 0.7522     7    msd            3        True
  0.9566 0.7533     8    msd            2        True
  0.9580 0.7546     9    msd            1        True
  0.9584 0.7559    10 cosine            3        True
  0.9598 0.7573    11 cosine            2        True
  0.9622 0.7594    12 cosine            1        True
  ```
- SVD grid search result:
  ```
  === SVDParametersTuning ===
  Score: 0.9221930089128155, params: {'n_epochs': 50, 'lr_all': 0.01, 'reg_all': 0.1, 'random_state': 0}
    rmse    mae  rank  n_epochs  lr_all  reg_all
  0.9222 0.7284     1        50  0.0100   0.1000
  0.9230 0.7300     2        30  0.0100   0.1000
  0.9241 0.7300     3        30  0.0200   0.1000
  0.9253 0.7306     4        50  0.0200   0.1000
  0.9253 0.7336     5        50  0.0200   0.1500
  0.9256 0.7340     6        50  0.0100   0.1500
  0.9267 0.7351     7        30  0.0200   0.1500
  0.9321 0.7397     8        30  0.0100   0.1500
  0.9365 0.7448     9        50  0.0200   0.2000
  0.9384 0.7463    10        50  0.0100   0.2000
  0.9394 0.7473    11        30  0.0200   0.2000
  0.9441 0.7512    12        30  0.0100   0.2000
  ```

### Content-based Filtering

- Architecture:
  ![Content-based Filtering](images/ContentBasedFiltering.png?raw=true "Content-based Filtering")

## Gated Recurrent Unit (GRU)

### Character Generation

- Architecture:
  ![GRU Character Generation Architecure](images/Sequence/GRU_CharacterGeneration.png?raw=true "GRU Character Generation Architecure")

- Log Perplexity and Loss:
  ![GRU Character Generation Training history](images/Sequence/GRU_Character_Generation_history.png?raw=true "GRU Character Generation Training history")

### Trigger Word Detection

- Architecture:
  ![GRU Trigger Word Detection Architecure](images/Sequence/TriggerWordDetection.png?raw=true "GRU Trigger Word Detection Architecure")
- Spectogram and prediction of single "activate" word:
  ![GRU Trigger Word Detection single trigger](images/Sequence/Trigger_Word_Detection_dev_1.png?raw=true "GRU Trigger Word Detection single trigger")
  - `output/1_chime.wav`: WAV file with a chime inserted after the single "activate" word detected.
- Spectogram and prediction of 2 "activate" words:
  ![GRU Trigger Word Detection double triggers](images/Sequence/Trigger_Word_Detection_dev_2.png?raw=true "GRU Trigger Word Detection double triggers")
  - `output/2_chime.wav`: WAV file with a chimes inserted after the 2 "activate" words detected.

## Long Short-Term Memory (LSTM)

### Music Generation

- Model:
  ![LSTM Jazz Solo Model](images/Sequence/LSTM_Jazz_Solo.png?raw=true "LSTM Jazz Solo Model")
- Training "loss" history:
  ![LSTM Jazz Solo Training Loss](images/Sequence/LSTM_Jazz_Solo_history.png?raw=true "LSTM Jazz Solo Training Loss")
- 2 files saved in the `models/` folder after a successful training:
  1. The model.
  2. Dictinoary of the vocabulary (.json) learnt and used by the model.
- Generated `.midi` and `.wav`in the output folder.
- Play the generated `.wav` using `alsa-utils` `aplay` in the BASH shell.

### Name Entity Recognition

- Bidirection LSTM
- Identify name entities in input seqeunce:
  ![LSTM Name Entity Recognition](images/Sequence/LSTM_NameEntityRecognition.png?raw=true "LSTM Name Entity Recognition")
- Training history:
  ![LSTM Name Entity Recognition History](images/Sequence/LSTM_Name_Entity_Recognition_history.png?raw=true "LSTM Name Entity Recognition History")

  ```
  The model's accuracy in test set is: 0.9622. Always answering O: 0.8460
                precision    recall  f1-score   support

        B-art       0.12      0.06      0.08        66
        B-eve       0.42      0.27      0.33        37
        B-geo       0.86      0.83      0.85      5567
        B-gpe       0.96      0.95      0.95      2492
        B-nat       0.62      0.45      0.53        33
        B-org       0.71      0.71      0.71      3058
        B-per       0.80      0.75      0.77      2478
        B-tim       0.89      0.88      0.89      3105
        I-art       0.10      0.06      0.07        35
        I-eve       0.24      0.12      0.16        33
        I-geo       0.78      0.77      0.77      1022
        I-gpe       0.88      0.76      0.82        38
        I-nat       0.50      0.30      0.38        10
        I-org       0.79      0.75      0.77      2579
        I-per       0.88      0.78      0.83      2521
        I-tim       0.75      0.78      0.76       987

    micro avg       0.83      0.80      0.82     24061
    macro avg       0.64      0.58      0.60     24061
  weighted avg       0.83      0.80      0.82     24061
  ```

- Example:
  - Inpuut: "Peter Parker , the White House director of trade and manufacturing policy of U.S , said in an interview on Sunday morning that the White House was working to prepare for the possibility of a second wave of the coronavirus in the fall , though he said it wouldn ’t necessarily come"
  - Output:
    ```
    Peter: B-per
    Parker: I-per
    White: B-org
    House: I-org
    U.S: B-tim
    Sunday: B-tim
    morning: I-tim
    White: B-org
    House: I-org
    ```

### Machine Translation

- Translate from human-readable date locale string to ISO-format date string.
- Encoder: Bidirection LSTM, Decoder: LSTM
  ![Machine Translation](images/Sequence/MachineTranslation.png?raw=true "Machine Translation")
- Attention Map:
  ![Attention Map](images/Sequence/MachineTranslation_attention_map.png?raw=true "Attention Map")

### Emojifier

- Sentiment analysis of input sentence with an emoji output using GloVe vectors.
  ![LSTM Emojifier](images/Sequence/LSTM_Emojifier.png?raw=true "LSTM Emojifier")
- Examples (Some of them are mislabelled):
  ```
  The meal was great!:  🍴
  I had a tough day!:  ❤️
  The job looks interesting!:  😄
  I had a great trip!:  🍴
  I learnt something new today!:  ❤️
  ```

## Siamese Neural Network

- Text similarity classifier
  ![Siamese NN](images/SiameseNN.png?raw=true "Siamese NN")
- Examples:
  1. "When will I see you?", "When can I see you again?"
     Prediction: True
  2. "Do they enjoy eating the desert?", "Do they like hiking in the desert?"
     Prediction: False

## Transformer

### Text Summarization

- Encoder-Decoder Transformer architecture
  ![Text Summarizer Architecture](images/Transformer/TransformerTextSummarizer.png?raw=true "Text Summarizer Architecture")

### Name Entity Recognition

- DistilBert with transformer layers
  ![DistilBert Name Entity Recognition](images/Transformer/NameEntityRecognition.png?raw=true "DistilBert Name Entity Recognition")
- Training data tags:
  ![DistilBert Name Entity Recognition Tags](images/Transformer/NameEntityRecognition_tags.png?raw=true "DistilBert Name Entity Recognition Tags")
- Training history:
  ![DistilBert Name Entity Recognition History](images/Transformer/Name_Entity_Recognition_history.png?raw=true "DistilBert Name Entity Recognition History")

  ```
  Accuracy: 93.1%. Always answering Empty: 83.5%
                      precision    recall  f1-score   support

        College Name       0.88      0.85      0.87       190
  Companies worked at       0.58      0.39      0.47       204
              Degree       0.81      0.90      0.85       160
          Designation       0.82      0.69      0.75       176
        Email Address       0.71      0.84      0.77       618
      Graduation Year       0.44      0.35      0.39        40
            Location       0.85      0.70      0.77        71
                Name       0.84      1.00      0.91       102
              Skills       0.83      0.81      0.82      1504
  Years of Experience       0.18      0.13      0.15        15

            micro avg       0.79      0.78      0.78      3080
            macro avg       0.69      0.67      0.67      3080
        weighted avg       0.78      0.78      0.78      3080
  ```

### Question Answering

#### Encoder-Decoder Transformer

- Encoder-Decoder Transformer architecture based on the original design from the 2017 paper "Attention Is All You Need".
  ![Question Answering Architecture](images/Transformer/QuestionAnswering.png?raw=true "Question Answering Architecture")

#### DistilBERT

- Pretrained DistilBERT
  ![DistilBERT Question Answering Architecture](images/Transformer/DistilBERTQuestionAnswering.png?raw=true "DistilBERT Question Answering Architecture")
- Training history:
  ![DistilBERT Question Answering history](images/Transformer/DistilBERT_Question_Answering_history.png?raw=true "DistilBERT Question Answering history")

#### Comparisons

|                                          | Exact match |    F1 | Right answers |
| :--------------------------------------- | ----------: | ----: | ------------: |
| QuestionAnswering (from scratch)         |        0.8% |  2.9% |      about 47 |
| DistilBERTQuestionAnswering (pretrained) |       76.0% | 84.5% |   about 4,505 |

Both example questions show the difference:

| Question                                                   | Right answer |   From scratch    | DistilBERT  |
| :--------------------------------------------------------- | :----------: | :---------------: | :---------: |
| In what year did Lavoisier publish his work on combustion? |     1777     |   17th century    |    1777     |
| Who refused to act until Loudoun approved plans?           | Abercrombie  | The Great Britain | Abercrombie |

DistilBERT:

- Jane and Africa: "September" is right. The example in the class docstring now really works.
- The garden puzzle: "The garden" is right too, although this model never trained on the puzzles. One example doesn't show that it can solve them in general.

## Semantic Image Segmentation UNet

- Architecture:
  ![Image Segmentation UNet](images/ImageSegmentationUNetModel.png?raw=true "Image Segmentation UNet")

- Training, Validation Mean IoU and Loss:
  ![Image Segmentation UNet Training History](images/ImageSegmentation_UNet_history.png?raw=true "Image Segmentation UNet Training History")

- Predictions:
  ![Image Segmentation Predictions](images/ImageSegmentationUNet.png?raw=true "Image Segmentation Predictions")

## GradCAM (Gradient-weighted Class Activation Mapping)

- Visualize the impact of each region of an image on a specific output for a Convolutional Neural Network model, DenseNet121 in this case with a pretrained model.
- Generate a heatmap by computing gradients of the specific class scores we are interested in visualizing.
- ROC Curves on 420 test X-rays:
  ![ROC Curves](images/GradCAM/GradCAM_ROC.png?raw=true "ROC Curves")
- Detecting Cardiomegaly:
  ```
  Image: 00025810_000.png Ground Truth: Cardiomegaly
  Generating heatmap for class Cardiomegaly (p=0.9277), ground truth: yes
  Generating heatmap for class Mass (p=0.0983), ground truth: no
  Generating heatmap for class Edema (p=0.0499), ground truth: no
  ```
  ![Cardiomegaly](images/GradCAM/00025810_000_heatmap.png?raw=true "Cardiomegaly")
- Detecting Mass:
  ```
  Image: 00009953_012.png Ground Truth: Mass
  Generating heatmap for class Cardiomegaly (p=0.1635), ground truth: no
  Generating heatmap for class Mass (p=0.9642), ground truth: yes
  Generating heatmap for class Edema (p=0.2891), ground truth: no
  ```
  ![Mass](images/GradCAM/00009953_012_heatmap.png?raw=true "Mass")
- Detecting Edema:
  ```
  Image: 00029108_002.png Ground Truth: Edema
  Generating heatmap for class Cardiomegaly (p=0.3624), ground truth: no
  Generating heatmap for class Mass (p=0.4938), ground truth: no
  Generating heatmap for class Edema (p=0.8545), ground truth: yes
  ```
  ![Edema](images/GradCAM/00029108_002_heatmap.png?raw=true "Edema")

## YOLO

### Intersection Over Union (IoU)

```

iou for intersecting boxes = 0.14285714285714285
iou for non-intersecting boxes = 0.0
iou for boxes that only touch at vertices = 0.0
iou for boxes that only touch at edges = 0.0
iou for a box inside another = 0.01
iou for a box across another = 0.4
IoU is right for crossing, separate, touching, nested and identical boxes, one at a time or as an array

```

![YOLO IoU](images/YOLO/IoU_tests.png?raw=true "YOLO IoU")

### Non-Max Suppression

```

boxes: (2, 4), scores: (2,), classes: [0 0], classes_labels: [0]
Process label: 0...
yolo_non_max_suppression keeps boxes of different classes, and drops a box that overlaps a better one of the same class

```

![YOLO Non-Max Suppression](images/YOLO/NMS_tests.png?raw=true "YOLO Non-Max Suppression")

## Neural Style Transfer

- Training losses:
  ![Neural Style Transfer Losses](images/NeuralStyleTransfer/history.png?raw=true "Neural Style Transfer Losses")
- The final generated image:
  ![Neural Style Transfer](images/NeuralStyleTransfer/comparison.png?raw=true "Neural Style Transfer")

## Generative Adversarial Network (GAN)

### MNIST DCGAN

- Training losses:
  ![MNIST GAN Losses](images/GAN/MNIST_DCGAN_history.png?raw=true "MNIST GAN Losses")
- The Generated images as the training epochs progress:
  ![MNIST GAN](images/GAN/mnist_gan.gif?raw=true "MNIST GAN")

### MNIST WGAN-GP

- Training losses:
  ![MNIST WGAN-GP Losses](images/GAN/MNIST_WGAN_GP_history.png?raw=true "MNIST WGAN-GP Losses")
- The Generated images as the training epochs progress:
  ![MNIST WGAN-GP](images/GAN/mnist_wgan.gif?raw=true "MNIST WGAN-GP")

### Sine Wave

- https://medium.com/@khteh/sine-wave-generative-adversarial-network-gan-8858bf5c867a
- The final losses sit exactly where theory puts a GAN at equilibrium.
  ![Sine Wave GAN Losses](images/GAN/Sine_Wave_GAN_history.png?raw=true "Sine Wave GAN Losses")
- The Generated images as the training epochs progress:
  ![Sine Wave GAN](images/GAN/sinewave_gan.gif?raw=true "Sine Wave GAN")

### GauGAN

- Training history:
  ![GauGAN history](images/GAN/GauGAN_history.png?raw=true "GauGAN history")
- Validation images:
  - Columns: real photo (truth) | coloured label map | generated from the label map and z = mu | generated from the label map alone, noise 1 | noise 2
    ![GauGAN validation images](images/GAN/GauGAN_val_epoch200.png?raw=true "GauGAN validation images")

### StyleGAN

- Architecture:
  ![StyleGAN Architecture](images/GAN/StyleGAN.png?raw=true "StyleGAN Architecture")
- How the generator turns one sample's noise vector into a picture. Shapes are (height, width, values per pixel):

| Step                                                                                  | In the code              | Shape afterwards |
| ------------------------------------------------------------------------------------- | ------------------------ | ---------------- |
| Noise vector `z` → intermediate noise vector `w`, which sets the style in every block | `map`                    | (496)            |
| Starting constant                                                                     | `starting_constant`      | (4, 4, 512)      |
| First block: convolution, noise, AdaIN, LeakyReLU                                     | `block0`                 | (4, 4, 256)      |
| Second block: the same, after enlarging to 8x8                                        | `block1` → `x_small`     | (8, 8, 256)      |
| **Picture A**: becomes a picture first, then is enlarged                              |                          |                  |
| 256 values → 3 colours                                                                | `block1_to_image`        | (8, 8, 3)        |
| Scale up                                                                              | `upsample_to_match_size` | **(16, 16, 3)**  |
| **Picture B**: starts again from `x_small`, is enlarged first, then becomes a picture |                          |                  |
| Enlarge the feature map                                                               | `block2`: `upsample`     | (16, 16, 256)    |
| Convolution, noise, AdaIN, LeakyReLU                                                  | the rest of `block2`     | (16, 16, 256)    |
| 256 values → 3 colours                                                                | `block2_to_image`        | **(16, 16, 3)**  |
| **Result**: `(1 - alpha) * A + alpha * B`                                             | `_lerp`                  | **(16, 16, 3)**  |

- 10 untrained samples (columns) with alpha = 0, 0.25, 0.5, 0.75 and 1 (rows, top to bottom):
  Look down any column: the picture should go from smooth and blurry at the top to grainy at the bottom, with some of the same colours carrying through. The patterns differ on every run.
  ![StyleGAN samples](images/GAN/StyleGAN_images.png)

## Reinforcement Learning

- https://gymnasium.farama.org/environments/box2d/lunar_lander
- Q-Network trained by adjusting its weights at each iteration to minimize the mean-squared error in the Bellman equation.
- Use techniques which consist of a **_Target Network_** and **_Experience Replay_** to stabilize the reinforcement learning of action-value functions estimation.
  ![Q-Network](images/ReinforcementLearning/lunar_lander_model.png?raw=true "Q-Network")
- The total point history along with the moving average:
  ![Q-Network history](images/ReinforcementLearning/lunar_lander_history.png?raw=true "Q-Network history")
- The result:

  ![Q-Network result](images/ReinforcementLearning/lunar_lander.gif?raw=true "Q-Network result")

## Harvard Extended CS50 course works

https://cs50.harvard.edu/ai/2024/
