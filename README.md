# AI model for the stimulation-recipe class in personalised tcVNS

Code for building and evaluating the AI model in our manuscript on personalised transcutaneous cervical vagus nerve
stimulation (tcVNS). From one daytime nap recording, the model predicts one of five stimulation-recipe classes
(T1–T5). It is a gradient-boosted decision-tree ensemble (scikit-learn `HistGradientBoostingClassifier`) trained to
reproduce the class assigned by the device manufacturer's decision rule (knowledge distillation).

## Contents

| Path | What it does |
|---|---|
| `model/features.py` | For the 14 features, median imputation, required-input checks |
| `model/data.py` | recordings, the participant-level split and the pools for data augmentation |
| `model/augment.py` | data augmentation |
| `model/train.py` | the augmented training set and the training of the frozen model |
| `model/predict.py` | class probabilities and the model's class |
| `model/rule_interface.py` | interface to the decision rule |
| `model/settings.py` | reads the settings |
| `evaluation/test_set.py` | load the frozen model with the rule in the test set |
| `evaluation/extended_cv.py` | participant-grouped cross-validation over all recordings with a rule class |
| `evaluation/metrics.py` | evaluate metrics |
| `config/private_settings.example.json` | set the private settings |

## Model inputs

Each recording gives 14 features. Missing values are replaced of the augmented training set.

| Group | Features (names in the code) | Part of the recording |
|---|---|---|
| Sleep architecture | sleep efficiency (`se`), N3/TST (`n3_of_tst`), WASO/TIB (`waso_of_tib`), REM/TST (`rem_of_tst`), from a hypnogram | whole recording |
| EEG spectrum | δ, α, β and γ band dB-area ratios (`psd_delta`, `psd_alpha`, `psd_beta`, `psd_gamma`) | whole recording |
| Heart-rate variability | ln RMSSD (`log_rmssd`), mean NN interval (`nni`) | baseline |
| Clinical | age, sex (`sex_f`), ISI (`isi`), PSQI (`psqi`) | – |

## Training

Recordings are split by participant into a training set and a test set; the test-set participants are listed in the private settings. The frozen model is trained on synthetic rows made from training-set recordings and on the real training-set recordings with all required inputs. No recording of a test-set participant is used to train the frozen model.

## Running

Python 3.12 with the package versions in `requirements.txt`:

    pip install -r requirements.txt

The code needs a private directory with `settings.json` (keys in `config/private_settings.example.json`), the rule module and the data files; these are not part of this repository (see the manuscript's Data and code availability statement). 
Pass the directory with `--private-dir` or set `TCVNS_PRIVATE_DIR`. All random seeds are fixed in the code. From the repository root:

## Results this code 

| Command | Output (as in the manuscript) |
|---|---|
| `model.data` | 526 recordings from 155 participants; training set 394 recordings (122 participants); test set 132 recordings (33 participants) |
| `evaluation.test_set` | 85 of 89 recordings (95.5%; 95% CI 90.0–100%; 33 participants) |
| `evaluation.extended_cv` | 394 of 408 predictions (96.6%; 95% CI 92.9–99.2%; 136 recordings from 61 participants) |

These are the manuscript's main analysis (`primary`): recordings with a rule class and all required inputs
(`missing_input_reasons()` in `model/features.py`).
(`all_rule_labelled`; Supplementary Information). A recording here is a session in the manuscript.

## Citation

[to be completed on acceptance]

## Licence

MIT (see `LICENSE`).
