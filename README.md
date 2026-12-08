# 🕵️ Dark Pattern Detector - NLP Multiclass Text Classification

Classifies text found on e-commerce websites into the type of **dark pattern** it uses.

**Live app:** `https://dark-pattern-classifier-7ynbef6azgev2tvd7adgmy.streamlit.app/`
**GitHub:** `https://github.com/Ali-Haider987/dark-pattern-classifier`

## Dataset
Two sources are combined:

1. **Dark patterns (5 classes)** - *Dark Patterns at Scale* (Mathur et al., Princeton University, ACM CSCW 2019)
   - GitHub: https://github.com/aruneshmathur/dark-patterns (file `data/final-dark-patterns/dark-patterns.csv`)
   - Project page: https://webtransparency.cs.princeton.edu/dark-patterns
2. **Normal text ("Not Dark Pattern" class)** - collected from the same shopping sites by Yada et al., *Dark patterns in e-commerce: a dataset and its baseline evaluations* (IEEE BigData 2022)
   - GitHub: https://github.com/yamanalab/ec-darkpattern (file `dataset/dataset.tsv`, kept as `data/yamana_dataset.tsv`)

- **Input column:** `Pattern String` (Mathur) / `text` (Yada) -> unified as one text column
- **Target column:** `Pattern Category` (+ the added class `Not Dark Pattern`)

| Step | Rows |
|---|---|
| Mathur raw dataset | 1,792 |
| Remove missing `Pattern String` | 1,500 |
| Remove duplicate texts | 814 |
| Remove class with <10 samples (Forced Action, 4 rows) | 810 |
| Add normal-text samples (Yada, de-duplicated) | +1,147 |
| **Final dataset** | **1,957** |

Final classes (6): Not Dark Pattern (1,147), Social Proof (273), Scarcity (180), Urgency (173), Misdirection (157), Obstruction (27).

## Preprocessing (`preprocess.py`)
1. Lower-casing
2. URLs / e-mails / numbers replaced with tokens (`only 3 left` -> `only numtoken left`) - the *presence* of a number matters, its value doesn't
3. Punctuation removed (apostrophes kept so "don't" stays one word)
4. Extra whitespace removed
5. Stop-words **kept**: removing them changed CV macro-F1 only from 0.916 to 0.920 (inside the +/-0.02 noise), and words like *no, only, left, not* are the signal for several classes.
6. Duplicate removal **before** the train/test split to avoid data leakage.

**Text representation:** TF-IDF on unigrams + bigrams (`sublinear_tf=True`).

## Models & results (20% stratified test set, 392 samples)
| Model | CV macro-F1 | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | 0.9317 | 0.9490 | 0.9300 | 0.9189 | 0.9144 |
| Linear SVM | 0.9297 | 0.9515 | 0.9399 | 0.9157 | 0.9178 |
| Multinomial Naive Bayes | 0.9108 | 0.9235 | 0.8919 | 0.8989 | 0.8868 |
| Decision Tree | 0.8443 | 0.9184 | 0.9038 | 0.8920 | 0.8968 |

Hyper-parameters tuned with 5-fold CV on the training set only. The best model was chosen by cross-validated macro-F1 (not by looking at the test set). Logistic Regression and SVM are practically tied; Logistic Regression was kept because it gives probabilities natively. Macro-averaged scores are the fairest here because the classes are imbalanced (accuracy alone is flattered by the large "Not Dark Pattern" class).

See `outputs/` for confusion matrices, class distribution, and the full training log.

**Experiment - how many normal-text samples?** Using 400 / 800 / all 1,147 normal samples gave similar macro-F1 (~0.91-0.93), but using all of them made the model clearly better at recognising ordinary page text such as "Add to cart" or "Our story", so all are used.

## Limitations
- Only 27 Obstruction samples (5 in the test set), so its score is uncertain.
- Normal samples are mostly short menu / product labels. Long ordinary sentences (e.g. a product description with a percentage) can be mislabelled; the app shows a low-confidence warning when the model is unsure (below 60%).
- Dark patterns with wording unlike the training data (e.g. "Offer ends tonight at midnight!") are usually still labelled correctly, but with low confidence.
- "Forced Action" and other rare dark-pattern types are not covered.

## Run locally
```bash
pip install -r requirements.txt
python train.py          # trains + saves models/vectorizer.joblib and models/model.joblib
streamlit run app.py
```

## Files
```
app.py            Streamlit web app
train.py          full pipeline: EDA -> cleaning -> training -> evaluation -> saving
preprocess.py     text cleaning shared by train.py and app.py
data/             dark_patterns.csv (Mathur), yamana_dataset.tsv (Yada)
models/           vectorizer.joblib, model.joblib, metadata.json
outputs/          plots, comparison table, training log
```
