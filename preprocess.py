"""Text preprocessing shared by train.py and app.py.

Keeping ONE cleaning function used in both places guarantees the app
transforms user text exactly the way the training data was transformed.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Words that carry strong dark-pattern signal. Standard stop-word lists would
# delete them ("No thanks, I don't like deals" -> "thanks like deals"), so we
# keep them if stop-word removal is switched on.
KEEP_WORDS = {
    "no", "not", "nor", "never", "only", "left", "few", "more", "less",
    "most", "all", "out", "off", "last", "now", "just", "again", "cannot",
    "can", "full", "up", "down", "over", "before", "after", "until",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
NUMBER_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z' ]+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text, remove_stopwords=False):
    """Lower-case, mask URLs/emails/numbers, strip punctuation, tidy spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")  # curly -> straight '
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)  # "only 3 left" -> "only numtoken left"
    text = NON_ALPHA_RE.sub(" ", text)  # keep letters and apostrophes
    text = SPACE_RE.sub(" ", text).strip()
    if remove_stopwords:
        text = " ".join(w for w in text.split() if w not in STOP_WORDS)
    return text
