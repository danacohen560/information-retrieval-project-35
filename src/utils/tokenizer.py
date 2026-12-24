"""splits text into words. Taken from Assignment 3 (GCP part)."""
import re
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords', quiet=True)

english_stopwords = frozenset(stopwords.words('english'))
corpus_stopwords = ["category", "references", "also", "external", "links",
                    "may", "first", "see", "history", "people", "one", "two",
                    "part", "thumb", "including", "second", "following",
                    "many", "however", "would", "became"]

# stop words = english stopwords + specific wikepdia stopwords
all_stopwords = english_stopwords.union(corpus_stopwords)
# regex to to match words
RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)


def tokenize(text):
    """returns the words of the text in lower case without stopwords"""
    # codex pls split the tokens list comprehension into simpler code
    tokens = []
    for token in RE_WORD.finditer(text.lower()):
        tokens.append(token.group())

    return [token for token in tokens if token not in all_stopwords]
