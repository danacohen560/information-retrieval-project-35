"""Functions for splitting text into words and stemming them."""
import re

# Common English words to ignore when making tokens.
ENGLISH_STOPWORDS = set("""i me my myself we our ours ourselves you you're
you've you'll you'd your yours yourself yourselves he him his himself she she's
her hers herself it it's its itself they them their theirs themselves what which
who whom this that that'll these those am is are was were be been being have has
had having do does did doing a an the and but if or because as until while of at
by for with about against between into through during before after above below to
from up down in out on off over under again further then once here there when
where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don don't should should've now d ll m o
re ve y he'd he'll he's i'd i'll i'm i've it'd it'll she'd she'll they'd they'll
they're they've we'd we'll we're we've ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't
hasn hasn't haven haven't isn isn't ma mightn mightn't mustn mustn't needn
needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn
wouldn't""".split())

# Extra words that show up often in this project's documents.
CORPUS_STOPWORDS = set("""category references also external links may first
see history people one two part thumb including second following many however
would became""".split())

STOPWORDS = ENGLISH_STOPWORDS.union(CORPUS_STOPWORDS)

# Match words with at least 3 word characters. Apostrophes and hyphens can
# appear between word characters.
WORD_PATTERN = re.compile(r"[#@\w](?:['-]?\w){2,24}", re.UNICODE)


def raw_tokens(text):
    """Return lowercase words, including stopwords."""
    return WORD_PATTERN.findall(text.lower())


def tokenize(text):
    """Return lowercase words after removing stopwords."""
    words = raw_tokens(text)
    return [word for word in words if word not in STOPWORDS]


def stem(token):
    """Change a word to its Porter stem."""
    from nltk.stem.porter import PorterStemmer
    stemmer = PorterStemmer()
    return stemmer.stem(token)
