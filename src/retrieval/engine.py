"""The search engine: loads the indexes and ranks the pages for a query."""
from pathlib import Path
import numpy as np
import pandas as pd
from inverted_index_gcp import InvertedIndex, MultiFileReader, TUPLE_SIZE
from utils.tokenizer import tokenize

# each posting takes 6 bytes: 4 for the page id and 2 for the tf
# we need this because postings are stored in binary files
POSTING_TYPE = np.dtype([("id", ">u4"), ("tf", ">u2")])

# The versions of our engine. Each version adds one thing to the previous one (improvment)
# The numbers are the weight of each part in the final score.
VERSIONS = {
    "1. BM25 on body": {"body": 1},
    "2. BM25 + title": {"body": 1, "title": 0.5},
    "3. BM25 + title + anchor": {"body": 1, "title": 0.5, "anchor": 0.5},
    "4. BM25 + title + anchor + PageRank": {"body": 1, "title": 0.5, "anchor": 0.5, "pagerank": 0.2},
    "5. BM25 + title + anchor + PageRank + page views": {"body": 1, "title": 0.5, "anchor": 0.5, "pagerank": 0.2,
                        "pageviews": 0.2},
}
# define the default version of the engine
BEST_WEIGHTS = VERSIONS["4. BM25 + title + anchor + PageRank"]

# helper functions

# normalize the scores to be between 0 and 1, so they can be combined with other scores
def scale(scores):
    """divides by the highest score"""
    highest = scores.max()
    # to prevent division by zero if no page got a score
    if highest == 0:
        return scores
    return scores / highest


def get_top_n(scores, N):
    """The N pages with the highest scores, from best to worst (like in Assignment 4)"""
    # sorting only the pages that got a score is faster than sorting all of Wikipedia
    found = np.flatnonzero(scores)
    if len(found) > N:
        # argpartition moves the N best pages to the start without a full sort - used for efficiency
        found = found[np.argpartition(-scores[found], N)[:N]]
    # return and sort the best pages by score
    return found[np.argsort(-scores[found])]

# The main class of the engine.
# it loads the indexes and the page information and implements the search methods
class SearchEngine:

    # the init gets the directory of the index and loads it into memory
    def __init__(self, index_dir):
        self.index_dir = Path(index_dir)
        self.body_index = InvertedIndex.read_index(self.index_dir / "postings_gcp", "index")
        self.title_index = InvertedIndex.read_index(self.index_dir / "title_index", "index")
        self.anchor_index = InvertedIndex.read_index(self.index_dir / "anchor_index", "index")

        # load more info about the pages
        # one row for each page: id, title, length, norm, pagerank, views
        pages = pd.read_parquet(self.index_dir / "doc_info")
        pagerank = pd.concat([pd.read_csv(file, names=["id", "pagerank"]) for file in (self.index_dir / "pr").glob("*.csv.gz")])
        pageviews = pd.read_parquet(self.index_dir / "pageviews.parquet")

        # merge the dataframes to get one dataframe with all the information about each page
        pages = pages.merge(pagerank, on="id", how="left")
        pages = pages.merge(pageviews, on="id", how="left")

        # save the information in variables
        self.N = len(pages)
        self.ids = pages["id"].to_numpy()
        self.titles = pages["title"].tolist()
        self.doc_length = pages["length"].to_numpy() # number of words in each page
        self.avg_doc_len = self.doc_length.mean()
        self.norms = pages["norm"].to_numpy() # length of the tf-idf vector of each page
        self.pagerank = pages["pagerank"].fillna(0).to_numpy()
        self.pageviews = pages["views"].fillna(0).to_numpy()


        # row_of_id[id] is the row of the page in the table, or -1 if there is no such page.
        self.row_of_id = np.full(self.ids.max() + 1, -1)
        self.row_of_id[self.ids] = np.arange(self.N)

    # read posting lists - conencts between the search engine and the inverted index
    def read_postings(self, index, word):
        """returns the rows of the pages that contain the word and the tf in each page"""
        # check if the word exists in the index. if not, return empty arrays
        if word not in index.df:
            return np.array([], dtype=int), np.array([])

        # read the posting list from disk and convert it to a numpy array of (id, tf) tuples
        reader = MultiFileReader(self.index_dir)
        # bytes = DF(word) * TUPLE_SIZE
        data = reader.read(index.posting_locs[word], index.df[word] * TUPLE_SIZE)
        reader.close()
        # convert the bytes to a numpy array of (id, tf) tuples
        postings = np.frombuffer(data, dtype=POSTING_TYPE)

        # some links point to pages that are not in our data so we skip them
        # use only pages which are not longer than the length of the row_of_id array (which is the max id of the pages)
        postings = postings[postings["id"] < len(self.row_of_id)]
        rows = self.row_of_id[postings["id"]]
        # remove the pages that do not exist in our data 
        exists = rows != -1
        return rows[exists], postings["tf"][exists].astype(float)

    # convert page positions into page ids and titles
    def get_results(self, rows):
        # IDs are strings, like in queries_train.json.
        return [(str(self.ids[row]), self.titles[row]) for row in rows]


    # ---------- The five required methods ----------

    def cosine_similarity(self, query):
        """Cosine similarity with tf-idf like in Assignment 4"""
        scores = np.zeros(self.N)
        tokens = tokenize(query)
        for word in set(tokens):
            rows, tf = self.read_postings(self.body_index, word)
            if len(rows) > 0:
                # calculate the idf and tf-idf of the query 
                idf = np.log10(self.N / len(rows))
                query_tfidf = tokens.count(word) * idf
                scores[rows] += query_tfidf * (tf * idf)

        # we do not divide by the norm of the query because it is the same for all the pages so it does not change their order
        found = np.flatnonzero(scores)
        scores[found] = scores[found] / self.norms[found]
        return scores

    def search_body(self, query):
        # rank pages by cosine similarity using their body text
        return self.get_results(get_top_n(self.cosine_similarity(query), 100))

    def count_query_words(self, index, query):
        """for each page count how many different query words it has"""
        counts = np.zeros(self.N)
        for word in set(tokenize(query)):
            rows, tf = self.read_postings(index, word)
            counts[rows] += 1
        return counts

    def search_title(self, query):
        # rank pages by the number of query words found in their titles
        counts = self.count_query_words(self.title_index, query)
        return self.get_results(get_top_n(counts, self.N))

    def search_anchor(self, query):
        # rank target pages by the number of query words found in anchor texts that point to them
        counts = self.count_query_words(self.anchor_index, query)
        return self.get_results(get_top_n(counts, self.N))

    def get_values(self, values, wiki_ids):
        """The value of each page id. Pages that do not exist get 0"""
        results = []
        for wiki_id in wiki_ids:
            wiki_id = int(wiki_id)
            if wiki_id < len(self.row_of_id) and self.row_of_id[wiki_id] != -1:
                results.append(values[self.row_of_id[wiki_id]])
            else:
                results.append(0)
        return results

    def get_pagerank(self, wiki_ids):
        return [float(value) for value in self.get_values(self.pagerank, wiki_ids)]

    def get_pageview(self, wiki_ids):
        return [int(value) for value in self.get_values(self.pageviews, wiki_ids)]

    # ---------- Combined ranking methods ----------

    def bm25(self, query, k1=1.5, b=0.75):
        """BM25 on the body. The formula is from BM25_from_index in Assignment 4."""
        scores = np.zeros(self.N)
        for word in set(tokenize(query)):
            rows, tf = self.read_postings(self.body_index, word)
            df = len(rows)
            idf = np.log(1 + (self.N - df + 0.5) / (df + 0.5))
            numerator = idf * tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * self.DL[rows] / self.AVGDL)
            scores[rows] += numerator / denominator
        return scores

    def merge_scores(self, query, weights):
        """Combine normalized ranking signals using their assigned weights"""
        scores = weights["body"] * scale(self.bm25(query))
        if "title" in weights:
            scores += weights["title"] * scale(self.count_query_words(self.title_index, query))
        if "anchor" in weights:
            scores += weights["anchor"] * scale(self.count_query_words(self.anchor_index, query))

        # find pages that already match the query
        # popularity is only added to pages that match the query
        found = np.flatnonzero(scores)
        if len(found) == 0:
            return scores
        if "pagerank" in weights:
            scores[found] += weights["pagerank"] * scale(np.log(1 + self.pagerank[found]))
        if "pageviews" in weights:
            scores[found] += weights["pageviews"] * scale(np.log(1 + self.pageviews[found]))
        return scores

    def search(self, query, weights=BEST_WEIGHTS):
        # calculate the combined score of each page for the query and return the top 100 pages
        return self.get_results(get_top_n(self.merge_scores(query, weights), 100))
