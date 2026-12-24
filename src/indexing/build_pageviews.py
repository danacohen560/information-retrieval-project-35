"""This file adds pageview information to an existing Wikipedia index.
It reads a compressed file containing the number of views for Wikipedia pages,
filters pages from English Wikipedia, and sums their views across different
access types (desktop, mobile and more).

Each page is identified by its Wikipedia page ID. we matched these IDs
to the documents in our existing index and saved the number of views for each
document in a file called pageviews.npy.

This information can later be used by the search engine to rank search results
based on page popularity.

Usage:
python -m src.indexing.build_pageviews pageviews-202108-user.bz2 INDEX_DIR
"""

# import the necessary libraries
import bz2 # used for opening the compressed pageview file
import sys 
from pathlib import Path
import numpy as np
from src.retrieval.index_store import DocStore # class for managing the document index and finding their locations

# Function to count views from the pageview file
def count_views(lines):
    """reads the file and returns page IDs with their total view counts"""
    views = {} # page id : total views
    for line in lines:
        if not line.startswith(b"en.wikipedia "): # filter out non-English Wikipedia pages
            continue
        parts = line.split(b" ") # split the line into parts
        # skip rows without a numeric page ID or view count
        # parts[2] is the page ID and parts[4] is the view count
        if len(parts) >= 5 and parts[2].isdigit() and parts[4].isdigit():
            page = int(parts[2])
            views[page] = views.get(page, 0) + int(parts[4]) # get the amount of views for the page and add the current view count to it
    return views


def main():
    """load the view counts and save them in the index directory"""
    # get the source file and index directory from command line arguments
    source, index_dir = sys.argv[1], Path(sys.argv[2])
    # open the compressed pageview file and count the views
    with bz2.open(source, "rb") as f:
        views = count_views(f)
    # load the document store from the index directory
    docs = DocStore(index_dir)
    # create an array to hold the view counts for each document in the index
    result = np.zeros(docs.n, dtype=np.int64)

    # separate the page IDs and their view counts into two arrays
    ids = np.fromiter(views.keys(), np.int64, len(views))
    counts = np.fromiter(views.values(), np.int64, len(views))
    # find the locations of the page IDs in the document store . -1 for IDs not found
    pos = docs.lookup(ids)
    # update the result array with the view counts for the documents that were found in the index
    result[pos[pos >= 0]] = counts[pos >= 0]
    # save the result array to a file 
    np.save(index_dir / "pageviews.npy", result)
    # print the num of pages with views and how many of them were found in the index
    print(f"{len(views):,} pages with views, {np.count_nonzero(result):,} of them in the corpus")

if __name__ == "__main__":
    main()
