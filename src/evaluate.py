"""This file evaluates the performance of our search engine using the given training queries.
It runs different search engine versions on the same queries and checks how
accurate the returned results are and how long each search takes.
It calculates evaluation metrics such as Precision@5, Precision@10 and F1@30,
and uses them to compare the quality of different versions.

The file allows us to test different ranking weights and find combinations
that improve search quality. At the end it saves the evaluation results in
CSV and graph files.

Usage:
python -m src.evaluate --index INDEX_DIR --queries queries_train.json --plots results/figures
"""
import argparse # command line argument use
import csv
import json
import time
from dataclasses import replace # create a new instance of a dataclass with some fields replaced
from itertools import product # create all possible combinations of the weights
from pathlib import Path
import numpy as np
# DEFAULT_VERSION = the default search engine version to use for evaluation
# VERSIONS = a dictionary of all available search engine versions
from src.retrieval.engine import DEFAULT_VERSION, VERSIONS, SearchEngine

# evaluation metrics. they were copied from the staff notebook run_frontend_in_colab.ipynb 
def precision_at_k(true_list, predicted_list, k):
    """ calculate precision at k for a single query """
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k] 
    if len(predicted_list) == 0:
        return 0.0
    return round(len([1 for d in predicted_list if d in true_set]) / len(predicted_list), 3)

def recall_at_k(true_list, predicted_list, k):
    """ calculate recall at k for a single query """
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(true_set) < 1:
        return 1.0
    return round(len([1 for d in predicted_list if d in true_set]) / len(true_set), 3)

def f1_at_k(true_list, predicted_list, k):
    """ calculate F1 score at k for a single query """
    p = precision_at_k(true_list, predicted_list, k)
    r = recall_at_k(true_list, predicted_list, k)
    if p == 0.0 or r == 0.0:
        return 0.0
    return round(2.0 / (1.0 / p + 1.0 / r), 3)

def results_quality(true_list, predicted_list):
    """ calculate the harmonic mean of precision at 5 and F1 score at 30 for a single query """
    p5 = precision_at_k(true_list, predicted_list, 5)
    f1_30 = f1_at_k(true_list, predicted_list, 30)
    if p5 == 0.0 or f1_30 == 0.0:
        return 0.0
    return round(2.0 / (1.0 / p5 + 1.0 / f1_30), 3)

# evaluate the search engine on a set of queries and return the results 
def evaluate(engine, queries, cfg):
    """ returns a list of dicts with evaluation results for each query """
    rows = []
    for q, truth in queries.items():
        t = time.perf_counter() # start the timer
        pred = [wiki_id for wiki_id, _ in engine.search(q, cfg)] # run the search engine with the query and settings and get the predicted results
        seconds = time.perf_counter() - t # stop the timer and calculate the time
        # save the results for this query in a dictionary and add it to the list of results
        # for each query, we store the query string, the quality score, precision at 5 and 10, F1 score at 30, and the time taken to run the search
        rows.append({"query": q, "quality": results_quality(truth, pred),
                     "p5": precision_at_k(truth, pred, 5),
                     "p10": precision_at_k(truth, pred, 10),
                     "f1_30": f1_at_k(truth, pred, 30), "seconds": seconds})
    return rows

# this function is used to compare search engine versions based on their mean preformances
def mean(rows, key):
    """ calculate the mean of a specific metric for a list of evaluation results """
    return float(np.mean([r[key] for r in rows]))

# this function is used to find the best combination of weights for the search engine
def tune(engine, queries, stemmed, folds=5):
    """tries different combinations of ranking weights using cross validation.
    in each round one group of queries is kept for testing, while the other
    groups are used to find the best weights. the selected weights are then
    tested on the queries that were left out.

    this helps us check how well the weights work on queries that were not
    used to choose them.
    """
    # create a grid of all possible combinations of weights for title, anchor, pagerank and pageviews
    # replace creates a copy of the default search engine version with the new weights for each combination
    grid = [replace(VERSIONS[DEFAULT_VERSION], stemmed=stemmed, w_title=t, w_anchor=a,
                    w_pagerank=p, w_pageviews=v)
            for t, a, p, v in product((0, .25, .5, 1), (0, .25, .5, 1), (0, .15, .3), (0, .15, .3))]
    # evaluate each combination of weights on the queries and store the quality scores in array
    score = np.array([[r["quality"] for r in evaluate(engine, queries, c)] for c in grid])
    # divide to folds
    fold = np.arange(len(queries)) % folds
    held_out = np.empty(len(queries))
    # run cross validation
    for f in range(folds):
        winner = score[:, fold != f].mean(axis=1).argmax()
        held_out[fold == f] = score[winner, fold == f] 
    best = score.mean(axis=1).argmax() # find the best combination
    # return the best combination, its mean quality score and the mean quality score on the held out queries
    return grid[best], score[best].mean(), held_out.mean()

###### Create Graphs ########
# 1. quality = compare the mean quality scores of different search engine versions
# 2. time = compare the mean retrieval times of different search engine versions

def plot(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [s["version"] for s in summary]
    for key, label, fmt, file in (
            ("quality", "Mean quality (harmonic mean of P@5 and F1@30)", "%.3f", "quality.png"),
            ("seconds", "Mean retrieval time (seconds)", "%.2f", "time.png")):
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.2))
        bars = ax.barh(names, [s[key] for s in summary], color="#2a78d6", height=0.6)
        ax.bar_label(bars, fmt=fmt, padding=4)
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.margins(x=0.12)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / file, dpi=160)
        plt.close(fig)

# run the entire evaluation process
def main():
    # recieve command line arguments from the user
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True) # path to index dir
    ap.add_argument("--queries", default="queries_train.json") # path to queries file
    ap.add_argument("--plots", type=Path, default=Path("results/figures")) # path to save the plots
    ap.add_argument("--tune", action="store_true") # flag to indicate whether to tune the search engine weights
    args = ap.parse_args()

    #load the queries and the search engine
    queries = json.loads(Path(args.queries).read_text())
    engine = SearchEngine(args.index) 
    args.plots.mkdir(parents=True, exist_ok=True) # create the graph dir if doesnt exist
    # check if an index with stemming exists
    has_stem = (Path(args.index) / "body_stem.doc.bin").exists()

    # create summary of the results
    summary, details = [], []
    # run for each search engine verion
    for name, cfg in VERSIONS.items():
        # if a version requires stemming but the index was built without it, skip it
        if cfg.stemmed and not has_stem:
            print(f"{name}: skipped, index built without --stem")
            continue
        rows = evaluate(engine, queries, cfg)
        details += [{"version": name, **r} for r in rows]
        # create summary of the results for this version
        summary.append({"version": name, **{k: mean(rows, k) for k in
                                            ("quality", "p5", "p10", "f1_30", "seconds")}})
        s = summary[-1]
        print(f"{name:18} quality={s['quality']:.3f} P@5={s['p5']:.3f} P@10={s['p10']:.3f} "
              f"F1@30={s['f1_30']:.3f} mean={s['seconds']:.3f}s "
              f"max={max(r['seconds'] for r in rows):.3f}s")
    # save the results to a CSV file and create the plots
    with open(args.plots / "per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=details[0].keys())
        w.writeheader()
        w.writerows(details)
    plot(summary, args.plots)

    # if the user requested to tune the search engine weights, run the tuning process
    if args.tune:
        for stemmed in ([False, True] if has_stem else [False]):
            cfg, fitted, held_out = tune(engine, queries, stemmed)
            print(f"\nbest weights (stemmed={stemmed}): {cfg}\n"
                  f"  quality on the queries used to fit: {fitted:.3f}\n"
                  f"  cross-validated quality:            {held_out:.3f}")


if __name__ == "__main__":
    main()
