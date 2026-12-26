# Link Prediction for Event Recommendation

An event recommender in Python that uses link prediction on a friendship graph to estimate which events a person is likely to attend.

This is the code for my final-year dissertation, *Link Prediction in Recommender Systems* (BSc Computer Science and Artificial Intelligence, University of Bath, 2025).

![Dense subgraph of the friendship graph](Results/user_graph.png)

*A dense region of the friendship graph. The full graph has 24,592 users and 1,176,368 friendships.*

## The idea

People often go to events because of who else is going. The recommender scores how closely a user is connected to each event's attendees, including people they don't know directly, then combines that with three other signals.

| Component | What it measures | How |
| --- | --- | --- |
| Social | Closeness to people attending | Link prediction on the friendship graph; "yes" counts 1.0 and "maybe" 0.3 |
| Interest | Similarity to events the user has engaged with | TF-IDF word-stem vectors, cosine similarity, 30-day half-life decay |
| Temporal | Fit with the times the user usually goes out | Time bins with Laplace smoothing |
| Demographic | Similarity in age and language to attendees | Linear age kernel and language distribution |

Events are first filtered by date and location. The ranker then combines the scores with default weights of 0.4, 0.3, 0.2 and 0.1.

## Link prediction methods

- **Katz** (`Model/link_prediction/katz.py`): sums paths of increasing length between two users, with longer paths counting for less. It is approximated with a depth-limited breadth-first search. The damping factor is set from the largest eigenvalue of the user's local subgraph, so it adapts to dense and sparse areas.
- **Adamic-Adar** (`Model/link_prediction/adamic_adar.py`): scores shared friends, giving more weight to those with fewer connections.

## Project structure

```
Dataset/                     Data inspection and snowball sampling
Model/
  link_prediction/           Katz and Adamic-Adar predictors
  user_graph_builder.py      Builds the friendship graph
  event_ranker.py            End-to-end recommendations for one user
  interest_overlap.py        Interest score
  temporal_overlap.py        Temporal score
  demographics_module.py     Demographic score
  logistic_regression.py     Logistic regression baseline on the four scores
  tests/                     Tests
Results/                     Example plots
```

## Getting started

```bash
git clone https://github.com/Tech-biscuit/Link_prediction.git
cd Link_prediction
python -m venv .venv && source .venv/bin/activate
pip install networkx numpy pandas scipy scikit-learn matplotlib tqdm pytz
```

These tests run without the dataset:

```bash
python Model/tests/test_katz_local_optimization.py
python -m unittest Model.temporal_overlap
```

To generate recommendations:

1. Download the data from Kaggle's [Event Recommendation Engine Challenge](https://www.kaggle.com/c/event-recommendation-engine-challenge). It isn't included here.
2. Change the hard-coded data paths at the bottom of `Model/user_graph_builder.py` and `Model/event_ranker.py` to your own folder.
3. Build the graph, then rank events for a user. Without an ID, a random user is chosen.

```bash
python -m Model.user_graph_builder
python -m Model.event_ranker <user_id>
```

## Known limitations

- `Model/run_fixed_evaluation.py` depends on a `Model/evaluation` package that isn't in this repository, so it doesn't currently run.
- Adamic-Adar is implemented but not yet registered in `get_link_predictor`, so the ranker uses Katz.
- The remaining tests need the dataset and local paths.

## Built with

Python, NetworkX, NumPy, pandas, SciPy, scikit-learn, Matplotlib
