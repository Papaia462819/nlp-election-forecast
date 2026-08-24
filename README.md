# Romanian Presidential Election 2025 — Runoff Discourse Analysis

NLP analysis of public comments about the second round of the 2025 Romanian
presidential election (Nicușor Dan vs George Simion, 18 May 2025).

The project collects comments from the platforms Romanians used to follow the
campaign, measures the sentiment and emotion they express, classifies which candidate
each comment leans towards, and compares the resulting estimate against the **official
election result** and the professional polls of the campaign.

## What is in the corpus

| source | comments | period |
|---|---|---|
| YouTube — 13 runoff videos across 9 outlets | 3,372 | 7–21 May 2025 |
| Reddit — r/Romania, r/politica, r/WomenRO | 1,729 | 5–26 May 2025 |
| **Total after cleaning** | **4,901** | runoff only |

Twitter/X is absent: the free API tier only searches the last seven days, so it
returns nothing relevant for a May 2025 election. The fetching code is kept and
tested, but the platform contributes no data.

Only the runoff is covered — nothing from the first-round campaign is included.

## Method

1. **Collection** — `asyncpraw` and the YouTube Data API, both restricted to the
   runoff window.
2. **Cleaning** — spaCy `ro_core_news_sm` for lemmatisation and token filtering,
   n-grams and TF-IDF, author handles pseudonymised with a salted SHA-256.
3. **Sentiment and emotion** — `cardiffnlp/twitter-xlm-roberta-base-sentiment` and
   `MilaNLProc/xlm-emo-t`, both multilingual, both run on the original text so that
   negations survive.
4. **Gold standard** — a random sample of 450 comments annotated by hand as
   *Nicușor Dan* / *George Simion* / *Unclear*. Ships with the repo as
   `gold_annotations.csv`.
5. **Stance classification** — `intfloat/multilingual-e5-base` sentence embeddings +
   a three-class model, trained on the annotated comments, selected on macro F1 in
   5-fold cross-validation.
6. **Forecast** — the vote share implied by the corpus, estimated two ways and
   compared with the official result.
7. **Clustering** — embeddings + KMeans on comments of 12 words or more, to find what
   kinds of comment people write.

Labels come from outside the models: every supervised label is written by a human
reader, and the estimate is measured against the official election result. Model
selection runs on macro F1 over held-out folds.

## Results

**Rule-based baseline.** Matching candidate names and flipping on negative sentiment
agrees with a human reader **66.7%** of the time, against a 59.6% majority-class
baseline, and labels 50% of the comments that express a stance.

**Stance classifier.** Three classes, 450 annotated comments: **60.9%** accuracy,
**56.0%** macro F1. It separates "has a leaning" from "has none" more accurately than
it tells the two leanings apart.

**The forecast.** Two estimates of the vote share implied by the corpus:

| estimate | value | vs official 53.6% |
|---|---|---|
| hand-annotated random sample | **59.6%** (95% CI 53.3–66.0) | +6.0 points |
| classifier over the full corpus | 52.6% | −1.0 point |

On the annotated sample, the classifier's out-of-fold aggregate is 46.3% against a
hand-labelled 59.6%.

**The finding:** the comments lean about **6 points more towards the eventual winner**
than the electorate did.

**Outlet bias.** Around 43 points separate the most pro-Dan comment section from the
most pro-Simion one. The headline number is in large part a product of which videos
were selected.

**Discourse types.** Eight clusters, of which the distinct ones are informative: posts
sharing turnout figures are 20% negative, while anti-system mockery is 76% negative —
tone depends more on subject than on platform.

**Turnout intention.** Predicting from comment text gives R² = −0.16. Only comments
that state it outright carry the information.

## Running it

```bash
pip install -r requirements.txt
python -m spacy download ro_core_news_sm
cp .env.example data/.env      # then fill in your keys
```

Set `PROJECT_ROOT` to the folder holding `.env` and the CSVs (defaults to `./data/`).

The notebook has three switches at the top:

```python
fetch = False       # True to re-collect from the APIs
clean = False       # True to re-run the cleaning pipeline
sentiments = False  # True to re-run the sentiment and emotion models
```

With all three `False` the notebook runs from the saved CSVs and needs **no API keys**
at all. Set `fetch = True` and you need Reddit and YouTube credentials — see
`.env.example` for where to get them.

Expect roughly 15 minutes end to end on CPU, most of it spent embedding the corpus;
a GPU cuts that to a couple of minutes.

## Data and privacy

The collected CSVs are not committed. The raw files contain real usernames —
pseudonymisation happens during cleaning — so publishing them would expose people who
commented publicly but did not consent to being included in a dataset.
`gold_annotations.csv` is the exception and is committed, since it holds only comment
text and the annotation label.

## Limitations

Comments are not people and people are not voters. The forecast error mixes sampling
bias, turnout and classifier error and cannot be decomposed. The annotated sample is
small and was labelled by a single annotator, so no inter-annotator agreement can be
reported. The sentiment models were not validated on Romanian political speech, and
irony — of which this corpus has plenty — is their known weakness. One election is one
data point. The limitations section at the end of the notebook states all of this in
full.
