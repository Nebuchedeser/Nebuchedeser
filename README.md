# ![Nikitas Valtadoros — Applied AI & Data Engineering](assets/profile-banner.webp)

I build tools for survey research, evaluate language models, and develop data pipelines that feed reproducible analyses and dashboards.

**MSc Data Science** · Deree – The American College of Greece

[Selected projects](#selected-projects) · [Machine vision](#machine-vision) · [Airport scheduling demo](https://nebuchedeser.github.io/airport-survey-scheduler/?v=2) · [LinkedIn](https://www.linkedin.com/in/nikitasvaltadoros/)

## Selected projects

<a href="https://github.com/Nebuchedeser/survey-coding-studio"><img width="236" src="assets/survey-preview.webp" alt="Survey Coding Studio review screen with a model suggestion and reviewer controls"></a>
<a href="https://github.com/Nebuchedeser/movie-industry-analytics"><img width="236" src="assets/movies-preview.webp" alt="Movie Industry Analytics dashboard with revenue, ratings, and genre charts"></a>
<a href="https://github.com/Nebuchedeser/steam-review-nlp"><img width="236" src="assets/steam-preview.webp" alt="Steam Game Review Explorer chart comparing four recommendation classifiers"></a>

### Survey Coding Studio

A local LLM suggests survey codes and quotes a supporting passage. Researchers review each suggestion and export both the model’s proposal and their final decision. The best of four models returned **89 correct, valid suggestions on 100 synthetic responses**.

**Python · Streamlit · llama.cpp · Docker**  
[Repository and benchmark](https://github.com/Nebuchedeser/survey-coding-studio) · [Try the demo](https://github.com/Nebuchedeser/survey-coding-studio#try-it-locally)

### Airport Survey Scheduler

My Python scheduler plans interviewer shifts and selects flight samples from Excel workbooks. It checks exact Domestic/International × Schengen targets, respects blocked dates and satellite gate rules, and validates the exported workbook.

The synthetic browser demo shows how replacing one shift can preserve the other flight assignments and exports the updated schedule as CSV.

**Python · OR-Tools CP-SAT · Excel workbook validation**  
[Open the live demo](https://nebuchedeser.github.io/airport-survey-scheduler/?v=2) · [Demo source and workbook methodology](https://github.com/Nebuchedeser/airport-survey-scheduler#workbook-workflow)

### Movie Industry Analytics

I built an end-to-end pipeline that ingests TMDB movie metadata, models it in a PostgreSQL warehouse, and serves the results in a dashboard. The demo runs on fictional data without an API key.

**Python · dlt · PostgreSQL · dbt · Streamlit**  
[Repository and architecture](https://github.com/Nebuchedeser/movie-industry-analytics) · [Run the demo](https://github.com/Nebuchedeser/movie-industry-analytics#run-the-demo)

### Steam Game Review Explorer

In this team capstone, we compared recommendation classifiers using reviews from games held out of training. Fine-tuned DistilBERT reached **0.887 macro F1**, and the companion search app surfaces the underlying player reviews.

**Python · DistilBERT · Sentence-BERT · FAISS**  
[Repository and evaluation](https://github.com/Nebuchedeser/steam-review-nlp) · [Try review search](https://github.com/Nebuchedeser/steam-review-nlp#try-the-app-locally)

## Machine vision

Two MSc projects using Python and OpenCV. Both include interactive viewers and per-image predictions.

### [Bottle label inspection](https://github.com/Nebuchedeser/Nebuchedeser/tree/main/bottle-label-inspection)

We compared template matching with Canny edges to find missing, misplaced and rotated labels. Templates flagged **54 of 54 target bottles** and identified the exact faults on 46. They also flagged 12 of 94 normal bottles, mostly because of the lower text label.

### [Fruit spoilage classification](https://github.com/Nebuchedeser/Nebuchedeser/tree/main/fruit-spoilage-inspection)

A logistic regression model reached **83.5% accuracy** on 176 apple and orange photos. Using only the image border still gave 82.4%. A closer look showed that 20 of 24 reviewed borders contained part of the fruit, making it hard to isolate the role of the background.

## More work

- [World Indicators Analysis](https://github.com/Nebuchedeser/world-indicators-analysis) — Reproducible World Bank energy and economic analysis with Python and SQLite.
- [AI Worker Burnout and Attrition Risk](https://github.com/Nebuchedeser/ai-worker-burnout-attrition) — Classification, regression, and model interpretation on synthetic workforce data.
- [Apple Stock Price Forecasting](https://github.com/Nebuchedeser/aapl-time-series-forecasting) — Time-series baselines evaluated on daily prices for 2023 and 2024.
