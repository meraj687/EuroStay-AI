---
title: EuroStay AI
emoji: 🏨
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Hotel recommendations from 515k European reviews (RAG)
---

# EuroStay AI: live demo

Ask for a hotel in Amsterdam, Barcelona, London, Milan, Paris or Vienna, e.g.
*"a quiet hotel in Vienna with a good breakfast"*. You get ranked hotels with
complaint rates vs the city average and cited guest reviews. There are also an
Airbnb price estimator and a review checker.

- Code, results and step-by-step write-ups: https://github.com/meraj687/EuroStay-AI
- How it works: hybrid RAG (MiniLM embeddings + ChromaDB + per-hotel complaint statistics),
  a gradient-boosting price model and a TF-IDF review classifier, served by FastAPI inside this container.

Data: derived from the Kaggle datasets "515K Hotel Reviews Data in Europe" and
"Airbnb Prices in European Cities" (see their pages for licences). This demo contains
model files, per-hotel statistics and a sample of 30 review snippets per hotel, not the raw datasets.
