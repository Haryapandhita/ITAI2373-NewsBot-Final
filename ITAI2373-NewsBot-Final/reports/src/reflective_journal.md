<div class="cover">
<h1>Reflective Journal – NewsBot 2.0</h1>
<div class="sub">Team: Solo · Member: Mourinho Hernanto · ITAI 2373 Final Project · December 2026</div>
</div>

## 1. Team and individual contributions

This was planned as a team project, but no teams formed in our class, so I completed it individually. As the only
member I was responsible for the whole project: deciding the scope (the four required modules first, the bonus web
app skipped), working with an AI assistant that drafted most of the code and documentation under my direction,
running and testing the system locally and in Google Colab, reporting and fixing errors, publishing the repository
on GitHub, and preparing the presentation. Working alone meant there was no division of labour or peer review, so the
project relies on automated tests (29), one experiment script that regenerates every reported number, and an honest
discussion of limitations.

## 2. What we built and how it grew from the midterm

My midterm NewsBot was one Colab notebook that classified 1,432 lower-cased BBC articles and extracted entities and
sentiment. NewsBot 2.0 is a modular Python package that analyses 15,242 articles in six languages (BBC 2004–2005 and
Webz.io 2023–2026). It adds topic modelling, summarisation, semantic search, translation, cross-language comparison and
a chatbot that understands follow-up questions. It connects almost every module of the course: text preprocessing
(Module 2), text representation (4), POS tagging and dependency parsing (5–6), sentiment and emotion (7),
classification and NER (8), topic modelling (9), transformers (10), machine translation and its evaluation metrics
(11) and conversational AI (12). Only audio (Module 3) is not used, because NewsBot works with text.

## 3. Challenges and how they were overcome

**The hardest part for me was the midterm and final projects themselves** – putting many separate techniques from the
labs together into one working system, debugging it, and finishing on time. In the labs every topic was its own
notebook; in the projects everything had to work together, and a problem in one part (for example the data) affected
every other part. Specific challenges in the final project:

* **Old data, new world.** The classifier scored 97% on BBC news from 2004 but only 69% on 2023–26 articles. This
  showed that a high test score does not guarantee that a system works on today's news. Adding a balanced sample of
  recent articles to the training data raised accuracy on new news to 83%.
* **Fixing a midterm limitation.** In the midterm I noted that lower-cased text hurt entity recognition. The final uses
  the original-casing BBC archive, which finds 92% more entities.
* **Messy multilingual web data.** Scraped pages contained cookie banners, page code and wrong language labels;
  boilerplate words formed their own "topics" until they were filtered, and our language detector found 63
  articles with incorrect language labels.
* **"Works on my machine" problems.** When I ran the notebooks in Google Colab, two errors appeared that did not exist
  in the development environment: a saved model built with a newer scikit-learn version, and the newest version of the
  transformers library having removed the summarisation and translation pipelines. Running the project in a fresh
  environment, sending the exact error messages back, and testing again after each fix solved both. The lesson for me:
  a project is only finished when it runs somewhere other than where it was built.
* **Honest results.** Some ideas helped less than expected – the ensemble classifier was not more accurate than a
  simple linear SVM on clean data, and sentence-level sentiment improved agreement only slightly. These results are
  reported as they are, with the reasons for keeping the components (calibrated confidence, non-saturated scores).

## 4. Lessons learned

**What surprised me most is how much NLP is everywhere.** Before this class I used chatbots, translation and
recommendation feeds without thinking about them. Now I can see the parts behind them: the spam filter is a text
classifier, autocomplete is a language model, the translation button is a sequence-to-sequence model, and a news app's
"related stories" is semantic search. Building NewsBot made these pieces concrete, because one system needed almost
all of them at once.

Other lessons:

* Evaluate on data that looks like the real use case, not only on the convenient test split.
* Data quality decisions (casing, duplicates, labels, boilerplate) changed results more than model choice.
* A confidence score and a "needs review" flag make an NLP system more trustworthy than a slightly higher accuracy.
* Modules, tests and one reproducible experiment script made it possible to fix problems late without breaking
  everything else.

## 5. Use of AI tools

For the final project I used an AI assistant (Claude, by Anthropic) extensively, as allowed by the course. Claude
drafted most of the code and the documentation – the `src/` modules, notebooks, tests, technical documentation,
executive summary and this journal's structure. My role was to direct the work: I provided the assignment
instructions, my midterm repository and the course materials, made the scope decisions, ran the system on my own
machine and in Google Colab, reported the errors I hit so they could be fixed, checked the outputs and results, and
published the repository. I also used the assistant to have the system explained to me step by step, so that I
understand what each module does and can present and answer questions about it. All reported numbers were produced by
actually running the code (`scripts/run_experiments.py`), not written by hand. AI use is also stated in the README and
in `docs/individual_contributions.md`.

## 6. Future improvements

**With more time, the first feature I would add is a web application** – a simple website on top of the `NewsBot2`
API where anyone can paste an article or chat with NewsBot without opening Colab or reading code (the 30-point bonus
that I skipped to focus on the essentials). The orchestrator already has a single entry point for analysis and chat,
so a Streamlit or Flask front end would mostly be interface work. After that:

* live RSS/news-API ingestion instead of a static dataset, for real-time alerts;
* a fine-tuned multilingual transformer classifier (XLM-RoBERTa) for better accuracy in all six languages;
* transformer-based NER and coreference resolution to improve the knowledge graph.

## 7. Closing reflection

This course changed how I look at the technology I use every day. NewsBot 2.0 is far bigger than anything I built
before, and the most valuable part was learning how all the NLP pieces from the modules fit together into one system
– and how to check honestly whether that system really works.
