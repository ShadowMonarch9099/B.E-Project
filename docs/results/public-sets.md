# Public question sets

31 December 2026. A check that the search parts behave sensibly on data we did not make. nDCG@10; hybrid is dense search plus BM25, and reranking covers the top 20.

| Set | Questions | BM25 | E5 | Hybrid | Hybrid + reranking |
| --- | --- | --- | --- | --- | --- |
| IndicQA, Hindi | 300 | 0.706 | 0.753 | 0.774 | **0.806** |
| IndicQA, Marathi | 300 | 0.606 | 0.670 | 0.721 | **0.778** |
| MIRACL, Hindi (8,000-article sample) | 80 | 0.408 | **0.642** | 0.520 | 0.628 |

**Questions typed in Roman letters** (IndicQA's romanized version, 200 per language, hybrid + reranking):

| Language | As typed | Turned into Devanagari first |
| --- | --- | --- |
| Hindi | 0.207 | **0.730** |
| Marathi | 0.113 | **0.638** |

On MIRACL-Hindi, E5 alone is better than the hybrid by 0.121: keyword search is weak there and pulls the fusion down. MIRACL figures come from a sample of the articles, so they cannot be compared with published ones.

```
python -m eval public --set indicqa-hi --n 300
python -m eval public --set indicqa-mr --n 300
python -m eval public --set miracl-hi
python -m eval public --set indicqa-mr --n 200 --romanized
```
