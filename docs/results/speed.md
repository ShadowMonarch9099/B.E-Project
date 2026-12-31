# Time and memory on the team laptop

31 December 2026. Snapdragon X Elite laptop, 16 GB, plugged in, no GPU used, Python running under x64 emulation. 13 development questions over the whole collection of 79 documents, through the full app, with nothing else of ours running. Ordinary programs were open. Thirteen questions give a rough picture, not a precise one.

| | Hosted model (Nemotron 3 Ultra) | On the laptop (Gemma 4 E2B) |
| --- | --- | --- |
| Question to checked answer, median | 8.3 s | 11.0 s |
| Fastest / slowest after the first question | 1.9 s / 16.9 s | 7.2 s / 24.5 s |
| First question after a start (models load) | 68 s | 76 s |
| Searching, median | 2.6 s | 4.2 s |
| Writing the answer, median | 1.2 s | 4.4 s |
| Checking doubtful sentences, median | 3.0 s | 2.9 s |

In the longer test run with the hosted model (68 and 96 answers) the median was 6.1 s over the whole collection and 4.6 s inside one document.

**Memory.** The app's Python process reached 6.5 GB. The local model held 2.9 GB in this run and up to 4.3 GB in the model comparison. With both running, free memory fell to about 0.2 GB. It works on 16 GB, but only with other programs closed. `SAKSHYA_DOUBT=off` saves about 1.1 GB and 3 s per answer.

**Reading files.** OCR takes about 1.5 to 2.7 s per page. The English translation of Hindi and Marathi passages runs in the background at about 4 s per passage. A document can be searched before that is done; only the translated route waits for it.

**GPU.** Not measured. `notebooks/t4_speed.ipynb` is ready for a free Colab T4 but has not been run.

```
python -m eval answers --split dev --questions bench/questions.jsonl --scope collection --limit 20 --yes
```
