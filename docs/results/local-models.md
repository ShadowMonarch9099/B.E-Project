# Which small model should answer on the laptop?

31 December 2026. Dev split only: 31 answerable and 6 unanswerable questions, spread over English, Hindi, Marathi and Roman letters. Every model got the same question, the same six passages and the same instructions. Its answer then went through the app's own checks. Correctness was rated by an AI judge (`nemotron-3.5-super`), not by people.

```
python -m eval local-models prepare --n 40
python -m eval local-models run <the four files>
python -m eval judge answers eval/results/local-*.json
```

| Model (4-bit GGUF) | File | Fully correct, of 31 | Partly | Wrong | Declined | Correct in Hindi and Marathi, of 24 | Right language | Median time | 95th percentile | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 3 4B (used until now) | 2.5 GB | 9 | 6 | 6 | 10 | 4 | 85% | 12.3 s | 17.9 s | 7.0 GB |
| Gemma 4 E2B | 3.1 GB | 20 | 3 | 5 | 3 | 14 | 91% | 3.5 s | 7.7 s | 4.3 GB |
| **Gemma 4 E4B (used)** | 5.0 GB | 22 | 3 | 2 | 4 | 15 | 83% | 9.6 s | 15.1 s | 7.6 GB |
| Qwen 3.5 4B | 2.7 GB | 21 | 4 | 1 | 5 | 14 | 96% | 14.1 s | 73.5 s | 8.7 GB |

Laptop: Snapdragon X Elite, 16 GB, plugged in, llama.cpp on the processor, reasoning off, one request at a time. Time is for the model alone; searching comes on top. Peak memory includes the model file, which the system can drop from memory when needed.

**Reading it.**

- Gemma 3 was the problem with Hindi and Marathi answers: 4 of 24 fully correct, against 14 or 15 for each of the others.
- 20, 21 and 22 correct answers out of 31 are too close to tell apart. E2B was chosen first, for its time and memory.
- E2B gave more wrong answers (5) than Qwen (1) or E4B (2). See the next section.
- Questions typed in Roman letters stay the hardest: 1 of 10 fully correct for Gemma 3, 4 or 5 for the others.
- Of the 6 unanswerable questions, one ("What is the annual untied fund of a VHSNC?") is in fact answered by the document, so the benchmark marks it wrongly. All four models answered it. No model invented a figure for the other five.

## Later the same day: E4B, because it refuses

A second comparison on the dev split used 53 answerable and 10 unanswerable questions, each in its original wording and in a more natural one, with table rows joined.

| | Gemma 4 E2B | Gemma 4 E4B |
| --- | --- | --- |
| Fully right, of 106 | 71 | 74 |
| Unanswerable questions declined, of 20 | 6 | **15** |
| Time to write an answer | about 4 s | about 10 s |
| Memory of the model server | 3.2 GB | 6.3 GB |

One of E2B's replies to an unanswerable question contained an invented figure. Refusing is the point of the app, so **E4B is the default**. `SAKSHYA_LOCAL_GGUF=E2B` selects the faster model. The finished app with E4B is measured in [final-checks.md](final-checks.md).
