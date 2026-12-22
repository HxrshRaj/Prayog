# Model selection for payment-complaint triage

## Question
A payments team has about a thousand labelled complaints and wants to route new ones. Should it prompt a hosted model, prompt an open model, or
fine-tune a small one?

## Method
- **Data:** CFPB consumer complaints (public, CC0) about cards and money transfers, six issue types, balanced. Train: 1200 complaints received
  before 2023. Test: 600 from 2023 on. Rows are ordered by a hash of the complaint ID, so nothing was hand-picked. Text is cut to
  700 characters for every system.
- **Prompting:** one zero-shot prompt with a one-line definition per category, temperature 0, on the first 120 test rows. The prompt was not tuned.
- **Fine-tuning:** LoRA (rank 8) on all-MiniLM-L6-v2 (22M parameters), using the training loop from `experiments/lora_vs_full`, 3 seeds.
- **Reference:** TF-IDF + logistic regression, because it is free and often good enough.
- **Cost** is measured CPU time priced at an **assumed** 0.20 USD per machine-hour. It ranks the options; it is not a quote.

## Result
Shared test rows; ± is over seeds, intervals are bootstraps over the test rows.

| System | Macro-F1 (shared 120) | 95% interval | Accuracy | Macro-F1 (all 600) | p50 / p95 ms | Assumed USD per 1k |
|---|---|---|---|---|---|---|
| tfidf_logreg | 0.776 | – | 0.775 | 0.728 | 0.8 / 2.3 | 0.0001 |
| minilm_lora_r8 | 0.767 ± 0.016 | – | 0.767 ± 0.014 | 0.711 ± 0.005 | 83.0 / 114.9 | 0.0046 |
| ollama:llama3.2:3b | 0.215 | [0.14, 0.28] | 0.250 | – | 3,541.4 / 4,568.5 | 0.1901 |
| ollama:qwen3.5:2b | 0.430 | [0.34, 0.51] | 0.458 | – | 7,663.0 / 8,951.5 | 0.4166 |

Not run: `gemini:gemini-2.5-flash`, `groq:llama-3.3-70b-versatile`. The client code is in `prayog/llm.py`; each needs a free API key.
Use `notebooks/hosted_models_colab.ipynb` or set the key and run `python experiments/model_selection/run.py --part llm`.

**Fine-tuning beat prompting, and plain TF-IDF was as good as fine-tuning.**

- With 1,200 labelled complaints, both trained systems beat both prompted ones by a wide margin: about 0.77 against 0.43, whose interval stops at 0.51.
- **TF-IDF + logistic regression is the pick here.** It matched LoRA on the shared rows (0.776 against 0.767 ± 0.016), was slightly ahead on all
  600 (0.728 against 0.711 ± 0.005), trained in about a second and answers in under a millisecond.
- Llama put 88 of the 120 complaints in the first category listed, which points to a bias towards the first option.

| Choose | When | What you give up |
|---|---|---|
| TF-IDF + logistic regression | you have labels and the categories are stable | wording it has not seen; needs retraining for a new category |
| LoRA on a small encoder | wording varies more, or you have more data; not shown to help here | about 100 times the latency, and a training step |
| Prompted small open model | you have no labels yet | much lower accuracy, and seconds per request |
| Prompted hosted model | not measured here | unknown until it is run |

## Limitations
- The label is the issue the consumer picked in a form. Many complaints fit two categories, so no system can get close to 100%.
- Two small local LLMs say nothing about large hosted ones, which is the comparison still missing.
- Zero-shot, one prompt, one run. Few-shot examples or another category order would change the LLM numbers.
- Other programs were using the laptop during some runs, so read the latencies as rough. The gaps between systems are far larger than that noise.
- Latency is for one laptop CPU, one request at a time. A GPU would shrink the gap a lot.
