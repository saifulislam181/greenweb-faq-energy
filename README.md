# Energy and carbon of a retrieval-first FAQ chatbot (GreenWeb 2027 short paper)

Measurement and analysis scripts for the paper "Retrieval-First, LLM-Fallback: Energy and Carbon
Measurements for a University FAQ Chatbot" (Md. Saiful Islam). The chatbot is an independent student
project, not an official University of South Wales service.

## What is here

| File | Purpose |
|---|---|
| `energy_eval.py` | Runs questions through answering modes, samples GPU board power (NVML, or `nvidia-smi` as fallback) and logs latency, net energy and token counts. |
| `analyze_energy.py` | Summarises the results per mode and converts energy to operational carbon (grid intensity is an input). |
| `keyword_matcher.py` | The keyword FAQ matcher from the paper (difflib similarity >= 0.70, else word overlap >= 0.25). |
| `test_set_template.csv` | Column format of the test set (three example rows, delete them). |

## What is not here

- The knowledge base (FAQ file). It was partly scraped from the University of South Wales FAQ page and
  partly written by hand, and is not released.
- The test-set questions and gold answers, and the grading sheets.
- The Flask chatbot app. Modes that call the app (`keyword`, `hybrid_local`) expect an HTTP endpoint
  `POST /chat` taking JSON `{"message": ..., "mode": ...}` and returning `{"reply": ..., "source": ...}`
  where `source` starts with `faq` for a retrieval hit. `local_only` needs only Ollama.

## Answering modes

- `keyword`: keyword matching against the FAQ questions only.
- `local_only`: every question goes to a local LLM through Ollama (llama3.1:8b, temperature 0, seed 0, no retrieved context).
- `hybrid_local`: keyword match first; if there is no match, the same local LLM answers.

## Requirements

Python 3, `pynvml` and `requests` (or `nvidia-smi` on the PATH), an NVIDIA GPU, and Ollama with the
model pulled. Close other GPU applications and note the clocks and power mode before a run.

## Run (all local)

```
python energy_eval.py --questions test_set.csv --modes keyword hybrid_local local_only \
     --ollama-model <name> --repeats 3 --batch --out results_energy_batch.csv
python analyze_energy.py --results results_energy_batch.csv --grid-gco2-kwh 126 \
     --embodied-kg <value> --lifetime-queries <assumption> --second-life-share 0
```

`--batch` runs all questions of a mode back to back and divides the energy by the number of
questions; use it for absolute figures. The NVML power reading averages over a short window, so
per-question runs of 1 to 2 s under-report energy.

## Limits to keep in mind

- Only GPU board energy is measured: no CPU, memory, power-supply losses or cloud calls.
- One GPU (RTX 3070), one model, one knowledge base of 38 entries.
- The carbon figure uses an annual-average UK grid intensity (126 gCO2/kWh for 2025, Carbon Brief)
  and covers operational carbon only.
