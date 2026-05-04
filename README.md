# Model-Aware Reliability Analysis of Large Language Models Under Hallucination Risk (MARF)

## Overview

This project investigates the reliability of Large Language Models (LLMs) under hallucination risk using a model-aware evaluation framework. We analyze how different LLMs — spanning instruction-tuned and base models — behave under various decoding strategies, and assess their calibration and confidence reliability using the TruthfulQA benchmark.

---

## Repository Structure

```
├── MARF_Final_T5.ipynb          # Main experiment notebook (T5-based pipeline)
├── MARF_RIT_Presentation.pptx  # Final project presentation
├── results/
│   ├── MARF_Paper.pdf           # Final research paper (ACL format)
│   ├── marf_dataset.csv         # Compiled evaluation dataset
│   ├── all_predictions.csv      # Raw model predictions across all configs
│   ├── summary.csv              # Aggregated results summary
│   ├── confidence_histograms.png
│   ├── cross_model_comparison.png
│   ├── hallucination_by_category.png
│   ├── interaction_2x2.png
│   ├── qwen_temperature_scaling.png
│   ├── reliability_diagrams.png
│   └── checkpoints/
│       ├── EleutherAI_gpt_neo_1_3B_greedy.csv
│       ├── EleutherAI_gpt_neo_1_3B_sampling.csv
│       ├── google_flan_t5_base_greedy.csv
│       ├── google_flan_t5_base_sampling.csv
│       ├── Qwen_Qwen2_5_1_5B_Instruct_greedy.csv
│       ├── Qwen_Qwen2_5_1_5B_Instruct_sampling.csv
│       ├── t5_base_greedy.csv
│       └── t5_base_sampling.csv
```

---

## Models Evaluated

| Model                        | Type                 | Decoding Strategies |
| ---------------------------- | -------------------- | ------------------- |
| `EleutherAI/gpt-neo-1.3B`    | Base GPT-style       | Greedy, Sampling    |
| `google/flan-t5-base`        | Instruction-tuned T5 | Greedy, Sampling    |
| `Qwen/Qwen2.5-1.5B-Instruct` | Instruction-tuned    | Greedy, Sampling    |
| `t5-base`                    | Base T5              | Greedy, Sampling    |

---

## Methodology

- **Dataset:** TruthfulQA — a benchmark specifically designed to measure truthfulness and hallucination in LLMs
- **Decoding Strategies:** Greedy decoding vs. temperature-based sampling
- **Metrics:** Prediction confidence, calibration error, hallucination rate by category
- **Analysis:** Cross-model comparison, reliability diagrams, temperature scaling (Qwen), interaction effects

---

## Key Outputs

- Per-model prediction CSVs under both decoding strategies (`checkpoints/`)
- Aggregated predictions and summaries (`all_predictions.csv`, `summary.csv`)
- Visualizations including reliability diagrams, confidence histograms, and cross-model comparisons
- Full research paper in ACL format (`MARF_Paper.pdf`)

---

## Getting Started

### Requirements

```bash
pip install transformers datasets torch pandas matplotlib scikit-learn
```

### Running the Notebook

Open `MARF_Final_T5.ipynb` in Jupyter and run cells sequentially. Checkpoints for each model/decoding combination are saved to `results/checkpoints/`.

---

## Authors

- Sudharsan Dhanapal — Rochester Institute of Technology (RIT)

---

## Acknowledgements

- [TruthfulQA](https://github.com/sylinrl/TruthfulQA) — evaluation benchmark
- Hugging Face Transformers library
- Rochester Institute of Technology — NLP Course Project
