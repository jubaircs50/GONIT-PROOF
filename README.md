# GONIT-PROOF v2.1 & BanglaProcessBench

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SymPy](https://img.shields.io/badge/Symbolic-SymPy-3B5526)](https://www.sympy.org/)
[![Gradio Demo](https://img.shields.io/badge/Demo-Gradio-F97316)](app/hf_space_app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**GONIT-PROOF v2.1** is a zero-training neuro-symbolic step verifier for Bengali & LaTeX mathematical reasoning, paired with **BanglaProcessBench** — a 100-problem human-audited step-verification benchmark derived from `kawchar85/Bangla-Math`.

![GONIT-PROOF v2.1 Ablation and Step Audit](results/figures/fig1_ablation_evolution.png)

## Key Empirical Findings

1. **Symbolic Verifier Evolution ($N=1,455$ problems, $12,884$ steps):** Hardening SymPy (`v2.1`) raises row verification coverage from **60.14%** (`v1` Regex+AST) to **80.82%** (+20.69 pp) while cutting **252 false-positive flags** compared to naive SymPy (`v2`: 703 -> `v2.1`: 451 flagged rows, including 425 `RIGHT_ANSWER_WRONG_REASONING` cases).
2. **BanglaProcessBench Human Audit ($N=100$):** Line-by-line manual auditing reveals that **40%** of sampled solutions contain genuine flaws (**23%** right answer with wrong/incomplete reasoning; **17%** wrong answer or insufficient information). Against human ground truth, pure symbolic checkers show modest precision (`v1`: 47.73% Precision, 50.00% F1, $\kappa=0.1393$; `v2.1`: 38.00% Precision, 42.22% F1, $\kappa=-0.0400$), diagnosing why hybrid symbolic + LLM verification is essential for Olympiad prose.
3. **LLM-as-a-Judge & Best-of-3 Reranking (`Qwen/Qwen2.5-3B-Instruct`):** On an easier short-CoT slice ($N=25$), `v2.1` Best-of-3 reranking lifts accuracy from **20.0%** to **24.0%** (+4.0 pp), while Olympiad problems ($N=20$) remain at 0.0%. Across $N=24$ LLM-as-a-Judge audits, `v1` achieves **70.83% agreement** ($\kappa=0.3636$) and `v2.1` achieves **58.33% agreement** ($\kappa=0.1667$).

![Human Audit and Best-of-3 Reranking](results/figures/fig2_human_audit_and_reranking.png)

## Summary Tables

### 1. Dataset-Scale Ablation (`kawchar85/Bangla-Math`, $N=1,455$)
| Verifier Version | Row Coverage (%) | Flagged Rows | Flagged Rate (%) |
| :--- | :---: | :---: | :---: |
| GONIT-PROOF v1 (Regex+AST) | 60.14 | 531 | 36.49 |
| GONIT-PROOF v2 (Naive SymPy) | 78.01 | 703 | 48.32 |
| **GONIT-PROOF v2.1 (Hardened SymPy)** | **80.82** | **451** | **31.00** |

### 2. BanglaProcessBench Human Audit ($N=100$: 60 Correct, 23 Weak Reasoning, 17 Wrong/Incomplete)
| Verifier | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 (Regex+AST)** | **47.73** | **52.50** | **50.00** | **58.00** | **0.1393** |
| v2.1 (Hardened SymPy) | 38.00 | 47.50 | 42.22 | 48.00 | -0.0400 |

## Repository Structure

```text
GONIT-PROOF/
├── src/gonit_proof_v21.py                     # Core Bengali-LaTeX SymPy verifier
├── app/hf_space_app.py                        # Gradio web app (Hugging Face Spaces ready)
├── data/BanglaProcessBench/
│   └── bangla_process_bench_100_audit.csv     # 100-problem human-audited benchmark
├── notebooks/
│   └── GONIT_PROOF_v2.1_Complete_Kaggle.ipynb # Full reproducible Kaggle GPU notebook
├── results/
│   ├── research_results_summary.json          # Dataset-scale ablation summary
│   ├── human_audit_metrics.json               # Human audit, LLM-judge & Best-of-3 metrics
│   ├── llm_judge_results.csv                  # Qwen2.5-3B LLM-as-a-Judge outputs (N=24)
│   ├── v21_row_level_results.csv              # Row-level audit across all 1,455 problems
│   ├── v21_step_level_results.csv             # All 12,884 symbolic step checks
│   ├── v21_flagged_examples.csv               # All 451 flagged solutions
│   └── figures/                               # Publication-ready 300-DPI figures
├── paper/
│   ├── GONIT_PROOF_Preprint.pdf               # 4-page 2-column LaTeX preprint
│   └── GONIT_PROOF_Preprint.tex               # Full LaTeX source
├── requirements.txt
└── LICENSE
```

## Quickstart

```bash
pip install -r requirements.txt
python app/hf_space_app.py
```

## License
Released under the [MIT License](LICENSE).
