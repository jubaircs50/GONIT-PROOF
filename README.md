# GONIT-PROOF v2.1 & BanglaProcessBench

A SymPy-based step verifier for Bengali and LaTeX math solutions, along with **BanglaProcessBench** (a 100-problem human-audited sample from `kawchar85/Bangla-Math`).

![Verifier ablation and step breakdown](results/figures/fig1_ablation_evolution.png)

## What this repo does

Most Bengali math benchmarks only check the final boxed answer. When reading through `kawchar85/Bangla-Math` (1,455 problems), I noticed many solutions reach the right final answer with broken intermediate steps.

This project tests how far a zero-training symbolic verifier (`SymPy`) can go on Bengali/LaTeX solutions:

- `v1`: simple Regex + Python AST arithmetic checker
- `v2`: first SymPy prototype (higher coverage, but 703 flagged rows with many parser false alarms)
- `v2.1`: fixed 5 parser issues (clause splitting, LaTeX `floor`/`binom`, multi-variable definitions, solution-set disjointness, and subscript guards)

## Main results

### 1. Full dataset audit (`kawchar85/Bangla-Math`, N = 1,455)

| Version | Row Coverage (%) | Flagged Rows | Flagged Rate (%) |
| :--- | :---: | :---: | :---: |
| v1 (Regex + AST) | 60.14 | 531 | 36.49 |
| v2 (Naive SymPy) | 78.01 | 703 | 48.32 |
| v2.1 (Hardened SymPy) | 80.82 | 451 | 31.00 |

Out of 12,884 steps checked by `v2.1`: 4,112 were verified correct, 2,502 were tracked definitions/equations, 4,191 were unparseable prose, and 2,079 were flagged (`1,195` algebraic step drift, `828` arithmetic errors, `56` algebraic identity errors).

### 2. Human audit (`BanglaProcessBench`, N = 100)

I manually checked 100 solutions line-by-line (50 flagged by `v2.1`, 50 unflagged):
- 60 correct
- 23 right final answer, wrong or incomplete reasoning
- 17 wrong answer or missing problem info/diagram

| Verifier | Precision (%) | Recall (%) | F1 (%) | Accuracy (%) | Cohen's kappa |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v1 (Regex + AST) | 47.73 | 52.50 | 50.00 | 58.00 | 0.1393 |
| v2.1 (Hardened SymPy) | 38.00 | 47.50 | 42.22 | 48.00 | -0.0400 |

Pure symbolic checking still over-flags multi-case Olympiad algebra (31 false positives) and misses incomplete proofs or missing figures (21 false negatives).

### 3. Qwen2.5-3B Best-of-3 and LLM-as-a-Judge

- **Best-of-3 reranking (`v2.1`):** 20.0% -> 24.0% (+4.0 pp) on a 25-problem shorter slice; 0.0% -> 0.0% on a 20-problem Olympiad slice.
- **LLM-as-a-Judge agreement (N = 24):** `v1` agrees 70.83% (kappa = 0.3636); `v2.1` agrees 58.33% (kappa = 0.1667).

![Human audit and Best-of-3 reranking](results/figures/fig2_human_audit_and_reranking.png)

## Files

- `src/gonit_proof_v21.py` - verifier code
- `app/hf_space_app.py` - Gradio demo app
- `data/BanglaProcessBench/bangla_process_bench_100_audit.csv` - 100 human-audited rows
- `notebooks/GONIT_PROOF_v2.1_Complete_Kaggle.ipynb` - Kaggle GPU notebook
- `results/` - CSV/JSON logs and plots
- `paper/GONIT_PROOF_Preprint.pdf` - 4-page technical report

## Quick start

```bash
pip install -r requirements.txt
python app/hf_space_app.py
```

## License

MIT License. See [LICENSE](LICENSE).

## Citation

If you use GONIT-PROOF or BanglaProcessBench in your work, please cite:

- **DOI:** [10.5281/zenodo.24725248](https://doi.org/10.5281/zenodo.24725248)
