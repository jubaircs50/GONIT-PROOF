import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import gradio as gr
import pandas as pd
from gonit_proof_v21 import verify_solution_v21

def audit_bangla_math(question, solution, reference_answer):
    ref = reference_answer.strip() if reference_answer and reference_answer.strip() else None
    res = verify_solution_v21(solution, reference_answer=ref)
    summary = (
        f"**Status:** `{res['row_status']}` | "
        f"**Verified Steps:** {res['correct_equation_count']}/{res['parsed_equation_count']} | "
        f"**Errors:** {res['incorrect_equation_count']} | "
        f"**Error Types:** `{res['error_types']}`"
    )
    df = pd.DataFrame(res["checks"]) if res["checks"] else pd.DataFrame([{"message": "No checkable step found."}])
    return summary, df

demo = gr.Interface(
    fn=audit_bangla_math,
    inputs=[
        gr.Textbox(label="Bengali Math Question", lines=2, value="২ক + ৪ = ১০ হলে ক এর মান কত?"),
        gr.Textbox(label="Candidate Step-by-Step Solution", lines=6, value="২ক + ৪ = ১০\n২ক = ৮\nক = ৪"),
        gr.Textbox(label="Reference Final Answer (optional)", lines=1, value="৩"),
    ],
    outputs=[gr.Markdown(label="Verification Summary"), gr.Dataframe(label="Step-by-Step Symbolic Audit")],
    title="GONIT-PROOF v2.1 — Neuro-Symbolic Bengali Math Step Verifier",
    description="Audits Bengali & LaTeX mathematical reasoning steps using SymPy symbolic verification.",
)

if __name__ == "__main__":
    demo.launch()
