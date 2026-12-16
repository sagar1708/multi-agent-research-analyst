"""Run the deterministic evaluation harness and print the report.

Usage (from the project root):

    python run_eval.py
"""

from research_analyst.eval.harness import format_report, run_evaluation

if __name__ == "__main__":
    print(format_report(run_evaluation()))
