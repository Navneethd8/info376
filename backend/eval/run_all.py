"""Run every evaluation and write metrics + plots to backend/eval/results.

Run from backend:  python -m eval.run_all
"""

import sys

from eval import eval_projections, eval_recommendations, eval_retrieval


def main() -> None:
    for module, argv in (
        (eval_retrieval, []),
        (eval_projections, []),
        (eval_recommendations, []),
        (eval_recommendations, ["--strict", "--trade-weeks"]),
    ):
        print(f"\n=== {module.__name__} {' '.join(argv)} ===")
        sys.argv = [module.__name__, *argv]
        module.main()


if __name__ == "__main__":
    main()
