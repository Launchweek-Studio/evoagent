# evoagent/agent/prompts.py
MODE_DIRECTIVES = {
    "draft": (
        "Build a complete solution from scratch. Explore the repo and the visible "
        "tests before you write code."
    ),
    "refine": (
        "Improve the parent solution. Read its notes first: they record what was "
        "tried and what was observed. Choose your own scope: debug, refactor or extend."
    ),
    "rewrite": (
        "This lineage has stalled. Rewrite {hot_file} from its public interface: keep "
        "signatures and the behaviour the regression tests cover, discard the internals "
        "and implement them fresh. Read the parent's notes so you do not repeat its approach."
    ),
    "crossover": (
        "Combine the two parents below. Each comes with its notes and its diff from the "
        "common ancestor. Keep what each does best, and say in your notes which parts "
        "came from which parent."
    ),
}

RUNG_MESSAGES = {
    "DIAGNOSE": (
        "STOP EDITING. You have hit the same failure repeatedly or made no progress. "
        "For the next steps only read code, read logs and run a minimal reproduction. "
        "Then write a short root-cause diagnosis that says whether the idea is wrong or "
        "the execution is wrong, before you change any file."
    ),
    "REWRITE": (
        "Patching is not converging. Rewrite {hot_file} from its public interface "
        "instead of patching it: keep function signatures and the behaviour the "
        "regression tests cover, replace the internals, then run the visible tests."
    ),
    "SUBMIT": (
        "Stop and call submit now with your best workspace state. In notes, record what "
        "you tried, what failed and your best guess at why, so the next worker starts "
        "from your findings."
    ),
}
