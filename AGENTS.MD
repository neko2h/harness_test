# Repository guide

This repository contains a Python terminal agent with a Textual interface and a plain terminal fallback. Run it from the repository root with `python3 main.py`. Install project dependencies from `requirements.txt`.

- Keep changes in the normal CLI and Textual entry points working together. Put shared agent behavior in `core/`.
- Keep new interface labels, local command feedback, and tool diagnostics available in Russian and English through `core/localization.py`. Preserve the original language of model replies, conversation history, and external command output.
- Keep tool calls behind the existing approval flow. Bash runs inside Bubblewrap in the active project directory. PyPI access is a separate permission.
- Preserve compatibility with existing conversation JSON when changing persistence. Keep local credentials, `.settings/`, and `state/` out of Git.
- Run `.venv/bin/python -m unittest discover -s tests -v` and `git diff --check` before submitting changes. Use Textual's `run_test()` for interface tests and scripted model replies or mocked API responses for offline verification. The live Bubblewrap and Unix socket smoke tests require host support for those features.
