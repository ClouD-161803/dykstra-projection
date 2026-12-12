# AGENTS.md

- This is research code behind a paper, not a library. `dykstra/` is a package only so that its modules import each other by absolute name, and a public API does not exist.
- Do not restore the folders `Books & Articles/` or `Application/`. They are gitignored, and they are in the folder `../materials/` beside the checkout on the machine of the author. Cite from the bibliography of the paper, never add a PDF.
- Python is pinned to `>=3.10,<3.14` in the file `pyproject.toml`. Never run the code under 3.14 or outside the virtual environment `.venv`.
- A plain `uv sync` removes the benchmark group, so always sync with `uv sync --group benchmark`.
- Run the tests from the repository root, since plain `pytest` does not find the package.
- Never commit. Stage with `git add` and hand back a suggested message.
- The author writes the CI himself, to learn it. Explain, verify, and review it. Never write the workflow file or change repository settings, and keep any draft back until he has written his own.
- Never call a Dykstra output "the projection" without the number of cycles that produced it.
- Fix a bug by writing the regression test first.
- If a journal is available to you, journal the session with the project name `dykstra-projection`.

Verify: `.venv/bin/python -m unittest discover -s tests`
