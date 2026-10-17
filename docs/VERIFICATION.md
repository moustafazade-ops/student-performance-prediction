# Executed verification

Reference verification date: 2026-10-17. All runs use synthetic data only.

- Inspected existing Git repository: empty; no prior source or project instructions found.
- Generated and validated 1,200 artificial rows; executed all 12 model/experiment combinations, training-only tuning, permutation importance and learning curves.
- Executed notebook in a fresh kernel and validated its notebook schema; all code cells ran without error.
- Compared notebook and CLI metric tables: exact equality.
- Automated tests: 9 passed; rerun in a fresh pinned virtual environment: 9 passed.
- Installed pinned dependencies in a clean Python 3.12 virtual environment and installed this project in editable mode using the documented command.
- Executed the 160-row CLI smoke command in that environment, including model export and PDF/PNG figures.
- Re-executed the complete notebook using the clean environment.
- Compiled Python sources; visually inspected the model-comparison figure.

The GitHub Actions workflow is provided but was not run on GitHub. No remote push, publication or deployment was performed. No real-data model validation has been performed. Network access was used only for installing Python dependencies; the research pipeline is local. This managed environment required writable Matplotlib/Jupyter cache directories and permission for the local Jupyter kernel sockets; these runtime restrictions do not change the research code.
