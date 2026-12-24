# Contributing

Bug reports, focused pull requests, and improvements to documentation are welcome.

Before opening a pull request:

1. Install the pinned dependencies with `python -m pip install -e .`.
2. Run `python -m pytest`.
3. Run the dataset checker against a local dataset when changing data loading.
4. Keep datasets, model weights, caches, and training outputs out of commits.

Please include a concise description of the behavior changed and the checks you ran.
