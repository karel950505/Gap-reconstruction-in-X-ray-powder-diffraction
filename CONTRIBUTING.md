# Contributing

Thanks for your interest in improving `gap-reconstruction`.

## Development setup

```bash
git clone https://github.com/karel950505/Gap-reconstruction-in-X-ray-powder-diffraction.git
cd Gap-reconstruction-in-X-ray-powder-diffraction
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"
```

## Before opening a pull request

Run the same checks as CI:

```bash
ruff check .
mypy gap
pytest
```

- Add tests for new behaviour and bug fixes (`tests/`).
- Keep functions documented with NumPy-style docstrings.
- Keep changes focused; avoid unrelated reformatting.
- Do not commit generated artefacts (`__pycache__/`, `.ipynb_checkpoints/`,
  caches, or virtual environments).

## Reporting bugs / requesting features

Use the GitHub issue tracker. For security issues, follow `SECURITY.md`
instead of opening a public issue.

## License

By contributing, you agree that your contributions are licensed under the
MIT License (see `LICENSE`).
