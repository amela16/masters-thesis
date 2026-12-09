# AGENTS.md

## General Guidelines

1. No em-dashes.
1. Few comments, one-line docstrings. Comment why, never what.
1. YAGNI.
1. Elegance: short, flat, obvious. Pure functions, early returns.
1. No mentioning of you (the agent), me (the developer).
9. Always use angular commit messages: conventionalcommits.org. Enforce in CI
1. Semantic releases
1. Follow CLI guidelines: clig.dev
1. Before PRs: squash WIP-like commits into a minimal semantically meaningful
   sequence of commits
1. Tests: fast, preferably end-to-end with coverage
1. CI: mutation testing at night, vulnerability scanning 
1. Github banners test coverage, security, documentation
1. Automatic documentation generation
1. Make sure CI goes green & branch is mergable without hacks
1. Install tools mentioned here if not available

## Python Projects

1. Use uv
1. Use type hints except for variable assignments. Model data with pydantic, at
   least dataclasses, no bare dicts, `Any`, `# type: ignore` and similar hacks
if possible at all.
1. Pre-commit: ruff, mypy
1. CI: everything in pre-commit plus all tests, 
1. Docstrings: google style if used at all, enforced in pre-commit
1. Tests: pytest, pytest-cov
1. Safety: Bandit
