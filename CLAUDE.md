## Agent skills

- Issues: GitHub Issues (`ArtCouteau/specflow-solver`), labels `ready-for-agent` and `ready-for-human`. See `docs/agents/issue-tracker.md`.
- Domain: glossary in `GLOSSARY.md`, notation in `NOTATION.md`, decisions in `docs/adr/` (one short paragraph per ADR). Read them before writing specs or tickets, use the glossary's terms exactly, follow the conventions of the notation, and ask before contradicting an ADR.

## Code

- Coding standards: `CODING_STANDARDS.md`. Read it before writing or reviewing Python.
- Checks: the pre-commit hooks (`.pre-commit-config.yaml`) mirror CI; tests run on push.
- When a check seems to need a comment, a `# noqa` or a `# type: ignore`, stop and ask.
