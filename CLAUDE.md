# CLAUDE.md

Organization standards (Python/Poetry, testing, Docker/Flask deployment, secrets, infrastructure
hosts, LM Studio, code style, git) live in `/home/scott/Working/CLAUDE.md`, which Claude loads
automatically for every project under `~/Working`. This file holds only what differs for this project.

## Project-specific

- **Code still targets the retired Ollama server.** `llms/extractors.py`, `utils/pdf_content.py`,
  the tests and `pyproject.toml` reference Ollama (`192.168.1.90:11434`), which no longer exists.
  New or changed LLM code should use LM Studio (see the `local-llm` skill); migrate the existing
  calls when touching them.
