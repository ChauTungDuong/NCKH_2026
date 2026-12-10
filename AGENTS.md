# Rules for AI coding agents (Claude Code, Codex, Copilot, ...)

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [README.md](README.md) first.

## Commits and pull requests
- **Never add AI attribution**: no `Co-Authored-By:` trailer naming an agent or a vendor, no
  "Generated with ..." line, in commit messages or PR descriptions. The commit author is the
  GitHub user who runs the agent, and only that user.
- Do not change `git config user.name/user.email`; use the user's own identity.
- Commit messages in English, Conventional Commits (`feat`, `fix`, `docs`, `exp`, `refactor`).
- Only commit/push when the user asks. Never force-push `main`.
- `.githooks/commit-msg` rejects agent trailers. Do not bypass it (`--no-verify`).

## Code
- Stay inside the owner's folder (see `.github/CODEOWNERS`). Do not edit `faceguard/core/interfaces.py`
  or the server API unless the task says so.
- Follow the data contracts in `faceguard/core/interfaces.py`. No hard-coded thresholds or paths:
  use `configs/default.yaml`.
- Never commit data, real face images, or model weights.
- Before finishing run: `ruff check .`, `ruff format --check .`, `pytest -q`.
