# QuantumPINN

QIST4320 Project 3: Quantum Physics-Informed Neural Networks (QPINN) with PennyLane and PyTorch.

## Requirements
- Linux, macOS, or WSL on Windows
- [uv](https://docs.astral.sh/uv/) to manage Python and dependencies
- git and a GitHub account with access to this repo

## Setup
1. Install uv if you don't have it:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
2. Log in to GitHub (once):
   ```bash
   sudo apt install gh && gh auth login   # GitHub.com → HTTPS → browser
   ```
3. Clone the repo and install everything:
   ```bash
   git clone https://github.com/loridelotto/QuantumPINN.git
   cd QuantumPINN
   uv sync
   ```
   `uv sync` creates `.venv` with the same Python version and the same packages for everyone, using `uv.lock`.

## Usage
```bash
uv run python script.py      # run a script inside the project environment
uv add package-name          # add a dependency (commit pyproject.toml and uv.lock)
```
In VS Code, select the `.venv/bin/python` interpreter.

## Git workflow
```bash
git pull                          # before you start
git checkout -b feature-name      # work on your own branch
git add . && git commit -m "..."
git push -u origin feature-name   # then open a Pull Request on GitHub
```
Don't commit `.venv/`. It's already in `.gitignore`.