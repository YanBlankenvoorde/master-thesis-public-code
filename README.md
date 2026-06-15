# JADS Agent Demo

This is the standalone code submission for the agentic stakeholder-system
demonstration. It contains only the Streamlit web application and the agent
components needed to run it locally.

It intentionally does **not** contain:

- the public personal website or FastAPI application;
- authentication, usernames, or passwords;
- Yan's Mistral API key;
- Docker, VPS, Nginx, GitHub Actions, or deployment configuration;
- production data or previously learned changes.

## What the application demonstrates

The demo combines:

1. Markdown knowledge files under `knowledge/`;
2. Markdown task skills under `skills/`;
3. deterministic skill selection;
4. Mistral tool calls for retrieval and maintenance;
5. a visible tool-call trail;
6. proposed knowledge or skill changes shown as a diff;
7. explicit approval or rejection before a file is changed;
8. reuse of approved changes in later answers.

Runtime changes are stored in `.thesis_chat_data/`. The baseline files in
`knowledge/` and `skills/` remain unchanged, so the Reset button can restore
the original demonstration.

## Requirements

- Python 3.11, 3.12, or 3.13
- A personal Mistral API key

The easiest setup uses [uv](https://docs.astral.sh/uv/).

## Run with uv

Open a terminal in this directory and run:

```powershell
uv sync --frozen
uv run streamlit run app.py
```

Streamlit opens the application in a browser. Enter your own Mistral API key
in the sidebar. The key is kept in the running Streamlit session and is not
written to a project file.

You may alternatively provide it before starting:

```powershell
$env:MISTRAL_API_KEY="your-key"
uv run streamlit run app.py
```

On macOS or Linux:

```bash
export MISTRAL_API_KEY="your-key"
uv run streamlit run app.py
```

## Run without uv

Create a virtual environment and install the two dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install "streamlit>=1.45,<2" "mistralai>=2.4.9"
.\.venv\Scripts\streamlit run app.py
```

On macOS or Linux, activate or call `.venv/bin/streamlit` instead.

## Suggested demonstration

1. Ask: `Draft an email to my professor asking for thesis feedback.`
2. Give durable feedback: `From now on, keep professor emails under 120 words.`
3. Inspect the proposed skill-file diff.
4. Select **Approve**.
5. Ask for another professor email.
6. Open the `read_skill` tool call and verify that the maintained instruction
   is present and applied.

The same loop works for local knowledge. For example, provide a supervisor
name, approve the proposed change to `knowledge/local_context.md`, and ask a
later question that requires that name.

## Project structure

```text
app.py                 Streamlit user interface
thesis_chat/           Agent, retrieval, content, and persistence code
knowledge/             Baseline maintained knowledge
skills/                Baseline maintained task instructions
static/favicon.svg     Browser icon
pyproject.toml         Minimal Python dependencies
uv.lock                Locked dependency versions
```

## Data and reset behavior

The application creates `.thesis_chat_data/` on first launch. Approved changes
and the audit log are stored there. Delete that directory or use the Reset
button to return to the included baseline.

Do not place API keys directly in the Python source or commit them to version
control.
