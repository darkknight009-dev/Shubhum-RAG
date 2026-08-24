# SQLite ValveBot

This is an isolated SQLite and chat implementation. It does not import the
existing JSON chatbot or extraction package.

## Setup and import

```bash
python -m virtualenv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m sqlite_valvebot.importer ../first_five_extractions.json
```

## Start the UI

```bash
streamlit run src/sqlite_valvebot/chat_ui.py
```

Every user-generated SQL statement and its parameters are printed in the
terminal immediately before SQLite executes it.

