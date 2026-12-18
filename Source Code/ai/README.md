# AI Project Estimation Copilot

Run these commands from `Source Code` with Python 3.12 and an activated virtual environment.
For CPU-only Linux, install PyTorch from its CPU index first to avoid GPU dependencies.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
cp -n .env.example .env
python -m ai.ingest
python -m unittest ai.test_copilot
python app.py
```

Set `FLASK_SECRET_KEY` to a persistent random value in the environment or local
`.env` (generate one with `python -c "import secrets; print(secrets.token_hex(32))"`).
The fallback changes each process start, invalidating previous sessions.
Set `OPENAI_API_KEY` for generated answers. Without it or on an API error the
panel displays local results. Never commit secrets. The original app creates
demo users on a fresh database. Change demo credentials before exposing it.

The first ingestion downloads sentence-transformers/all-MiniLM-L6-v2 from
Hugging Face. For offline use, place a local Sentence Transformers export
(including the tokenizer and pooling configuration) under
`instance/all-MiniLM-L6-v2/` before ingestion. The model and Chroma index
stay under ignored `instance/`. Rerun ingestion after CSV updates.
To index notes, run `python -m ai.ingest notes.txt design.pdf`.
This replaces the separate notes collection. Notes are not sent to OpenAI
or included among the three project matches. PDFs need a text layer.

Sign in, submit a prediction, then choose **Estimate Breakdown** or ask a question.
Each message uses the saved estimate as its starting point. Examples include
“What if I change project size to 600?”, “What if I switch to Python/Django?”
and “Can 8 developers finish in 12 months?”. Staffing and deadline checks
compare constraints with model output bands. They cannot predict an alternative
cost from headcount alone. The local agent recognizes explicit form choices
and numeric constraints. It does not execute generated code.

Authenticated `POST /ask` accepts JSON such as
`{"prediction_id": 1, "question": "Why is the cost so high?"}` and returns
`{"answer": "..."}`. It reads only the caller's prediction. Chat and scenarios
are not saved. With a key, the question, project features, estimates and
selected tool results go to OpenAI with response storage disabled. Project
names and account details are excluded unless typed into the question.
