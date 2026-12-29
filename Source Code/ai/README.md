# Estimation Copilot

Start with the [setup instructions](../../README.md). Run commands below from Source Code with the virtual environment active.

## Search modes

The default local mode uses scikit-learn hashing vectors and Chroma cosine search. It matches words without downloading model weights. For semantic search install `python -m pip install -r requirements-semantic.txt`, set RETRIEVAL_MODE=minilm in .env, and run `python -m ai.ingest knowledge/guide.md`. This downloads all-MiniLM-L6-v2 on first ingestion. An existing Sentence Transformers export under instance/all-MiniLM-L6-v2 also works. Restart Flask after changing modes. Each mode uses a separate index.

Run `python -m ai.ingest knowledge/guide.md notes.txt design.pdf` with your own approved paths. Supplying documents replaces the shared notes collection. Omitting paths refreshes only CSV examples. Scanned PDFs need OCR first. Chunks contain up to 135 words with 25 words of overlap within each page. Source names and page numbers accompany matches. All signed-in users can see indexed excerpts. Never index confidential employee notes or account records.

The agent selects tools by question patterns. It reranks the closest project candidates by matching the four categories and penalising each 250 size units of difference as one mismatch. If Chroma is missing, it compares all CSV rows directly. Project IDs refer to the one-based CSV data row at ingestion. Task reviews are computed locally from authorised SQLite records. Scenarios use the current predictor and never write to the database.

## Optional language generation

Set OPENAI_API_KEY locally, choose OPENAI_MODEL and restart. With a key, the question, input features, prediction bands and selected project examples may go to OpenAI with storage disabled. The agent excludes account data, task reports and project names unless you type them yourself. Guide excerpts remain local unless SHARE_NOTES_WITH_LLM=true. They are appended to the answer locally either way. Requests may incur API charges. On an API failure or missing key, the app formats a local summary. Set AI_ENABLED=false to hide the panel and disable POST /ask.

Each question is independent. POST /ask requires a signed-in session, form CSRF token in X-CSRFToken, and JSON containing prediction_id and question. Questions are limited to 1,000 characters. The prediction must belong to the signed-in user. Generated prose is advisory. Refer to the original result cards for exact model bands.
