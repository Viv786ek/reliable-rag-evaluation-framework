CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS raglab_settings (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    embedding_id text NOT NULL
);

CREATE TABLE IF NOT EXISTS raglab_documents (
    id text PRIMARY KEY,
    title text NOT NULL,
    body text NOT NULL,
    embedding vector(384) NOT NULL,
    search_text tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(title, '') || ' ' || coalesce(body, ''))
    ) STORED
);
CREATE INDEX IF NOT EXISTS raglab_documents_search_idx ON raglab_documents USING gin(search_text);
CREATE INDEX IF NOT EXISTS raglab_documents_vector_idx ON raglab_documents USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS raglab_feedback (
    id uuid PRIMARY KEY,
    question text NOT NULL,
    answer text NOT NULL,
    rating integer NOT NULL CHECK (rating BETWEEN 1 AND 5),
    notes text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now(),
    reviewed boolean NOT NULL DEFAULT false
);
