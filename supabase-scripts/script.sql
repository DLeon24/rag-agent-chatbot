-- Enable the pgvector extension to work with embedding vectors
create extension if not exists vector;

-- 1. Table to store documents
create table if not exists documents_langchain_sales_assistant (
  id uuid primary key,
  content text,
  metadata jsonb,
  -- 1536 dimensions for OpenAI 'text-embedding-ada-002'
  embedding vector(1536)
);

-- (Optional but recommended) Drop the old function if it exists with the old name
drop function if exists match_documents_langchain_sales_assistant(vector, int, jsonb);

-- 2. Function to search documents by vector similarity
create or replace function match_documents_langchain_sales_assistant (
  query_embedding vector(1536),
  match_count int default 10,
  filter jsonb default '{}'
) returns table (
  id uuid,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
begin
  -- Ensure match_count is at least 1
  if match_count < 1 then
    match_count := 1;
  end if;

  return query
  select
    d.id,
    d.content,
    d.metadata,
    1 - (d.embedding <=> query_embedding) as similarity
  from documents_langchain_sales_assistant d
  where (filter = '{}'::jsonb or d.metadata @> filter)
  order by d.embedding <=> query_embedding
  limit match_count;
end;
$$;
