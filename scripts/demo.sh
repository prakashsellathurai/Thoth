#!/usr/bin/env bash
set -euo pipefail

echo "=== Thoth Demo ==="

echo ""
echo "1. Starting Elasticsearch..."
docker-compose up -d elasticsearch
echo "   Waiting for ES to be ready..."
until curl -s http://localhost:9200 > /dev/null 2>&1; do
    sleep 2
done
echo "   Elasticsearch is ready."

echo ""
echo "2. Creating index..."
thoth index recreate

echo ""
echo "3. Ingesting demo documents..."
for doc in data/demo/*.md; do
    echo "   Ingesting: $doc"
    thoth ingest "$doc"
done

echo ""
echo "4. Running sample search..."
thoth search "What is RAG and how does it work?" --top-k 3

echo ""
echo "5. Running RAG query..."
curl -s -X POST http://localhost:8000/api/rag \
    -H "Content-Type: application/json" \
    -d '{"query": "What is hybrid search?", "top_k": 3}' | python3 -m json.tool

echo ""
echo "6. Running evaluation..."
thoth evaluate data/sample_queries.jsonl --compare

echo ""
echo "=== Demo Complete ==="
