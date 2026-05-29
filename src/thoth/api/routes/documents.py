from __future__ import annotations

from fastapi import APIRouter, HTTPException

from thoth.api.deps import get_indexer, get_pipeline
from thoth.ingestion.indexer import INDEX_NAME, create_index
from thoth.models import IngestResponse

router = APIRouter()


@router.post("/documents/ingest", response_model=IngestResponse)
async def ingest_document(source: str):
    pipeline = get_pipeline()
    try:
        result = pipeline.run(source)
        return IngestResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    indexer = get_indexer()
    deleted = indexer.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted"}


@router.post("/index/create")
async def recreate_index():
    create_index(force=True)
    return {"status": "created", "index": INDEX_NAME}
