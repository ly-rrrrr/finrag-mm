from fastapi import APIRouter

from app.api.routes import auth, conversations, documents, health, knowledge_bases

api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(knowledge_bases.router)
api_router.include_router(documents.router)
api_router.include_router(conversations.router)
