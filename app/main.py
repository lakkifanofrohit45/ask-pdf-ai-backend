
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.api.chat_routes import router as chat_router


# Create FastAPI application
app = FastAPI(
    title="Ask PDF AI",
    description="AI-powered PDF question answering and General AI Chat",
    version="1.2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)


# Configure CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://ask-lakki-ai.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# Register API routes
app.include_router(router)
app.include_router(chat_router)


# Root endpoint
@app.get("/", tags=["Application"])
def home():
    return {
        "message": "Welcome to Ask PDF AI!",
        "version": app.version
    }


# Health check endpoint
@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "UP",
        "application": "ASK-PDF-GEN-AI"
    }


# Readiness endpoint
@app.get("/health/ready", tags=["Health"])
def readiness_check():
    return {
        "status": "READY",
        "application": "ASK-PDF-GEN-AI"
    }
