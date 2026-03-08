from fastapi import FastAPI 
from app.routes import auth , images , jobs , similar_products , similar_search ,share, map
from app.database import Base,engine,init_db
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager

Base.metadata.create_all(bind=engine)
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    
    print("Pre-loading CLIP model in backend...")
    from app.services.embedding import _load_model
    _load_model()
    print("CLIP model ready in backend! ✅")
    
    yield
    
app = FastAPI(lifespan=lifespan)
    
@app.get("/")
def root():
    return {"message" : "hello"}

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

app.include_router(auth.router,prefix="/auth",tags=["Auth"])
app.include_router(images.router,prefix="/images",tags=["Images"])
app.include_router(jobs.router,prefix="/jobs",tags=["Jobs"])
app.include_router(similar_products.router,prefix="/similar_products",tags=["SimilarProducts"])
app.include_router(similar_search.router,prefix="/search",tags=["SimilarObjects"])
app.include_router(share.router, prefix="/share", tags=["Share"])
app.include_router(map.router, prefix="/map", tags=["Map"])