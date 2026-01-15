from fastapi import FastAPI 
from app.routes import auth , images , jobs , similar_products
from app.database import Base,engine
from fastapi.staticfiles import StaticFiles

Base.metadata.create_all(bind=engine)
app = FastAPI()

@app.get("/")
def root():
    return {"message" : "hello"}

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

app.include_router(auth.router,prefix="/auth",tags=["Auth"])
app.include_router(images.router,prefix="/images",tags=["Images"])
app.include_router(jobs.router,prefix="/jobs",tags=["Jobs"])
app.include_router(similar_products.router,prefix="/similar_products",tags=["SimilarProducts"])