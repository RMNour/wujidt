from fastapi import FastAPI 
from app.routes import auth
from app.database import Base,engine

Base.metadata.create_all(bind=engine)
app = FastAPI()

@app.get("/")
def root():
    return {"message" : "hello"}

app.include_router(auth.router,prefix="/auth",tags=["Auth"])