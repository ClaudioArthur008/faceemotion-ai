from fastapi import FastAPI

from app.api.routes import app as api_app

app: FastAPI = api_app
