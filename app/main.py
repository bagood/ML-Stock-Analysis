from fastapi import FastAPI

from app.routers.item import router as item_router
from app.routers.technical import router as technical_router
from app.routers.recommendation import router as recommendation_router

app = FastAPI(title="Structured FastAPI Architecture")

app.include_router(item_router)
app.include_router(recommendation_router)
app.include_router(technical_router)


@app.get("/", response_model=None)
def read_root() -> dict[str, str]:
    """
    Return the API welcome message and direct clients to the Swagger UI.

    \f

    Args:
        None.

    Returns:
        dict[str, str]: A mapping containing the welcome message.
    """
    return {
        "message": "Welcome to the structured FastAPI App. Go to /docs for the API swagger."
    }
