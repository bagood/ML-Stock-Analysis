from typing import List
from fastapi import APIRouter, Depends

from app.services.item import ItemService
from app.controllers.item import ItemController
from app.repositories.item import ItemRepository
from app.schemas.item import ItemCreate, ItemResponse

router = APIRouter(prefix="/items", tags=["items"])


def get_item_repository() -> ItemRepository:
    """
    Provide the item repository for FastAPI dependency injection.

    Args:
        None.

    Returns:
        ItemRepository: The shared in-memory repository.
    """
    if not hasattr(get_item_repository, "repo"):
        get_item_repository.repo = ItemRepository()
    return get_item_repository.repo


def get_item_service(
    repo: ItemRepository = Depends(get_item_repository),
) -> ItemService:
    """
    Build the item service using the injected repository.

    Args:
        repo (ItemRepository): Repository supplied by the default FastAPI dependency.

    Returns:
        ItemService: A service instance for the request.
    """
    return ItemService(repo)


def get_item_controller(
    service: ItemService = Depends(get_item_service),
) -> ItemController:
    """
    Build the item controller using the injected service.

    Args:
        service (ItemService): Service supplied by the default FastAPI dependency.

    Returns:
        ItemController: A controller instance for the request.
    """
    return ItemController(service)


@router.post("/", response_model=ItemResponse)
def create_item(
    item: ItemCreate, controller: ItemController = Depends(get_item_controller)
) -> ItemResponse:
    """
    Create an item from the POST request body.

    \f

    Args:
        item (ItemCreate): Validated fields for the new item.
        controller (ItemController): Controller supplied by the default FastAPI dependency.

    Returns:
        ItemResponse: The saved item and its assigned identifier.
    """
    return controller.create_item(item)


@router.get("/{item_id}", response_model=ItemResponse)
def get_item(
    item_id: int, controller: ItemController = Depends(get_item_controller)
) -> ItemResponse:
    """
    Return an item by its path identifier.

    \f

    Args:
        item_id (int): Identifier of the item to look up.
        controller (ItemController): Controller supplied by the default FastAPI dependency.

    Returns:
        ItemResponse: The requested item if it exists.
    """
    return controller.get_item(item_id)


@router.get("/", response_model=List[ItemResponse])
def get_items(
    controller: ItemController = Depends(get_item_controller),
) -> List[ItemResponse]:
    """
    List the items in the repository.

    \f

    Args:
        controller (ItemController): Controller supplied by the default FastAPI dependency.

    Returns:
        List[ItemResponse]: The stored items, or an empty list if there are none.
    """
    return controller.get_items()
