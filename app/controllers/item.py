from typing import List
from fastapi import HTTPException

from app.services.item import ItemService
from app.schemas.item import ItemCreate, ItemResponse


class ItemController:
    """
    Handles HTTP-specific logic, extracting request data, calling service, and preparing response.
    """

    def __init__(self: "ItemController", service: ItemService) -> None:
        """
        Store the service used to process item requests.

        Args:
            self (ItemController): The instance handling the operation.
            service (ItemService): Service that creates and retrieves items.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.service = service

    def create_item(self: "ItemController", item_data: ItemCreate) -> ItemResponse:
        """
        Create an item and serialize it for the HTTP response.

        Args:
            self (ItemController): The instance handling the operation.
            item_data (ItemCreate): Validated request body for the item.

        Returns:
            ItemResponse: The saved item and its assigned identifier.
        """
        created_item = self.service.create_item(item_data)
        return ItemResponse(**created_item.__dict__)

    def get_item(self: "ItemController", item_id: int) -> ItemResponse:
        """
        Fetch one item and raise HTTP 404 if it is absent.

        Args:
            self (ItemController): The instance handling the operation.
            item_id (int): Identifier of the item to look up.

        Returns:
            ItemResponse: The matching item formatted for the HTTP response.
        """
        item = self.service.get_item(item_id)
        if not item:
            raise HTTPException(status_code=404, detail="Item not found")
        return ItemResponse(**item.__dict__)

    def get_items(self: "ItemController") -> List[ItemResponse]:
        """
        Serialize all stored items for the HTTP response.

        Args:
            self (ItemController): The instance handling the operation.

        Returns:
            List[ItemResponse]: The stored items, or an empty list if there are none.
        """
        items = self.service.get_items()
        return [ItemResponse(**item.__dict__) for item in items]
