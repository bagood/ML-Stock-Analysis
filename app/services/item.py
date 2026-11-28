from typing import List, Optional

from app.models.item import ItemModel
from app.schemas.item import ItemCreate
from app.repositories.item import ItemRepository


class ItemService:
    """
    Handles the core business logic.
    """

    def __init__(self: "ItemService", repository: ItemRepository) -> None:
        """
        Store the repository used for item operations.

        Args:
            self (ItemService): The instance handling the operation.
            repository (ItemRepository): Item storage repository.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self.repository = repository

    def create_item(self: "ItemService", data: ItemCreate) -> ItemModel:
        """
        Build an item from the request and persist it.

        Args:
            self (ItemService): The instance handling the operation.
            data (ItemCreate): Validated fields used to create the item.

        Returns:
            ItemModel: The item with its repository-assigned identifier.
        """
        item = ItemModel(
            id=0, name=data.name, description=data.description, price=data.price
        )
        return self.repository.create(item)

    def get_item(self: "ItemService", item_id: int) -> Optional[ItemModel]:
        """
        Retrieve the item with the supplied identifier.

        Args:
            self (ItemService): The instance handling the operation.
            item_id (int): Identifier of the item to look up.

        Returns:
            Optional[ItemModel]: The requested item, or None if the identifier is absent.
        """
        return self.repository.get_by_id(item_id)

    def get_items(self: "ItemService") -> List[ItemModel]:
        """
        Retrieve all items from the repository.

        Args:
            self (ItemService): The instance handling the operation.

        Returns:
            List[ItemModel]: The stored items, or an empty list if there are none.
        """
        return self.repository.get_all()
