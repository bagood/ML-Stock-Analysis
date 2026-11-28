from typing import List, Optional

from app.models.item import ItemModel


class ItemRepository:
    """
    Simulates a database interaction layer.
    """

    def __init__(self: "ItemRepository") -> None:
        """
        Initialize the in-memory item store and start assigning IDs at one.

        Args:
            self (ItemRepository): The instance handling the operation.

        Returns:
            None: No value. The instance is initialized in place.
        """
        self._db = {}
        self._current_id = 1

    def create(self: "ItemRepository", item: ItemModel) -> ItemModel:
        """
        Assign the next identifier and save the item in memory.

        Args:
            self (ItemRepository): The instance handling the operation.
            item (ItemModel): Item instance to update and save.

        Returns:
            ItemModel: The stored item with its assigned identifier.
        """
        item.id = self._current_id
        self._db[self._current_id] = item
        self._current_id += 1
        return item

    def get_by_id(self: "ItemRepository", item_id: int) -> Optional[ItemModel]:
        """
        Look up an item in the in-memory store.

        Args:
            self (ItemRepository): The instance handling the operation.
            item_id (int): Identifier of the item to look up.

        Returns:
            Optional[ItemModel]: The requested item, or None if the identifier is absent.
        """
        return self._db.get(item_id)

    def get_all(self: "ItemRepository") -> List[ItemModel]:
        """
        Read all items in insertion order.

        Args:
            self (ItemRepository): The instance handling the operation.

        Returns:
            List[ItemModel]: The stored items, or an empty list if the store is empty.
        """
        return list(self._db.values())
