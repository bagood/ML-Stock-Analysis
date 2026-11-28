from typing import Optional
from dataclasses import dataclass


@dataclass
class ItemModel:
    id: int
    name: str
    description: Optional[str] = None
    price: float = 0.0
