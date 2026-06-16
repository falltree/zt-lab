from abc import ABC, abstractmethod
from typing import Optional


class BasePipeline(ABC):
    name: str = ""
    layer: str = ""
    description: str = ""

    @abstractmethod
    def run(self, **kwargs) -> bool:
        raise NotImplementedError

    @abstractmethod
    def validate_prerequisites(self) -> bool:
        raise NotImplementedError

    def get_info(self) -> dict:
        return {
            "name": self.name,
            "layer": self.layer,
            "description": self.description,
            "class": self.__class__.__name__,
        }
