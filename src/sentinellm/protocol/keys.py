"""Key storage abstractions for ASP message signing."""

from __future__ import annotations

import json
import os
import uuid
from abc import ABC, abstractmethod
from pathlib import Path


class KeyStore(ABC):
    """Abstract key store interface (HSM/Vault-ready)."""

    @abstractmethod
    def get_current_key(self) -> tuple[str, bytes]:
        """Return (key_id, key_bytes) for the active signing key."""

    @abstractmethod
    def rotate(self) -> tuple[str, bytes]:
        """Generate and activate a new key; return (key_id, key_bytes)."""

    @abstractmethod
    def get_key_by_id(self, key_id: str) -> bytes | None:
        """Retrieve a key by its ID, or None if unknown."""

    @abstractmethod
    def list_key_ids(self) -> list[str]:
        """List all known key IDs."""


class FileKeyStore(KeyStore):
    """Persist keys as JSON on the filesystem."""

    def __init__(self, store_path: Path | str) -> None:
        self._path = Path(store_path)
        self._current: str = ""
        self._keys: dict[str, bytes] = {}
        if self._path.exists():
            self._load()
        else:
            self.rotate()

    # -- public ---------------------------------------------------------------

    def get_current_key(self) -> tuple[str, bytes]:
        return self._current, self._keys[self._current]

    def rotate(self) -> tuple[str, bytes]:
        key_id = str(uuid.uuid4())
        key_bytes = os.urandom(32)
        self._keys[key_id] = key_bytes
        self._current = key_id
        self._save()
        return key_id, key_bytes

    def get_key_by_id(self, key_id: str) -> bytes | None:
        return self._keys.get(key_id)

    def list_key_ids(self) -> list[str]:
        return list(self._keys)

    # -- persistence ----------------------------------------------------------

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "current": self._current,
            "keys": {k: v.hex() for k, v in self._keys.items()},
        }
        self._path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load(self) -> None:
        data = json.loads(self._path.read_text(encoding="utf-8"))
        self._current = data["current"]
        self._keys = {k: bytes.fromhex(v) for k, v in data["keys"].items()}


class MemoryKeyStore(KeyStore):
    """In-memory key store for testing."""

    def __init__(self) -> None:
        self._current: str = ""
        self._keys: dict[str, bytes] = {}

    def get_current_key(self) -> tuple[str, bytes]:
        if not self._current:
            raise RuntimeError("No key available; call rotate() first")
        return self._current, self._keys[self._current]

    def rotate(self) -> tuple[str, bytes]:
        key_id = str(uuid.uuid4())
        key_bytes = os.urandom(32)
        self._keys[key_id] = key_bytes
        self._current = key_id
        return key_id, key_bytes

    def get_key_by_id(self, key_id: str) -> bytes | None:
        return self._keys.get(key_id)

    def list_key_ids(self) -> list[str]:
        return list(self._keys)
