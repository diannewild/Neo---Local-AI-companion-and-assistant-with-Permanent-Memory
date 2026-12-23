import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeChat, FakeEmbedder, FakeKeyring  # noqa: E402

from neo.config import load_config  # noqa: E402
from neo.keys import KeyStore  # noqa: E402
from neo.service import NeoService  # noqa: E402


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("NEO_HOME", str(tmp_path / "neohome"))
    for var in ("NEO_CLOUD_API_KEY", "NEO_CLOUD_API_ORIGIN", "NEO_VECTOR_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path / "neohome"


@pytest.fixture
def make_svc(home):
    created = []

    def factory(chat=None, embedder=None, keyring=None, hooks=None, env=None):
        cfg = load_config()
        svc = NeoService(cfg, chat or FakeChat(), embedder or FakeEmbedder(),
                         keys=KeyStore(keyring_module=keyring or FakeKeyring()) if env is None
                         else KeyStore(env=env, disable_keyring=True),
                         consolidation_hooks=hooks)
        created.append(svc)
        return svc

    yield factory
    for s in created:
        s.close()


@pytest.fixture
def svc(make_svc):
    return make_svc()
