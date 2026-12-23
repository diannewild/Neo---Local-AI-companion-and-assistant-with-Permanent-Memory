"""Subprocess used by the crash tests: runs a consolidation that blocks at a
given stage (after_claim / in_commit) so the parent can SIGKILL it there."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fakes import FakeChat, FakeEmbedder, FakeKeyring  # noqa: E402

from neo.config import load_config  # noqa: E402
from neo.keys import KeyStore  # noqa: E402
from neo.service import NeoService  # noqa: E402

stage, ready = sys.argv[1], Path(sys.argv[2])


def block(run_id):
    ready.write_text(str(run_id))
    time.sleep(120)


svc = NeoService(load_config(), FakeChat(), FakeEmbedder(), keys=KeyStore(keyring_module=FakeKeyring()),
                 consolidation_hooks={stage: block})
svc.consolidate("manual")
print("finished without being killed")
