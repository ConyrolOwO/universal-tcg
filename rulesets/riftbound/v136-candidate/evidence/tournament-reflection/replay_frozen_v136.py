"""复放冻结 V136 上 Mirror Image、Deceiver 与 Reflection 的复制交互。"""

import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import test_riftbound_v136_completion as completion
from tests.riftbound_public_goldens import pinned_archive

SNAPSHOT = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f"
RELEASE = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9"
TEST = "test_mirror_image_keeper_of_masks_and_deceiver_copy_layer"


def _v136(case, generation):
    connection, release = pinned_archive(case, generation)
    row = connection.execute(
        "SELECT snapshot_id FROM effect_program_releases WHERE release_id = ?",
        (release,),
    ).fetchone()
    case.assertEqual((release, row[0]), (RELEASE, SNAPSHOT))
    return connection, release


def _main():
    suite = unittest.TestSuite([completion.PublishedRiftboundV136CompletionTests(TEST)])
    with patch.object(completion, "pinned_archive", _v136):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    module = Path(completion.__file__)
    digest = hashlib.sha256(module.read_bytes()).hexdigest()
    receipt = {
        "source_release": RELEASE,
        "snapshot": SNAPSHOT,
        "database_mode": "SQLite mode=ro",
        "replay": Path(__file__).name,
        "tests_run": result.testsRun,
        "tests_passed": 1,
        "cases": [
            {
                "card": f"riftbound:{card}",
                "testcase": TEST,
                "original_fixture": module.name,
                "original_test_sha256": digest,
                "result": "ok",
            }
            for card in ("mirror-image", "deceiver", "reflection")
        ],
    }
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
