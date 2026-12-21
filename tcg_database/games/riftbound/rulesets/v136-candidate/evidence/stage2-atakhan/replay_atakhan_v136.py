"""使用只读的 V136 归档运行 Atakhan 的公开回放"""

import unittest
from unittest.mock import patch

from tests import test_riftbound_paid_unit_group as fixtures


def _main() -> int:
    read_only_archive = fixtures.pinned_archive

    def use_v136(case: unittest.TestCase, _generation: int):
        return read_only_archive(case, 136)

    cases = (
        "test_atakhan_lists_each_printed_donor_price_and_can_skip",
        "test_atakhan_defender_chooses_on_resolution_and_never_targets_the_victim",
    )
    suite = unittest.TestSuite(
        fixtures.PublishedPaidUnitGroupTests(name) for name in cases
    )
    with patch.object(fixtures, "pinned_archive", use_v136):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(_main())
