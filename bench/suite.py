"""Run the whole test suite on the GPU at hand and record the counts."""

import pytest

from bench.common import Rows


class Count:
    def __init__(self):
        self.n, self.bad = {}, []

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.n[report.outcome] = self.n.get(report.outcome, 0) + 1
            if report.failed:
                self.bad.append(report.nodeid)


def run():
    c = Count()
    code = int(pytest.main(["-q", "--maxfail=15", "--tb=short", "-p", "no:cacheprovider", "tests"], plugins=[c]))
    if code:
        raise AssertionError(f"{c.n} {c.bad}")
    return c.n


R = Rows()
R.run(dict(suite="tests"), run)
print("failed rows:", R.failed)
