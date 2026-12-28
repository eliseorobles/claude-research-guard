"""Record test identities inside one disposable test process. No Guard imports."""
from pathlib import Path
import json
import sys


_path = Path(__file__).with_suffix(".json")
_results = []
_incomplete = False


def _write():
    with _path.open("x", encoding="utf-8") as stream:
        json.dump(None if _incomplete else _results, stream)


# pytest loads this file as a plugin under a per-check name.
def pytest_collectreport(report):
    global _incomplete
    if report.failed:
        _incomplete = True


def pytest_runtest_logreport(report):
    global _incomplete
    if report.when != "call":
        if report.failed:
            _incomplete = True
    elif not report.skipped and not hasattr(report, "wasxfail"):
        _results.append((report.nodeid, report.outcome))


def pytest_sessionfinish():
    _write()


if __name__ == "__main__":
    # Import the standard runner in isolation before exposing the project.
    import unittest

    class Result(unittest.TextTestResult):
        def addSuccess(self, test):
            super().addSuccess(test)
            _results.append((test.id(), "passed"))

        def addFailure(self, test, err):
            super().addFailure(test, err)
            _results.append((test.id(), "failed"))

    class Runner(unittest.TextTestRunner):
        resultclass = Result

        def run(self, test):
            global _incomplete
            result = super().run(test)
            # Import/setup errors, unexpected successes and failing subtests
            # cannot be matched reliably to a passing method.
            _incomplete = bool(result.errors or result.unexpectedSuccesses or
                               len(result.failures) != sum(status == "failed" for _, status in _results))
            _write()
            return result

    sys.path.insert(0, str(Path.cwd()))
    unittest.main(module=None, argv=["python -m unittest", *sys.argv[1:]], testRunner=Runner)
