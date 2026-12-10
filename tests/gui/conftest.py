import pytest


@pytest.fixture(autouse=True)
def _qt_application(qapp):
    return qapp
