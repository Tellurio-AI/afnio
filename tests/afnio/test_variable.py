import os

import pytest_asyncio

import afnio as hf
from afnio.tellurio import login


class TestVariableWithScalarData:
    @pytest_asyncio.fixture(autouse=True)
    async def login(self):
        """
        Test the login function with real HTTP and WebSocket connections.
        """
        api_key = os.getenv("TEST_ACCOUNT_API_KEY", "valid_api_key")
        login(api_key=api_key)

    def test_create_variable(self):
        var = hf.Variable(data="abc", role="short variable", requires_grad=True)
        assert var.variable_id is not None
