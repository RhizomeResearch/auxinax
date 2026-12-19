"""Common fixtures for executable documentation and scripts."""

import socket

import pytest


@pytest.fixture
def offline_examples(monkeypatch, tmp_path):
    def deny_network(*args, **kwargs):
        pytest.fail("A published example attempted a network connection")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
