from dataclasses import replace

from centre.serve import listen_addresses
from conftest import make_config


def test_listen_addresses_default_to_loopback_only(tmp_path):
    config = replace(make_config(tmp_path), port=8300)
    assert listen_addresses(config) == "127.0.0.1:8300"


def test_listen_addresses_add_the_extra_bind_after_loopback(tmp_path):
    config = replace(make_config(tmp_path), port=8301, bind_extra="10.0.0.5")
    assert listen_addresses(config) == "127.0.0.1:8301 10.0.0.5:8301"
