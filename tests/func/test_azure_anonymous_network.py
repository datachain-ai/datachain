import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATACHAIN_TEST_NETWORK"),
    reason="reads a real public container; set DATACHAIN_TEST_NETWORK=1",
)

READ = """
import json, datachain as dc
session = dc.Session.get(
    client_config={
        "account_name": "azureopendatastorage",
        "exclude_managed_identity_credential": True,
        "exclude_workload_identity_credential": True,
        "exclude_shared_token_cache_credential": True,
        "exclude_visual_studio_code_credential": True,
        "exclude_powershell_credential": True,
        "exclude_developer_cli_credential": True,
        "exclude_interactive_browser_credential": True,
        "exclude_broker_credential": True,
    }
)
prefixes = []
for path in ["t10k-labels-idx1-ubyte.gz", "train-labels-idx1-ubyte.gz"]:
    f = dc.File(source="az://mnist", path=path)
    f._set_stream(session.catalog)
    assert session.catalog.get_client(f.source).fs.anon
    prefixes.append(f.read_bytes(2).hex())
print(json.dumps(prefixes))
"""


def test_public_container_reads_without_credentials(tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("AZURE_", "IDENTITY_", "MSI_", "IMDS_", "FSSPEC_"))
        and k != "AZD_CONFIG_DIR"
    }
    env |= {
        "DATACHAIN_ROOT_DIR": str(tmp_path),
        "AZURE_CONFIG_DIR": str(tmp_path / "azure"),
        "AZD_CONFIG_DIR": str(tmp_path / "azd"),
        "FSSPEC_CONFIG_DIR": str(tmp_path / "fsspec"),
        "PATH": "",
    }
    env["HOME"] = str(tmp_path)
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", READ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == ["1f8b", "1f8b"]
