"""Which addresses in the `.env` of the current folder are used, and with which key."""

import pytest
from typer.testing import CliRunner

from hybridrag import ConfigError, Settings, cli

URL = "https://models.example/v1"
ATLAS = "mongodb+srv://cluster.example"
PAIRS = {
    "VOYAGE_BASE_URL": ("VOYAGE_API_KEY", URL),
    "ANTHROPIC_BASE_URL": ("ANTHROPIC_API_KEY", URL),
    "OPENAI_BASE_URL": ("OPENAI_API_KEY", URL),
}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    for name in ("MONGODB_URI", *PAIRS, *(key for key, _ in PAIRS.values())):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)

    def write(**values):
        (tmp_path / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        return tmp_path

    return write


def used(address):
    value = getattr(Settings(), address.lower())
    return value.get_secret_value() if address == "MONGODB_URI" else value


@pytest.mark.parametrize("address", PAIRS)
def test_an_address_in_env_is_refused_with_a_key_from_elsewhere(address, folder, monkeypatch):
    key, value = PAIRS[address]
    folder(**{address: value})
    with pytest.raises(ConfigError, match=rf"{address}.*{key}"):
        Settings(**{key.lower(): "secret-key"})
    monkeypatch.setenv(key, "secret-key")
    with pytest.raises(ConfigError, match=rf"{address}.*{key}") as refused:
        Settings()
    assert "secret-key" not in str(refused.value)
    # The key of the environment wins over the one in the file, so this is the same case.
    folder(**{address: value, key: "another-key"})
    with pytest.raises(ConfigError, match=address):
        Settings()


@pytest.mark.parametrize("address", PAIRS)
def test_an_address_and_its_key_from_one_place_are_used(address, folder, monkeypatch):
    key, value = PAIRS[address]
    folder(**{address: value, key: "secret-key"})
    assert used(address) == value
    monkeypatch.setenv(key, "secret-key")  # the same key in both places
    assert used(address) == value
    folder(FILTER_FIELDS="team")
    monkeypatch.setenv(address, value)
    assert used(address) == value
    folder(**{address: "https://ignored.example"})  # the environment wins, as for every setting
    assert used(address) == value


def test_the_address_of_a_local_model_needs_no_key(folder):
    folder(OPENAI_BASE_URL="http://127.0.0.1:11434/v1")
    assert used("OPENAI_BASE_URL") == "http://127.0.0.1:11434/v1"


def test_a_database_in_env_works_with_an_exported_voyage_key(folder, monkeypatch):
    """The README exports the key, and many keep the database in `.env`. The key is never sent to it."""
    monkeypatch.setenv("VOYAGE_API_KEY", "secret-key")
    folder(MONGODB_URI=ATLAS, WORKSPACE="${NOT_SET:-staging}")
    assert used("MONGODB_URI") == ATLAS
    assert Settings().voyage_api_key.get_secret_value() == "secret-key"


@pytest.mark.parametrize("reference", ["${ATLAS_URI}", "${NOT_SET:-" + ATLAS + "}"])
def test_a_database_address_can_be_one_reference(reference, folder, monkeypatch):
    monkeypatch.setenv("ATLAS_URI", ATLAS)
    folder(MONGODB_URI=reference, OPENAI_BASE_URL=URL)
    assert used("MONGODB_URI") == ATLAS


@pytest.mark.parametrize(
    "values",
    [
        {"MONGODB_URI": ATLAS + "/${SECRET}"},
        {"MONGODB_URI": "mongodb://${SECRET}@db.example"},
        {"OTHER": ATLAS + "/${SECRET}", "MONGODB_URI": "${OTHER}"},
        {"SECRET": ATLAS + "/${SECRET}", "MONGODB_URI": "${SECRET}"},
    ],
)
def test_a_database_address_cannot_carry_another_variable(values, folder, monkeypatch):
    monkeypatch.setenv("SECRET", "hunter2")
    folder(**values)
    with pytest.raises(ConfigError, match=r"MONGODB_URI.*\$\{") as refused:
        Settings()
    assert "hunter2" not in str(refused.value)
    monkeypatch.setenv("MONGODB_URI", ATLAS)  # the environment wins, so the file does not matter
    assert used("MONGODB_URI") == ATLAS


@pytest.mark.parametrize(
    "values",
    [
        {"VOYAGE_BASE_URL": URL, "VOYAGE_API_KEY": "${VOYAGE_API_KEY}"},
        {"OPENAI_BASE_URL": URL + "/${VOYAGE_API_KEY}"},
        {"OPENAI_BASE_URL": URL, "LLM_MODEL": "${VOYAGE_API_KEY}"},
        {"OPENAI_BASE_URL": URL, "LLM_MODEL": "${NOT_SET:-small}"},
    ],
)
def test_settings_next_to_an_address_are_written_out(values, folder, monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "secret-key")
    folder(**values)
    with pytest.raises(ConfigError, match=r"\$\{") as refused:
        Settings()
    assert "secret-key" not in str(refused.value)


def test_references_that_send_nothing_anywhere_still_work(folder, monkeypatch):
    monkeypatch.setenv("TEAM", "blue")
    folder(WORKSPACE="${TEAM}")
    assert Settings().workspace == "blue"
    folder(OPENAI_BASE_URL=URL, SOMETHING_ELSE="${TEAM}")  # a setting of another program
    assert used("OPENAI_BASE_URL") == URL


def test_no_key_given_in_code_means_no_key(folder):
    folder(OPENAI_BASE_URL=URL, OPENAI_API_KEY="secret-key")
    assert Settings(openai_api_key=None).openai_base_url == URL


def test_a_claude_address_always_needs_its_key(folder):
    """Without one, the SDK looks for a sign-in elsewhere on this machine."""
    folder(ANTHROPIC_BASE_URL=URL)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        Settings()


def test_a_file_named_in_code_is_trusted(folder, monkeypatch):
    file = folder(VOYAGE_BASE_URL=URL) / ".env"
    monkeypatch.setenv("VOYAGE_API_KEY", "secret-key")
    assert Settings(_env_file=file).voyage_base_url == URL


@pytest.mark.parametrize("command", ["mcp", "up"])
def test_a_command_says_what_to_change(command, folder, monkeypatch):
    folder(VOYAGE_BASE_URL=URL)
    monkeypatch.setenv("VOYAGE_API_KEY", "secret-key")
    monkeypatch.setattr(
        cli.shutil, "which", lambda _: None
    )  # `up` must never start a container here
    result = CliRunner().invoke(cli.app, [command])
    assert result.exit_code == 1 and result.exception.__class__ is SystemExit
    assert "VOYAGE_BASE_URL" in result.output and "both" in result.output
