"""Static checks for the agent skill and Claude Code plugin manifests (agentskills.io spec)."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _frontmatter(path):
    text = path.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, f"{path} has no YAML frontmatter"
    fm = {}
    for line in m.group(1).splitlines():
        if line and not line.startswith(" ") and ":" in line:
            k, v = line.split(":", 1)
            fm[k.strip()] = v.strip()
    return fm


def test_skill_frontmatter_follows_spec():
    for skill in (ROOT / "skills").iterdir():
        fm = _frontmatter(skill / "SKILL.md")
        name = fm["name"]
        assert name == skill.name
        assert 1 <= len(name) <= 64 and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
        assert 1 <= len(fm["description"]) <= 1024
        if "compatibility" in fm:
            assert len(fm["compatibility"]) <= 500
        assert len((skill / "SKILL.md").read_text(encoding="utf-8").splitlines()) < 500


def test_plugin_and_marketplace_manifests():
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", plugin["name"])
    assert {"name", "owner", "plugins"} <= market.keys() and market["owner"]["name"]
    entry = market["plugins"][0]
    assert entry["name"] == plugin["name"] and entry["source"].startswith("./")
    cmd = ROOT / "commands" / "eeg-adapt-check.md"
    assert "description" in _frontmatter(cmd)


def test_github_description_length():
    d = (ROOT / "docs" / "github-description.txt").read_text(encoding="utf-8").strip()
    assert 0 < len(d) < 350
