import xml.etree.ElementTree as ET
from pathlib import Path


def test_architecture_svg_parses_and_has_ip_plan():
    p = Path(__file__).parents[1] / "docs" / "architecture.svg"
    ET.parse(p)
    text = p.read_text(encoding="utf-8")
    for s in ("10.10.0.0/24", "10.20.0.0/24", "10.30.0.0/24", ".254"):
        assert s in text
