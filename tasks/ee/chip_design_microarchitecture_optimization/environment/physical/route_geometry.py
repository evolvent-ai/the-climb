"""Generate the proposed independent GDS routing-geometry checks from pinned LEF.

This supplementary scope is paired with all native detailed-router checks.
It is a QC scope candidate until its complete-flow pilot and release manifest
are frozen. It is not the full ASAP7 design-rule manual.
"""

from pathlib import Path
import hashlib
import re
import xml.etree.ElementTree as ET


LEF_SHA256 = "7694bf4f8ef2f9745e4579f454788a0cf048e8605320f32d1d83ec540ed4ca41"
METALS = (19, 20, 30, 40, 50, 60, 70, 80, 90)
CUTS = (21, 25, 35, 45, 55, 65, 75, 85)


def categories(rules: dict) -> list[str]:
    names = []
    for name, values in rules.items():
        names.append(f"{name}.BASE.WIDTH")
        if "base_spacing_um" in values:
            names.append(f"{name}.BASE.SPACE")
        if name.startswith("V"):
            names.extend((f"{name}.INSIDE.LOWER", f"{name}.INSIDE.UPPER"))
    return sorted(names)


def rules_from_lef(path: Path) -> dict:
    if hashlib.sha256(path.read_bytes()).hexdigest() != LEF_SHA256:
        raise ValueError("The routing-geometry scope requires the frozen ASAP7 technology LEF")
    text = path.read_text()
    blocks = dict(re.findall(r'^LAYER\s+(\w+)\s*\n(.*?)^END \1\s*$', text, re.M | re.S))
    rules = {}
    for index in range(1, 10):
        body = blocks[f'M{index}']
        width = re.search(r'^\s*WIDTH ([0-9.]+)\s*;', body, re.M)
        spacing = re.search(r'^\s*SPACING ([0-9.]+)\s*;', body, re.M)
        if width is None:
            raise ValueError('Missing routing width')
        if spacing is None:
            # M8/M9 use a PRL table. Its smallest-width row is uniformly 40 nm.
            if index not in (8, 9) or not re.search(
                    r'WIDTH 0\.0 0\.04 0\.04 0\.04 0\.04\s*\n', body):
                raise ValueError('Unexpected routing spacing table')
            base_spacing = 0.04
        else:
            base_spacing = float(spacing[1])
        rules[f'M{index}'] = {'width_um': float(width[1]), 'base_spacing_um': base_spacing}
    for index in range(1, 9):
        body = blocks[f'V{index}']
        width = re.search(r'^\s*WIDTH ([0-9.]+)\s*;', body, re.M)
        if width is None:
            width = re.search(r'^\s*CUTCLASS (?:Vx|V3) WIDTH ([0-9.]+) LENGTH', body, re.M)
        if width is None:
            raise ValueError('Missing cut width')
        rules[f'V{index}'] = {'width_um': float(width[1])}
        spacing = re.search(r'^\s*SPACING ([0-9.]+)\s*;', body, re.M)
        if spacing is not None:
            rules[f'V{index}']['base_spacing_um'] = float(spacing[1])
        # V3--V6 spacing depends on CUTCLASS tables. Do not invent a scalar.
    return rules


def write_deck(path: Path, rules: dict, *, threads: int = 2) -> None:
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("KLayout threads must be in [1, 8]")
    lines = ['source($in_gds)', 'report("ASAP7 LEF base geometry diagnostic", $report_file)',
             f'threads({threads})', 'tiles(100.um)', 'tile_borders(1.um)']
    for prefix, layers in (('M', METALS), ('V', CUTS)):
        for index, gds_layer in enumerate(layers, 1):
            name, layer = f'{prefix}{index}', f'{prefix.lower()}{index}'
            lines.append(f'{layer} = input({gds_layer}, 0)')
            lines.append(f'{layer}.width({rules[name]["width_um"]}.um).output("{name}.BASE.WIDTH")')
            if 'base_spacing_um' in rules[name]:
                lines.append(f'{layer}.space({rules[name]["base_spacing_um"]}.um).output("{name}.BASE.SPACE")')
    for index in range(1, 9):
        lines.append(f'(v{index} - m{index}).output("V{index}.INSIDE.LOWER")')
        lines.append(f'(v{index} - m{index+1}).output("V{index}.INSIDE.UPPER")')
    root = ET.Element('klayout-macro')
    ET.SubElement(root, 'interpreter').text = 'dsl'
    ET.SubElement(root, 'dsl-interpreter-name').text = 'drc-dsl-xml'
    ET.SubElement(root, 'text').text = '\n'.join(lines) + '\n'
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)

