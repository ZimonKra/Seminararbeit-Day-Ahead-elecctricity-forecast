# -*- coding: utf-8 -*-
"""
Erzwingt das KIT-Layout in einem (von Pandoc erzeugten) .docx, ohne von
Word-Direktformatierungen abzuhaengen:

  - Fliesstext/Standardschrift: Arial
  - Schriftgrad Standard: 11 pt (= 22 Halbpunkte)
  - Zeilenabstand: 1,5-zeilig (line=360, lineRule=auto)
  - Ausrichtung: Blocksatz (jc=both)

Der Patch wirkt auf die docDefaults in word/styles.xml (gilt damit fuer den
gesamten Fliesstext) und ersetzt zusaetzlich alle Theme-Schriften durch Arial,
sodass auch die Ueberschriften Arial verwenden. Ueberschriftengroessen bleiben.

Aufruf:  python src/patch_docx_kit_layout.py <pfad-zur.docx>
"""
from __future__ import annotations
import re, shutil, sys, zipfile
from pathlib import Path


def patch_styles(xml: str) -> str:
    # 1) Theme-Schriften global durch Arial ersetzen (Body + Ueberschriften)
    xml = re.sub(r'w:asciiTheme="[^"]*"',    'w:ascii="Arial"',  xml)
    xml = re.sub(r'w:hAnsiTheme="[^"]*"',    'w:hAnsi="Arial"',  xml)
    xml = re.sub(r'w:cstheme="[^"]*"',       'w:cs="Arial"',     xml)
    xml = re.sub(r'\s*w:eastAsiaTheme="[^"]*"', '',              xml)

    # 2) docDefaults gezielt patchen
    m = re.search(r'<w:docDefaults>.*?</w:docDefaults>', xml, flags=re.S)
    if not m:
        raise SystemExit('FEHLER: docDefaults nicht gefunden.')
    dd = m.group(0)

    # Standard-Schriftgrad -> 22 Halbpunkte (11 pt)
    dd = re.sub(r'<w:sz w:val="\d+"/>',   '<w:sz w:val="22"/>',   dd)
    dd = re.sub(r'<w:szCs w:val="\d+"/>', '<w:szCs w:val="22"/>', dd)

    # Absatz-Defaults: 1,5-zeilig + Blocksatz
    if '<w:pPrDefault>' in dd:
        if re.search(r'<w:spacing[^/]*/>', dd):
            dd = re.sub(r'<w:spacing[^/]*/>',
                        '<w:spacing w:after="160" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>',
                        dd, count=1)
        else:
            dd = dd.replace('<w:pPr>',
                            '<w:pPr><w:spacing w:after="160" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>',
                            1)
    else:
        dd = dd.replace('</w:rPrDefault>',
                        '</w:rPrDefault><w:pPrDefault><w:pPr>'
                        '<w:spacing w:after="160" w:line="360" w:lineRule="auto"/>'
                        '<w:jc w:val="both"/></w:pPr></w:pPrDefault>', 1)

    return xml[:m.start()] + dd + xml[m.end():]


def main(path: Path) -> None:
    if not path.exists():
        raise SystemExit(f'FEHLER: {path} nicht gefunden.')
    tmp = path.with_suffix('.patched.tmp.docx')
    with zipfile.ZipFile(path, 'r') as zin, \
         zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.namelist():
            data = zin.read(item)
            if item == 'word/styles.xml':
                data = patch_styles(data.decode('utf-8')).encode('utf-8')
            zout.writestr(item, data)
    shutil.move(str(tmp), str(path))
    print(f'KIT-Layout gepatcht: {path.name} (Arial 11, 1,5-zeilig, Blocksatz)')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Aufruf: python src/patch_docx_kit_layout.py <pfad.docx>')
    main(Path(sys.argv[1]))
