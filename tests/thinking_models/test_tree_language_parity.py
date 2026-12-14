"""A backend-derived explanation must match the browser's calculated tree."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from app.worked_examples import parse_tree

ROOT = Path(__file__).resolve().parents[2]


class TreeLanguageParityTests(unittest.TestCase):
    def test_browser_and_backend_agree_across_binary_labelings_and_user_case(self):
        if shutil.which('node') is None or not (ROOT/'frontend/node_modules/typescript/package.json').is_file():
            self.skipTest('Node and frontend dependencies are required for cross-language parity')
        specs = []
        for mask in range(1, 255):
            rows = [[('A' if i < 4 else 'B'), ('X' if i % 4 < 2 else 'Y'),
                     ('Yes' if mask & (1 << i) else 'No')] for i in range(8)]
            specs.append({'origin':'hypothetical','title':'Example','features':['First','Second'],
                          'target':'Result','rows':rows})
        specs.append({'origin':'hypothetical','title':'User case','features':['Fever','Cough'],'target':'Ill',
                      'rows':[['High','Yes','Ill'],['High','No','Ill'],['Low','Yes','Healthy'],
                              ['Low','No','Healthy'],['Medium','Yes','Ill'],['Medium','No','Healthy']]})
        specs.append({'origin':'hypothetical','title':'Unicode','features':['Météo'], 'target':'Plan',
                      'rows':[['Été','Oui'],['été','Oui'],['Hiver','Non'],['Hiver','Non']]})
        sources = [json.dumps(spec, ensure_ascii=False) for spec in specs]
        process = subprocess.run(['node', str(ROOT/'frontend/tests/tree-parity.cjs')],
                                 input=json.dumps(sources, ensure_ascii=False), text=True, encoding='utf-8',
                                 capture_output=True, timeout=30, cwd=ROOT)
        self.assertEqual(process.returncode, 0, process.stderr)
        browser = json.loads(process.stdout)
        self.assertEqual(len(browser), len(sources))
        for index, source in enumerate(sources):
            server = parse_tree(source)
            if server is not None:
                self.assertIsNotNone(browser[index], f'browser rejected server example {index}')
                self.assertEqual(server['root'], browser[index]['root'], f'tree differs at example {index}')


if __name__ == '__main__': unittest.main()
