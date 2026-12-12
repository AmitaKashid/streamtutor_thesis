import tempfile
import unittest
from pathlib import Path
from rag.source_files import resolve_slide_pdf


class SourceFileTests(unittest.TestCase):
    def test_only_direct_existing_pdf_is_served(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'slides.pdf').write_bytes(b'%PDF-1.4')
            (root/'secret.txt').write_text('private')
            self.assertEqual(resolve_slide_pdf(root, 'slides.pdf'), root/'slides.pdf')
            for name in ('../secret.pdf', 'C:\\secret.pdf', 'secret.txt', 'missing.pdf', ''):
                self.assertIsNone(resolve_slide_pdf(root, name))

    def test_symlink_to_outside_directory_is_not_served(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'slides').mkdir()
            (root/'private.pdf').write_bytes(b'private')
            try:
                (root/'slides'/'link.pdf').symlink_to(root/'private.pdf')
            except OSError:
                self.skipTest('Creating symlinks is not allowed')
            self.assertIsNone(resolve_slide_pdf(root/'slides', 'link.pdf'))


if __name__ == '__main__': unittest.main()
