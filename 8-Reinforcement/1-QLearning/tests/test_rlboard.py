import importlib.util
import unittest
from contextlib import chdir
from pathlib import Path

import numpy as np

LESSON = Path(__file__).resolve().parents[1]


class BoardRenderingTests(unittest.TestCase):
    def test_grid_matches_board_dimensions(self):
        for directory in (LESSON, LESSON / "solution"):
            spec = importlib.util.spec_from_file_location("rlboard", directory / "rlboard.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            for width, height in ((5, 3), (3, 5), (8, 8)):
                with self.subTest(directory=directory.name, width=width, height=height):
                    # Each notebook loads the lesson images from its own directory.
                    with chdir(directory):
                        board = module.Board(width, height)
                    image = board.image()
                    self.assertEqual(
                        image.shape, (height * board.size + 1, width * board.size + 1, 3)
                    )
                    np.testing.assert_allclose(image[:, ::board.size], 0.3)
                    np.testing.assert_allclose(image[::board.size, :], 0.3)
