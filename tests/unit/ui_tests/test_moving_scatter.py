"""The main view's markers at their track times, moved each frame by setPos: the points culled against where the view
is now, not where it was (views.base.MovingScatter; a plain ScatterPlotItem left a CUE point on screen undrawn)."""
import unittest

from unit.ui_tests.qt_env import APP, drain

import pyqtgraph as pg

from views.base import MovingScatter


class MovingScatterTests(unittest.TestCase):
    def test_a_point_moved_into_the_view_is_drawn_and_one_moved_out_is_not(self):
        plot = pg.PlotWidget()
        plot.resize(800, 200)
        plot.setXRange(0, 10, padding=0)
        plot.disableAutoRange()
        plot.show()
        markers = MovingScatter(size=10, pxMode=True)
        plot.addItem(markers)
        markers.setData([2.0, 52.0], [0.5, 0.5])
        for _ in range(3):
            drain(5)                        # shown and its view's matrix settled (no range change after)
        markers.viewRect()                  # culled once where the view is: the cache made
        markers.setPos(-48.0, 0.0)          # 52 s on screen now, 2 s off it
        drain(5)
        self.assertEqual([bool(x) for x in markers._maskAt(markers.viewRect())], [False, True])
        plot.close()


if __name__ == "__main__":
    unittest.main()
