import ezdxf


def make_dxf(path, *, squares=1, size=100.0, drills=0, layer="CUT"):
    """Write a simple DXF: N closed squares + optional drill points."""
    doc = ezdxf.new()
    msp = doc.modelspace()
    for i in range(squares):
        x = i * (size + 10)
        msp.add_lwpolyline(
            [(x, 0), (x + size, 0), (x + size, size), (x, size)],
            close=True, dxfattribs={"layer": layer})
    for j in range(drills):
        msp.add_point((j * 5.0, -5.0), dxfattribs={"layer": "DRILL"})
    doc.saveas(str(path))
    return str(path)
