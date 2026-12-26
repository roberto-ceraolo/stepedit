"""Shaded pictures of a part with its edges, off screen (VTK)."""
from __future__ import annotations

from pathlib import Path

# name, direction from the part to the camera, up
VIEWS = (("from the front, right and above", (1, -1.3, 0.9), (0, 0, 1)), ("from behind, left and below", (-1, 1.3, -0.9), (0, 0, 1)),
         ("front, looking along +Y", (0, -1, 0), (0, 0, 1)), ("top, looking along -Z", (0, 0, 1), (0, 1, 0)),
         ("right side, looking along -X", (1, 0, 0), (0, 0, 1)), ("bottom, looking along +Z", (0, 0, -1), (0, -1, 0)))


def _mesh(shape):
    import vtk
    from build123d import Edge, Face
    from stepedit.real import _edges, _faces, wrap

    diag = wrap(shape).bounding_box().diagonal
    points, cells = vtk.vtkPoints(), vtk.vtkCellArray()
    wrap(shape).mesh(diag / 2000, 0.15)
    for f in _faces(shape):
        verts, tris = Face(f).tessellate(diag / 2000, 0.15)
        base = points.GetNumberOfPoints()
        for p in verts:
            points.InsertNextPoint(p.X, p.Y, p.Z)
        for t in tris:
            cells.InsertNextCell(3, [base + i for i in t])
    solid = vtk.vtkPolyData()
    solid.SetPoints(points)
    solid.SetPolys(cells)
    points, cells = vtk.vtkPoints(), vtk.vtkCellArray()
    for e in _edges(shape):
        try:
            edge = Edge(e)
            n = 1 if edge.geom_type.name == "LINE" else 40
            row = [points.InsertNextPoint(*edge.position_at(i / n).to_tuple()) for i in range(n + 1)]
        except Exception:  # noqa: BLE001 - a degenerate edge has nothing to draw
            continue
        cells.InsertNextCell(len(row), row)
    lines = vtk.vtkPolyData()
    lines.SetPoints(points)
    lines.SetLines(cells)
    return solid, lines


def render(step: str | Path, out: str | Path, *, views=VIEWS, columns: int = 2, size: int = 620, points=(), cross: bool = False):
    """Returns the pixel position of each of *points* in the first view."""
    import vtk
    from build123d import import_step
    from stepedit.real import unify

    solid, lines = _mesh(unify(import_step(str(step)).solids()[0].wrapped))
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(solid)
    normals.SplittingOn()
    normals.SetFeatureAngle(20)
    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(8)
    rows = -(-len(views) // columns)
    window.SetSize(columns * size, rows * size)
    for k, (name, toward, up) in enumerate(views):
        r = vtk.vtkRenderer()
        c, w = k % columns, k // columns
        r.SetViewport(c / columns, 1 - (w + 1) / rows, (c + 1) / columns, 1 - w / rows)
        r.SetBackground(1, 1, 1)
        body = vtk.vtkPolyDataMapper()
        body.SetInputConnection(normals.GetOutputPort())
        body.ScalarVisibilityOff()
        body.SetResolveCoincidentTopologyToPolygonOffset()
        a = vtk.vtkActor()
        a.SetMapper(body)
        a.GetProperty().SetColor(0.72, 0.77, 0.84)
        a.GetProperty().SetAmbient(0.3)
        a.GetProperty().SetDiffuse(0.75)
        r.AddActor(a)
        wire = vtk.vtkPolyDataMapper()
        wire.SetInputData(lines)
        b = vtk.vtkActor()
        b.SetMapper(wire)
        b.GetProperty().SetColor(0.05, 0.05, 0.15)
        b.GetProperty().SetLineWidth(1.6)
        r.AddActor(b)
        lo = solid.GetBounds()
        mid = [(lo[2 * i] + lo[2 * i + 1]) / 2 for i in range(3)]
        cam = r.GetActiveCamera()
        cam.ParallelProjectionOn()
        cam.SetFocalPoint(*mid)
        cam.SetPosition(*(m + d * 1000 for m, d in zip(mid, toward)))
        cam.SetViewUp(*up)
        r.ResetCamera()
        cam.Zoom(1.0)
        if len(views) > 1 or cross:
            # a small axis cross in the corner, turned like the part
            tri = vtk.vtkRenderer()
            tri.SetViewport(c / columns, 1 - (w + 1) / rows, (c + .24) / columns, 1 - (w + .76) / rows)
            tri.SetLayer(1)
            axes = vtk.vtkAxesActor()
            axes.SetTotalLength(1, 1, 1)
            for cap in (axes.GetXAxisCaptionActor2D(), axes.GetYAxisCaptionActor2D(), axes.GetZAxisCaptionActor2D()):
                cap.GetCaptionTextProperty().SetColor(0, 0, 0)
                cap.GetTextActor().SetTextScaleModeToNone()
                cap.GetCaptionTextProperty().SetFontSize(16)
            tri.AddActor(axes)
            tri.GetActiveCamera().ParallelProjectionOn()
            tri.GetActiveCamera().SetPosition(*toward)
            tri.GetActiveCamera().SetViewUp(*up)
            tri.ResetCamera(-1, 1, -1, 1, -1, 1)
            window.SetNumberOfLayers(2)
            text = vtk.vtkTextActor()
            text.SetInput(f"{k + 1}. {name}")
            text.GetTextProperty().SetColor(0, 0, 0)
            text.GetTextProperty().SetFontSize(17)
            text.SetPosition(12, size - 28)
            r.AddActor(text)
            window.AddRenderer(r)
            window.AddRenderer(tri)
        else:
            window.AddRenderer(r)
    window.Render()
    pixels, first = [], window.GetRenderers().GetItemAsObject(0)
    for p in points:
        c = vtk.vtkCoordinate()
        c.SetCoordinateSystemToWorld()
        c.SetValue(*p)
        x, y = c.GetComputedDoubleDisplayValue(first)
        pixels.append((x, rows * size - y))
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.ReadFrontBufferOff()
    writer = vtk.vtkPNGWriter()
    writer.SetInputConnection(grab.GetOutputPort())
    writer.SetFileName(str(out))
    writer.Write()
    return pixels
