# Author: Christian Brodbeck <christianbrodbeck@nyu.edu>
"""Show an off-screen rendered Brain in a wx window

The brain is rendered off-screen by PyVista; the window shows the rendered
image and forwards mouse interaction to the camera. This keeps wx and VTK
event handling apart, and lets the same off-screen Brain serve windows,
notebooks and reports.
"""
from logging import getLogger

import wx

from .._wxgui import ID, Icon
from .._wxgui.app import get_app
from .._wxgui.frame import EelbrainFrame
from .._wxgui.mpl_canvas import AxisLimitsDialog, SetTimeDialog
from ._brain_object import Brain


SURFACES = ('inflated', 'pial', 'white')
ROTATION_SPEED = 0.5  # degrees per pixel of mouse movement
ZOOM_FACTOR = 1.1  # per mouse wheel step


class BrainPanel(wx.Panel):
    """Display the current rendering of a Brain and forward mouse events to the camera"""

    def __init__(self, parent: wx.Window, brain: Brain, width: int, height: int):
        wx.Panel.__init__(self, parent, size=(width, height), style=wx.BORDER_NONE | wx.WANTS_CHARS)
        self._brain = brain
        self._bitmap = None
        self._stale = True
        self._grabbing = False
        self._drag_pos = None
        self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
        self.Bind(wx.EVT_PAINT, self.OnPaint)
        self.Bind(wx.EVT_SIZE, self.OnSize)
        self.Bind(wx.EVT_LEFT_DOWN, self.OnLeftDown)
        self.Bind(wx.EVT_LEFT_UP, self.OnLeftUp)
        self.Bind(wx.EVT_MOUSE_CAPTURE_LOST, self.OnLeftUp)
        self.Bind(wx.EVT_MOTION, self.OnMotion)
        self.Bind(wx.EVT_MOUSEWHEEL, self.OnMouseWheel)
        self.Bind(wx.EVT_RIGHT_DOWN, self.OnRightDown)
        self.Bind(wx.EVT_KEY_DOWN, self.OnKeyDown)
        # repaint whenever the brain re-renders (data, time, camera, ...)
        brain.plotter.add_on_render_callback(self._on_render)

    def _on_render(self, plotter):
        if self._grabbing or self._stale or self._brain is None:
            return
        self._stale = True
        wx.CallAfter(self._refresh)

    def _refresh(self):
        if self:  # not destroyed
            self.Refresh()

    def _update_bitmap(self):
        scale = self.GetContentScaleFactor()
        w, h = self.GetClientSize()
        width, height = int(round(w * scale)), int(round(h * scale))
        if width < 1 or height < 1:
            return
        self._grabbing = True
        try:
            plotter = self._brain.plotter
            if tuple(plotter.window_size) != (width, height):
                plotter.window_size = (width, height)
                self._brain._png_repr_meta = {'height': h, 'width': w}
            im = self._brain.screenshot('rgba')
        finally:
            self._grabbing = False
        self._stale = False
        self._bitmap = wx.Bitmap.FromBufferRGBA(width, height, im.tobytes())
        self._bitmap.SetScaleFactor(scale)

    def SetImageSize(self, width: int, height: int):
        "Render at the panel's size (in device pixels) from now on"
        scale = self.GetContentScaleFactor()
        self._brain.plotter.window_size = (int(round(width * scale)), int(round(height * scale)))
        self._stale = True

    def GetBitmap(self) -> wx.Bitmap:
        if self._stale or self._bitmap is None:
            self._update_bitmap()
        return self._bitmap

    def OnPaint(self, event):
        dc = wx.AutoBufferedPaintDC(self)
        if self._brain is None:
            return
        if self._stale or self._bitmap is None:
            self._update_bitmap()
        if self._bitmap is not None:
            dc.DrawBitmap(self._bitmap, 0, 0)

    def OnSize(self, event):
        self._stale = True
        self.Refresh()
        event.Skip()

    def OnLeftDown(self, event):
        self._drag_pos = event.GetPosition()
        self.SetFocus()
        if not self.HasCapture():
            self.CaptureMouse()

    def OnLeftUp(self, event):
        self._drag_pos = None
        if self.HasCapture():
            self.ReleaseMouse()

    def OnMotion(self, event):
        if self._drag_pos is None or not event.Dragging() or not event.LeftIsDown():
            return
        x, y = event.GetPosition()
        dx = x - self._drag_pos[0]
        dy = y - self._drag_pos[1]
        self._drag_pos = (x, y)
        self._brain._rotate(-dx * ROTATION_SPEED, dy * ROTATION_SPEED)

    def OnMouseWheel(self, event):
        steps = event.GetWheelRotation() / event.GetWheelDelta()
        self._brain._zoom(ZOOM_FACTOR ** steps)

    def OnRightDown(self, event):
        x, y = event.GetPosition()
        scale = self.GetContentScaleFactor()
        _, h = self.GetClientSize()
        # VTK display coordinates have their origin at the bottom left
        self._brain._pick_vertex(x * scale, (h - y) * scale)

    def OnKeyDown(self, event):
        key = chr(event.GetUnicodeKey())
        if key == '.':
            self._brain._nudge_time(1)
        elif key == ',':
            self._brain._nudge_time(-1)
        else:
            event.Skip()


class BrainFrame(EelbrainFrame):
    _allow_user_set_title = True

    def __init__(
            self,
            parent: wx.Window | None,
            brain: Brain,
            title: str,
            width: int,
            height: int,
            surf: str,
            pos: wx.Position = None,
    ):
        pos_ = wx.DefaultPosition if pos is None else pos
        EelbrainFrame.__init__(self, parent, wx.ID_ANY, f"Brain: {title}", pos_)
        self._brain = brain

        # toolbar
        tb = self.CreateToolBar(wx.TB_HORIZONTAL)
        tb.SetToolBitmapSize(size=(32, 32))
        tb.AddTool(wx.ID_SAVE, "Save", Icon("tango/actions/document-save"))
        self.Bind(wx.EVT_TOOL, self.OnSaveAs, id=wx.ID_SAVE)
        self.Bind(wx.EVT_UPDATE_UI, self.OnUpdateUISave, id=wx.ID_SAVE)
        # color-bar
        tb.AddTool(ID.PLOT_COLORBAR, "Plot Colorbar", Icon("plot/colorbar"))
        tb.Bind(wx.EVT_TOOL, self.OnPlotColorBar, id=ID.PLOT_COLORBAR)
        # surface
        self._surf_selector = wx.Choice(tb, choices=[name.capitalize() for name in SURFACES], name='Surface')
        self.SetSurface(surf)
        tb.AddControl(self._surf_selector, "Surface")
        self._surf_selector.Bind(wx.EVT_CHOICE, self.OnChoiceSurface, source=self._surf_selector)
        # view
        tb.AddTool(ID.VIEW_LATERAL, "Lateral View", Icon('brain/lateral'))
        self.Bind(wx.EVT_TOOL, self.OnSetView, id=ID.VIEW_LATERAL)
        tb.AddTool(ID.VIEW_MEDIAL, "Medial View", Icon('brain/medial'))
        self.Bind(wx.EVT_TOOL, self.OnSetView, id=ID.VIEW_MEDIAL)
        tb.AddTool(ID.SMOOTHING, "Smoothing Steps", Icon('brain/smoothing'))
        self.Bind(wx.EVT_TOOL, self.OnSetSmoothing, id=ID.SMOOTHING)
        # attach
        tb.AddStretchableSpace()
        tb.AddTool(ID.ATTACH, "Attach", Icon("actions/attach"))
        self.Bind(wx.EVT_TOOL, self.OnAttach, id=ID.ATTACH)
        tb.Realize()

        self.panel = BrainPanel(self, brain, width, height)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self.panel, 1, wx.EXPAND)
        self.SetSizer(sizer)
        self.SetImageSize(width, height)
        self.Bind(wx.EVT_CLOSE, self.OnClose)  # remove circular reference

    def CanCopy(self):
        return True

    def Copy(self):
        data = wx.BitmapDataObject(self.panel.GetBitmap())
        if not wx.TheClipboard.Open():
            getLogger('eelbrain').debug("Failed to open clipboard")
            return
        try:
            wx.TheClipboard.SetData(data)
        finally:
            wx.TheClipboard.Close()
            wx.TheClipboard.Flush()

    def OnAttach(self, event):
        get_app().Attach(self._brain, "Brain plot", 'brain', self)

    def OnChoiceSurface(self, event):
        self._brain.set_surf(SURFACES[event.GetSelection()])

    def OnClose(self, event):
        event.Skip()
        if self._brain is not None:
            brain = self._brain
            # remove circular references
            self._brain = None
            self.panel._brain = None
            brain._frame = None
            brain.close()

    def OnPlotColorBar(self, event):
        if self._brain._has_data():
            self._brain.plot_colorbar()
        elif self._brain._has_annot() or self._brain._has_labels():
            self._brain.plot_legend()

    def OnSave(self, event):
        self.OnSaveAs(event)

    def OnSaveAs(self, event):
        default_file = f"{self.GetTitle().replace(': ', ' - ')}.png"
        dlg = wx.FileDialog(self, "If no file type is selected below, it is inferred from the extension.", defaultFile=default_file, wildcard="Any (*.*)|*.*|PNG (*.png)|*.png", style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT)
        if dlg.ShowModal() == wx.ID_OK:
            self._brain.save_image(dlg.GetPath(), 'rgba')
        dlg.Destroy()

    def OnSetSmoothing(self, event):
        old_value = self._brain._smoothing_steps
        dlg = wx.TextEntryDialog(self, "Data overlay smoothing steps:", "Smoothing Steps", str(old_value))
        value = None
        while True:
            if dlg.ShowModal() != wx.ID_OK:
                break
            try:
                value = int(dlg.GetValue())
                if value < 1:
                    raise ValueError("Needs to be at least 1")
                elif value > 100:
                    raise ValueError("Values > 100 take too long")
            except Exception as exception:
                msg = wx.MessageDialog(self, str(exception), "Invalid Entry", wx.OK | wx.ICON_ERROR)
                msg.ShowModal()
                msg.Destroy()
            else:
                break
        dlg.Destroy()
        if value is not None and value != old_value:
            self._brain.set_smoothing_steps(value)

    def OnSetView(self, event):
        if event.Id == ID.VIEW_LATERAL:
            views = ('lateral', 'medial')
        elif event.Id == ID.VIEW_MEDIAL:
            views = ('medial', 'lateral')
        else:
            return
        # set each view separately: the view depends on the hemisphere (column), and rows alternate
        n_rows, n_columns = self._brain.plotter.shape
        for row in range(n_rows):
            for column in range(n_columns):
                self._brain.show_view(views[row % 2], row=row, col=column, update=False)
        self._brain.set_parallel_view(scale=True)

    def OnSetVLim(self, event):
        vlim = self._brain.get_vlim()
        dlg = AxisLimitsDialog(vlim, None, None, self)
        if dlg.ShowModal() == wx.ID_OK:
            self._brain.set_vlim(*dlg.vlim)
        dlg.Destroy()

    def OnSetTime(self, event):
        current_time = self._brain.get_time()
        dlg = SetTimeDialog(self, current_time)
        if dlg.ShowModal() == wx.ID_OK:
            self._brain.set_time(dlg.time)
        dlg.Destroy()

    def OnUpdateUISave(self, event):
        event.Enable(True)

    def OnUpdateUISaveAs(self, event):
        event.Enable(True)

    def OnUpdateUISetVLim(self, event):
        event.Enable(self._brain._has_data())

    def OnUpdateUISetTime(self, event):
        event.Enable(self._brain._has_data())

    def SetSurface(self, surf: str):
        "Show ``surf`` in the surface selector (no selection for a surface that is not among the choices)"
        self._surf_selector.SetSelection(self._surf_selector.FindString(surf.capitalize()))

    def SetImageSize(self, width, height):
        self.SetClientSize((width, height))
        self.panel.SetImageSize(width, height)
