"""
alerts.py — tell the user that a run or the queue has ended.

A run takes hours; the user is elsewhere.  When it ends the taskbar button flashes until the
window is looked at, a Windows notification appears (through a tray icon that is shown only
for the message) and, if wanted, the system sound plays.  Both switches are remembered.
A scripted window (``interactive`` False) records the alert and shows nothing.
"""

from __future__ import annotations

import time
from typing import List

from qtpy import QtCore, QtGui, QtWidgets

from . import theme


class Notifier(QtCore.QObject):
    def __init__(self, window, settings=None):
        super().__init__(window)
        self.window = window
        self.history: List[dict] = []
        self._settings = settings if settings is not None else QtCore.QSettings("Adriti", "hullres")
        self._tray = None

    # ---- the two switches ----------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self._settings.value("alert_on_end", True, type=bool))

    @enabled.setter
    def enabled(self, on: bool) -> None:
        self._settings.setValue("alert_on_end", bool(on))

    @property
    def sound(self) -> bool:
        return bool(self._settings.value("alert_sound", True, type=bool))

    @sound.setter
    def sound(self, on: bool) -> None:
        self._settings.setValue("alert_sound", bool(on))

    # ---- the alert -----------------------------------------------------------------------------
    def notify(self, title: str, text: str, kind: str = "info") -> bool:
        """Returns True when the alert was given (or, in a scripted window, would have been)."""
        rec = {"time": time.time(), "title": str(title), "text": str(text), "kind": kind, "shown": False}
        self.history.append(rec)
        if not self.enabled:
            return False
        rec["shown"] = True
        if not getattr(self.window, "interactive", True):
            return True
        try:
            QtWidgets.QApplication.alert(self.window, 0)              # the taskbar button flashes until the window is active
            if self.sound:
                QtWidgets.QApplication.beep()
            tray = self._tray_icon()
            if tray is not None:
                icon = {"error": QtWidgets.QSystemTrayIcon.Critical, "warning": QtWidgets.QSystemTrayIcon.Warning}.get(kind, QtWidgets.QSystemTrayIcon.Information)
                tray.show()
                tray.showMessage(str(title), str(text), icon, 20000)
                QtCore.QTimer.singleShot(30000, tray.hide)            # the icon is there for the message only
        except Exception:
            pass                                                      # an alert must never disturb the run's bookkeeping
        return True

    def _tray_icon(self):
        if self._tray is None and QtWidgets.QSystemTrayIcon.isSystemTrayAvailable() and QtWidgets.QSystemTrayIcon.supportsMessages():
            icon = QtGui.QIcon(str(theme.ASSETS / "adriti-mark.png"))
            if icon.isNull():
                icon = self.window.windowIcon()
            self._tray = QtWidgets.QSystemTrayIcon(icon, self)
            self._tray.setToolTip("Hull still-water resistance")
            self._tray.messageClicked.connect(self._raise)
            self._tray.activated.connect(lambda _reason: self._raise())
        return self._tray

    def _raise(self) -> None:
        w = self.window
        w.showNormal() if w.isMinimized() else w.show()
        w.raise_()
        w.activateWindow()
