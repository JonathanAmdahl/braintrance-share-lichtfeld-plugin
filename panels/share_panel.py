"""Braintrance share panel."""

from __future__ import annotations

import os
import math
import secrets
import shutil
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import lichtfeld as lf


UPLOAD_URL = "https://www.braintrance.net/upload"
EXPORT_FORMAT_PLY = 0
DEFAULT_SH_DEGREE = 3
SERVER_TIMEOUT_SECONDS = 30 * 60
EXPORT_WAIT_TIMEOUT_SECONDS = 60
EXPORT_STABLE_CHECKS = 3
ALLOWED_ORIGINS = {
    "https://www.braintrance.net",
    "https://braintrance.net",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
}

_active_handoffs: list["LocalFileHandoff"] = []
_active_handoffs_lock = threading.Lock()
_registered_hooks: list[tuple[str, str]] = []
_hook_points_cache: list[str] = []
_hook_share_lock = threading.Lock()
_hook_share_active = False
_share_status_msg = "Ready to share the visible splat scene."
_share_status_is_error = False
_share_colmap_enabled = False
_panel_visibility = {
    "viewport_overlay": False,
}
_training_hooks_enabled = False
_training_was_running = False
_training_complete_hook_registered = False


def _sanitize_filename(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in (" ", ".", "_", "-") else "_" for ch in value).strip()
    cleaned = cleaned.strip(".")
    return cleaned or "lichtfeld-export"


def _node_type_name(node) -> str:
    try:
        return str(node.type).lower()
    except Exception:
        return ""


def _is_splat_node(node) -> bool:
    try:
        if getattr(node, "gaussian_count", 0) > 0:
            return True
    except Exception:
        pass

    return "splat" in _node_type_name(node)


def _visible_splat_node_names() -> list[str]:
    scene = lf.get_scene()
    if scene is None:
        return []

    names: list[str] = []
    for node in scene.get_nodes():
        if not _is_splat_node(node):
            continue

        try:
            is_visible = scene.is_node_effectively_visible(node.id)
        except Exception:
            is_visible = bool(getattr(node, "visible", True))

        if is_visible:
            names.append(node.name)

    return names


def _camera_nodes() -> list:
    scene = lf.get_scene()
    if scene is None:
        return []

    cameras = []
    for node in scene.get_nodes():
        try:
            if node.has_camera():
                cameras.append(node)
        except Exception:
            if "camera" in _node_type_name(node):
                cameras.append(node)

    return cameras


def _tensor_to_list(value):
    if value is None:
        return None

    for method_name in ("cpu", "detach"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                value = method()
            except Exception:
                pass

    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        try:
            value = numpy_method()
        except Exception:
            pass

    tolist_method = getattr(value, "tolist", None)
    if callable(tolist_method):
        try:
            return tolist_method()
        except Exception:
            pass

    try:
        return list(value)
    except Exception:
        return None


def _flatten_numeric(value) -> list[float]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]

    out: list[float] = []
    try:
        for item in value:
            out.extend(_flatten_numeric(item))
    except Exception:
        pass
    return out


def _matrix_to_quaternion_wxyz(matrix: list[list[float]]) -> tuple[float, float, float, float]:
    m00, m01, m02 = matrix[0]
    m10, m11, m12 = matrix[1]
    m20, m21, m22 = matrix[2]
    trace = m00 + m11 + m22

    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (0.25 * scale, (m21 - m12) / scale, (m02 - m20) / scale, (m10 - m01) / scale)
    if m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        return ((m21 - m12) / scale, 0.25 * scale, (m01 + m10) / scale, (m02 + m20) / scale)
    if m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        return ((m02 - m20) / scale, (m01 + m10) / scale, 0.25 * scale, (m12 + m21) / scale)

    scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
    return ((m10 - m01) / scale, (m02 + m20) / scale, (m12 + m21) / scale, 0.25 * scale)


def _write_colmap_camera_sidecars(export_dir: Path) -> tuple[Optional[Path], Optional[Path], str]:
    cameras = _camera_nodes()
    if not cameras:
        return None, None, "No camera frustums were found for COLMAP metadata."

    cameras_path = export_dir / "cameras.txt"
    images_path = export_dir / "images.txt"
    camera_lines = [
        "# Braintrance lightweight COLMAP camera metadata exported from LichtFeld.",
        "# Camera list with one line of data per camera:",
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {len(cameras)}",
    ]
    image_lines = [
        "# Braintrance lightweight COLMAP image metadata exported from LichtFeld.",
        "# Image list with two lines of data per image:",
        "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "# POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(cameras)}, mean observations per image: 0",
    ]

    exported = 0
    for index, node in enumerate(cameras, start=1):
        try:
            width = int(node.camera_width() or 0)
            height = int(node.camera_height() or 0)
            fx = float(node.camera_focal_x() or 0.0)
            fy = float(node.camera_focal_y() or fx)
            if width <= 0 or height <= 0 or fx <= 0.0 or fy <= 0.0:
                continue

            rotation_values = _flatten_numeric(_tensor_to_list(node.camera_R()))
            translation_values = _flatten_numeric(_tensor_to_list(node.camera_T()))
            if len(rotation_values) < 9 or len(translation_values) < 3:
                continue

            rotation = [rotation_values[0:3], rotation_values[3:6], rotation_values[6:9]]
            qw, qx, qy, qz = _matrix_to_quaternion_wxyz(rotation)
            tx, ty, tz = translation_values[:3]
            image_path = ""
            try:
                image_path = str(node.image_path() or "")
            except Exception:
                pass
            image_name = Path(image_path).name or getattr(node, "name", f"camera_{index:04d}.jpg")

            cx = width * 0.5
            cy = height * 0.5
            camera_lines.append(f"{index} PINHOLE {width} {height} {fx:.12g} {fy:.12g} {cx:.12g} {cy:.12g}")
            image_lines.append(
                f"{index} {qw:.12g} {qx:.12g} {qy:.12g} {qz:.12g} {tx:.12g} {ty:.12g} {tz:.12g} {index} {image_name}"
            )
            image_lines.append("")
            exported += 1
        except Exception as exc:
            lf.log.warn(f"Braintrance COLMAP camera export skipped a camera: {exc}")

    if exported == 0:
        return None, None, "Camera frustums were found, but none had complete pose and intrinsic data."

    cameras_path.write_text("\n".join(camera_lines) + "\n", encoding="utf-8")
    images_path.write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    return cameras_path, images_path, f"Included COLMAP camera metadata for {exported} camera frustum(s)."


def _default_export_stem() -> str:
    names = _visible_splat_node_names()
    if len(names) == 1:
        return _sanitize_filename(names[0])
    return "lichtfeld-export"


def _format_bytes(size: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{size} B"


def _wait_for_export(export_dir: Path, expected_path: Path, update_status=None) -> Optional[Path]:
    """Wait for LichtFeld's exporter to finish writing the PLY file."""
    deadline = time.time() + EXPORT_WAIT_TIMEOUT_SECONDS
    last_candidate: Optional[Path] = None
    stable_size = -1
    stable_count = 0

    while time.time() < deadline:
        candidates = [path for path in [expected_path, *export_dir.glob("*.ply")] if path.exists()]
        candidates = [path for path in candidates if path.is_file()]

        if candidates:
            candidate = max(candidates, key=lambda path: path.stat().st_mtime)
            size = candidate.stat().st_size
            last_candidate = candidate

            if update_status is not None:
                update_status(f"Exporting scene... {_format_bytes(size)}")

            if size > 0 and size == stable_size:
                stable_count += 1
            else:
                stable_size = size
                stable_count = 1

            if size > 0 and stable_count >= EXPORT_STABLE_CHECKS:
                return candidate

        time.sleep(0.5)

    if last_candidate is not None and last_candidate.exists() and last_candidate.stat().st_size > 0:
        return last_candidate

    return None


class LocalFileHandoff:
    """One-time local file server for browser handoff."""

    def __init__(self, file_path: Path, file_name: str, extra_files: Optional[dict[str, tuple[Path, str, str]]] = None):
        self.file_path = file_path
        self.file_name = file_name
        self.extra_files = extra_files or {}
        self.token = secrets.token_urlsafe(32)
        self.started_at = time.time()
        self.downloaded = False
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._cleanup_timer: Optional[threading.Timer] = None

    @property
    def port(self) -> int:
        if self._server is None:
            return 0
        return int(self._server.server_address[1])

    def start(self) -> str:
        handoff = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "BraintranceLichtfeldHandoff/0.1"

            def log_message(self, fmt, *args):
                lf.log.debug(f"Braintrance handoff: {fmt % args}")

            def _allowed_origin(self) -> str:
                origin = self.headers.get("Origin", "")
                if origin in ALLOWED_ORIGINS:
                    return origin
                return "https://www.braintrance.net"

            def _set_cors_headers(self):
                self.send_header("Access-Control-Allow-Origin", self._allowed_origin())
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Access-Control-Expose-Headers", "Content-Disposition, Content-Length")
                self.send_header("Access-Control-Allow-Private-Network", "true")

            def _authorized_path(self) -> str:
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                if params.get("token", [""])[0] != handoff.token:
                    return ""
                if parsed.path in ("/export", "/status", *handoff.extra_files.keys()):
                    return parsed.path
                return ""

            def _is_authorized(self) -> bool:
                return bool(self._authorized_path())

            def _send_file_headers(self, file_path: Path, file_name: str, content_type: str = "application/octet-stream"):
                size = file_path.stat().st_size
                encoded_name = urllib.parse.quote(file_name)

                self._set_cors_headers()
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(size))
                self.send_header(
                    "Content-Disposition",
                    f"attachment; filename=\"{file_name}\"; filename*=UTF-8''{encoded_name}",
                )

            def _send_export_headers(self):
                self._send_file_headers(handoff.file_path, handoff.file_name)

            def do_OPTIONS(self):
                if not self._is_authorized():
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self._set_cors_headers()
                    self.end_headers()
                    return

                self.send_response(HTTPStatus.NO_CONTENT)
                self._set_cors_headers()
                self.end_headers()

            def do_HEAD(self):
                authorized_path = self._authorized_path()
                if authorized_path == "/export":
                    file_path = handoff.file_path
                    file_name = handoff.file_name
                    content_type = "application/octet-stream"
                elif authorized_path in handoff.extra_files:
                    file_path, file_name, content_type = handoff.extra_files[authorized_path]
                else:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self._set_cors_headers()
                    self.end_headers()
                    return

                try:
                    self.send_response(HTTPStatus.OK)
                    self._send_file_headers(file_path, file_name, content_type)
                    self.end_headers()
                except Exception as exc:
                    lf.log.error(f"Braintrance handoff HEAD failed: {exc}")
                    try:
                        self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                        self._set_cors_headers()
                        self.end_headers()
                    except Exception:
                        pass

            def do_GET(self):
                authorized_path = self._authorized_path()
                if not authorized_path:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self._set_cors_headers()
                    self.end_headers()
                    return

                try:
                    if authorized_path == "/status":
                        metadata_paths = ",".join(sorted(handoff.extra_files.keys()))
                        status_body = (
                            f"ready\nfileName={handoff.file_name}\nsize={handoff.file_path.stat().st_size}\nmetadataPaths={metadata_paths}\n"
                        ).encode("utf-8")
                        self.send_response(HTTPStatus.OK)
                        self._set_cors_headers()
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(status_body)))
                        self.end_headers()
                        self.wfile.write(status_body)
                        return

                    if authorized_path == "/export":
                        file_path = handoff.file_path
                        file_name = handoff.file_name
                        content_type = "application/octet-stream"
                    else:
                        file_path, file_name, content_type = handoff.extra_files[authorized_path]

                    self.send_response(HTTPStatus.OK)
                    self._send_file_headers(file_path, file_name, content_type)
                    self.end_headers()

                    with file_path.open("rb") as source:
                        shutil.copyfileobj(source, self.wfile)

                    if authorized_path == "/export":
                        handoff.downloaded = True
                        if not handoff.extra_files:
                            handoff.shutdown(delay=1.0)
                except Exception as exc:
                    lf.log.error(f"Braintrance handoff download failed: {exc}")
                    try:
                        self.send_response(HTTPStatus.INTERNAL_SERVER_ERROR)
                        self._set_cors_headers()
                        self.end_headers()
                    except Exception:
                        pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._cleanup_timer = threading.Timer(SERVER_TIMEOUT_SECONDS, self.shutdown)
        self._cleanup_timer.daemon = True
        self._cleanup_timer.start()

        query = urllib.parse.urlencode({"token": self.token})
        return f"http://127.0.0.1:{self.port}/export?{query}"

    def shutdown(self, delay: float = 0.0):
        def stop():
            if delay > 0:
                time.sleep(delay)

            if self._cleanup_timer is not None:
                self._cleanup_timer.cancel()
                self._cleanup_timer = None

            if self._server is not None:
                try:
                    self._server.shutdown()
                    self._server.server_close()
                except Exception:
                    pass
                self._server = None

            with _active_handoffs_lock:
                if self in _active_handoffs:
                    _active_handoffs.remove(self)

            try:
                shutil.rmtree(self.file_path.parent)
            except Exception:
                pass

        threading.Thread(target=stop, daemon=True).start()


def shutdown_active_handoffs():
    with _active_handoffs_lock:
        handoffs = list(_active_handoffs)

    for handoff in handoffs:
        handoff.shutdown()


def _set_shared_status(message: str, is_error: bool = False):
    global _share_status_msg, _share_status_is_error
    _share_status_msg = message
    _share_status_is_error = is_error
    lf.ui.request_redraw()


def _draw_dim_text(layout, text: str, color):
    if hasattr(layout, "text_wrapped"):
        try:
            layout.text_wrapped(text)
            return
        except Exception:
            pass
    layout.text_colored(text, color)


def _draw_section_label(layout, text: str, color):
    layout.spacing()
    layout.text_colored(text, color)


def _show_share_prompt_after_training():
    if not _training_complete_hook_registered:
        _panel_visibility["viewport_overlay"] = True

    try:
        reason = lf.finish_reason()
    except Exception:
        reason = ""

    if reason:
        _set_shared_status(f"Training finished ({reason}). Ready to share.")
    else:
        _set_shared_status("Training finished. Ready to share.")


def _on_training_start():
    global _training_was_running
    if not _training_hooks_enabled:
        return

    _training_was_running = True
    _panel_visibility["viewport_overlay"] = False
    _set_shared_status("Training in progress...")


def _on_training_end():
    global _training_was_running
    if not _training_hooks_enabled:
        return

    _training_was_running = False
    _show_share_prompt_after_training()


def register_training_lifecycle_hooks():
    """Show the viewport share overlay when LichtFeld reports training completion."""
    global _training_hooks_enabled
    _training_hooks_enabled = True

    try:
        lf.on_training_start(_on_training_start)
        lf.on_training_end(_on_training_end)
        lf.log.info("Braintrance Share registered training lifecycle hooks")
    except Exception as exc:
        lf.log.warn(f"Braintrance Share could not register training lifecycle hooks: {exc}")


def disable_training_lifecycle_hooks():
    """Prevent old hot-reloaded callbacks from mutating UI after unload."""
    global _training_hooks_enabled, _training_was_running, _training_complete_hook_registered
    _training_hooks_enabled = False
    _training_was_running = False
    _training_complete_hook_registered = False
    _panel_visibility["viewport_overlay"] = False


def _run_share(update_status=None, include_colmap: bool = False) -> tuple[bool, str]:
    try:
        if not lf.has_scene():
            return False, "No scene is loaded."

        node_names = _visible_splat_node_names()
        if not node_names:
            return False, "No visible splat nodes found to export."

        export_dir = Path(tempfile.mkdtemp(prefix="braintrance-lichtfeld-"))
        file_name = f"{_default_export_stem()}.ply"
        export_path = export_dir / file_name

        if update_status is not None:
            update_status("Exporting scene...")

        lf.log.info(f"Exporting Braintrance handoff PLY to {export_path}")
        lf.export_scene(EXPORT_FORMAT_PLY, str(export_path), node_names, DEFAULT_SH_DEGREE)

        completed_export_path = _wait_for_export(export_dir, export_path, update_status)
        if completed_export_path is None:
            try:
                shutil.rmtree(export_dir)
            except Exception:
                pass
            return False, f"Export failed: no output file appeared within {EXPORT_WAIT_TIMEOUT_SECONDS} seconds."

        export_path = completed_export_path
        file_name = export_path.name

        extra_files: dict[str, tuple[Path, str, str]] = {}
        colmap_message = ""
        if include_colmap:
            if update_status is not None:
                update_status("Preparing camera path metadata...")
            cameras_path, images_path, colmap_message = _write_colmap_camera_sidecars(export_dir)
            if cameras_path is not None and images_path is not None:
                extra_files = {
                    "/colmap/cameras.txt": (cameras_path, "cameras.txt", "text/plain; charset=utf-8"),
                    "/colmap/images.txt": (images_path, "images.txt", "text/plain; charset=utf-8"),
                }
            else:
                lf.log.warn(f"Braintrance COLMAP metadata was requested but not included: {colmap_message}")

        handoff = LocalFileHandoff(export_path, file_name, extra_files)
        source_url = handoff.start()
        with _active_handoffs_lock:
            _active_handoffs.append(handoff)

        query_params = {
            "lichtfeldFile": source_url,
            "fileName": file_name,
        }
        if extra_files:
            token_query = urllib.parse.urlparse(source_url).query
            base_url = source_url.replace("/export?", "/colmap/cameras.txt?", 1)
            images_url = source_url.replace("/export?", "/colmap/images.txt?", 1)
            query_params.update(
                {
                    "lichtfeldColmap": "1",
                    "lichtfeldColmapCameras": base_url,
                    "lichtfeldColmapImages": images_url,
                }
            )
            if token_query:
                query_params["lichtfeldColmapTokenized"] = "1"

        query = urllib.parse.urlencode(query_params)
        upload_url = f"{UPLOAD_URL}?{query}"
        webbrowser.open(upload_url)
        status = f"Opened Braintrance upload. Serving {_format_bytes(export_path.stat().st_size)} on port {handoff.port}."
        if colmap_message:
            status = f"{status} {colmap_message}"
        return True, status
    except Exception as exc:
        lf.log.error(f"Share to Braintrance failed: {exc}")
        return False, f"Share failed: {exc}"


def _share_from_hook():
    global _hook_share_active

    with _hook_share_lock:
        if _hook_share_active:
            return
        _hook_share_active = True

    def worker():
        global _hook_share_active
        success, message = _run_share(include_colmap=_share_colmap_enabled)
        if success:
            lf.log.info(message)
        else:
            lf.log.error(message)
        with _hook_share_lock:
            _hook_share_active = False
        lf.ui.request_redraw()

    threading.Thread(target=worker, daemon=True).start()


def _share_from_panel():
    global _hook_share_active

    with _hook_share_lock:
        if _hook_share_active:
            return
        _hook_share_active = True

    _set_shared_status("Exporting scene...")

    def worker():
        global _hook_share_active
        success, message = _run_share(lambda msg: _set_shared_status(msg), include_colmap=_share_colmap_enabled)
        _set_shared_status(message, not success)
        with _hook_share_lock:
            _hook_share_active = False
        lf.ui.request_redraw()

    threading.Thread(target=worker, daemon=True).start()


def _draw_share_controls(layout, compact: bool = False, show_diagnostics: bool = False):
    global _share_colmap_enabled

    theme = lf.ui.theme()
    dim = theme.palette.text_dim
    scale = layout.get_dpi_scale()

    if not compact:
        _draw_dim_text(
            layout,
            "Braintrance.net is the platform to create, edit, share, and experience 3D and 4D gaussian splats on any device.",
            dim,
        )
        layout.spacing()
        _draw_dim_text(layout, "Export the visible splat to Braintrance. A signed-in Braintrance account is required.", dim)
        layout.spacing()

    height = 30 * scale if compact else 40 * scale
    if _hook_share_active:
        layout.button("Sharing to Braintrance...##share_disabled", (-1, height))
    else:
        if layout.button_styled("Share to Braintrance##share", "primary", (-1, height)):
            _share_from_panel()

    if not compact:
        _draw_section_label(layout, "Permission", dim)
        _draw_dim_text(
            layout,
            "Your browser will ask before braintrance.net can read the one-time local export from LichtFeld.",
            dim,
        )
        _draw_dim_text(
            layout,
            "Nothing is sent until you approve that prompt. The local link is temporary and token-protected.",
            dim,
        )
        _draw_section_label(layout, "Optional Camera Metadata", dim)
        toggle_label = "On##share_colmap_toggle" if _share_colmap_enabled else "Off##share_colmap_toggle"
        toggle_style = "success" if _share_colmap_enabled else "secondary"
        if layout.button_styled(toggle_label, toggle_style, (52 * scale, 0)):
            _share_colmap_enabled = not _share_colmap_enabled
            lf.ui.request_redraw()
        layout.same_line()
        layout.text_colored("Share COLMAP camera metadata", dim)
        layout.indent(24 * scale)
        _draw_dim_text(
            layout,
            "Enables automatic camera pathing in upload, more accurate scene centering, and better thumbnail generation.",
            dim,
        )
        _draw_dim_text(layout, "Only cameras.txt and images.txt are shared; the large points3D cloud is not included.", dim)
        layout.unindent(24 * scale)
        layout.spacing()
        color = (1.0, 0.4, 0.4, 1.0) if _share_status_is_error else (0.4, 1.0, 0.4, 1.0)
        layout.text_colored(_share_status_msg, color)

    if show_diagnostics:
        layout.spacing()
        if layout.button("Show Floating Placement##show_floating", (-1, 0)):
            _panel_visibility["viewport_overlay"] = True
            lf.ui.request_redraw()

        if layout.button("Refresh Hook Diagnostics##refresh_hooks", (-1, 0)):
            refresh_hook_diagnostics()

        if layout.collapsing_header("Hook Diagnostics", default_open=False):
            if _registered_hooks:
                layout.text_colored("Registered hooks:", dim)
                for panel, section in _registered_hooks:
                    layout.text_colored(f"{panel} / {section}", dim)
            elif _hook_points_cache:
                layout.text_colored("Available hook points:", dim)
                for key in _hook_points_cache:
                    layout.text_colored(key, dim)
            else:
                layout.text_colored("Click Refresh Hook Diagnostics to inspect this LichtFeld build.", dim)


def _draw_share_hook(layout):
    try:
        if hasattr(layout, "menu_item"):
            if layout.menu_item("Share to Braintrance", enabled=not _hook_share_active):
                _share_from_hook()
            return
    except TypeError:
        try:
            if layout.menu_item("Share to Braintrance"):
                _share_from_hook()
            return
        except Exception:
            pass

    _draw_share_controls(layout, compact=True)


def _split_hook_key(key: str) -> Optional[tuple[str, str]]:
    for separator in ("::", "/", "#", ":"):
        if separator in key:
            left, right = key.split(separator, 1)
            if left and right:
                return left, right

    parts = key.rsplit(".", 1)
    if len(parts) == 2 and all(parts):
        return parts[0], parts[1]

    return None


def register_braintrance_hooks():
    """Register into File/Export hooks if the running LichtFeld build exposes them."""
    global _hook_points_cache
    try:
        hook_points = list(lf.ui.get_hook_points())
    except Exception as exc:
        lf.log.warn(f"Braintrance Share could not read hook points: {exc}")
        return

    _hook_points_cache = [str(point) for point in hook_points]
    lf.log.info(f"Braintrance Share hook points: {_hook_points_cache}")

    for key in _hook_points_cache:
        lowered = key.lower()
        if "file" not in lowered and "export" not in lowered:
            continue

        parsed = _split_hook_key(key)
        if parsed is None:
            lf.log.info(f"Braintrance Share could not infer panel/section for hook point: {key}")
            continue

        panel, section = parsed
        try:
            lf.ui.add_hook(panel, section, _draw_share_hook, position="append")
            _registered_hooks.append((panel, section))
            lf.log.info(f"Braintrance Share registered hook: panel={panel}, section={section}")
        except Exception as exc:
            lf.log.warn(f"Braintrance Share failed to register hook {key}: {exc}")


def refresh_hook_diagnostics():
    """Refresh hook point diagnostics without registering into app chrome."""
    global _hook_points_cache
    try:
        hook_points = list(lf.ui.get_hook_points())
    except Exception as exc:
        _hook_points_cache = [f"Could not read hook points: {exc}"]
        lf.log.warn(f"Braintrance Share could not read hook points: {exc}")
        return

    _hook_points_cache = [str(point) for point in hook_points]
    lf.log.info(f"Braintrance Share hook points: {_hook_points_cache}")


def unregister_braintrance_hooks():
    for panel, section in list(_registered_hooks):
        try:
            lf.ui.remove_hook(panel, section, _draw_share_hook)
        except Exception:
            pass
        _registered_hooks.remove((panel, section))


def register_training_complete_overlay_hooks():
    """Inject share controls into LichtFeld's training-complete overlay when exposed."""
    global _hook_points_cache, _training_complete_hook_registered

    try:
        hook_points = list(lf.ui.get_hook_points())
    except Exception as exc:
        lf.log.warn(f"Braintrance Share could not read hook points: {exc}")
        return

    _hook_points_cache = [str(point) for point in hook_points]
    keywords = ("complete", "completed", "finish", "finished", "result", "summary", "overlay")

    for key in _hook_points_cache:
        lowered = key.lower()
        if "training" not in lowered or not any(keyword in lowered for keyword in keywords):
            continue

        parsed = _split_hook_key(key)
        if parsed is None:
            lf.log.info(f"Braintrance Share could not infer panel/section for training-complete hook point: {key}")
            continue

        panel, section = parsed
        try:
            lf.ui.add_hook(panel, section, _draw_share_hook, position="append")
            _registered_hooks.append((panel, section))
            _training_complete_hook_registered = True
            lf.log.info(f"Braintrance Share registered training-complete hook: panel={panel}, section={section}")
        except Exception as exc:
            lf.log.warn(f"Braintrance Share failed to register training-complete hook {key}: {exc}")

    if not _training_complete_hook_registered:
        lf.log.info("Braintrance Share did not find a training-complete overlay hook; viewport overlay fallback remains enabled")


def register_documented_braintrance_hooks():
    """Register documented hooks that are useful for comparing placement."""
    try:
        lf.ui.add_hook("rendering", "selection_groups", _draw_share_hook, position="append")
        _registered_hooks.append(("rendering", "selection_groups"))
        lf.log.info("Braintrance Share registered documented rendering/selection_groups hook")
    except Exception as exc:
        lf.log.warn(f"Braintrance Share failed to register rendering hook: {exc}")


class BraintranceSharePanelBase(lf.ui.Panel):
    """Base panel for exporting the current scene to Braintrance."""

    id = "braintrance_share.panel"
    label = "Braintrance"
    order = 35
    compact = False
    show_diagnostics = False

    def __init__(self):
        pass

    def draw(self, layout):
        try:
            _draw_share_controls(layout, compact=self.compact, show_diagnostics=self.show_diagnostics)
        except Exception as exc:
            try:
                layout.text_colored(f"Braintrance panel error: {exc}", (1.0, 0.4, 0.4, 1.0))
            except Exception:
                lf.log.error(f"Braintrance panel draw failed: {exc}")


class BraintranceSharePanel(BraintranceSharePanelBase):
    id = "braintrance_share.main_tab"
    label = "Share"
    space = lf.ui.PanelSpace.MAIN_PANEL_TAB
    order = 35


class BraintranceRenderingPanel(BraintranceSharePanelBase):
    id = "braintrance_share.rendering_embedded"
    label = "Braintrance Share"
    parent = "lfs.rendering"
    order = 910


class BraintranceTrainingPanel(BraintranceSharePanelBase):
    id = "braintrance_share.training_embedded"
    label = "Braintrance Share"
    parent = "lfs.training"
    order = 910


class BraintranceSceneHeaderPanel(BraintranceSharePanelBase):
    id = "braintrance_share.scene_header"
    label = "Braintrance"
    space = lf.ui.PanelSpace.SCENE_HEADER
    order = 910
    height_mode = lf.ui.PanelHeightMode.CONTENT
    compact = True

    def draw(self, layout):
        try:
            scale = layout.get_dpi_scale()
            if _hook_share_active:
                layout.button("Sharing...##scene_header_share_disabled", (120 * scale, 0))
            elif layout.button("Share to Braintrance##scene_header_share", (160 * scale, 0)):
                _share_from_panel()
        except Exception as exc:
            lf.log.error(f"Braintrance scene header draw failed: {exc}")


class BraintranceSidePanel(BraintranceSharePanelBase):
    id = "braintrance_share.side_panel"
    label = "BT Side"
    space = lf.ui.PanelSpace.SIDE_PANEL
    order = 910
    compact = True


class BraintranceViewportOverlayPanel(BraintranceSharePanelBase):
    id = "braintrance_share.viewport_overlay"
    label = "BT Overlay"
    space = lf.ui.PanelSpace.VIEWPORT_OVERLAY
    order = 910
    compact = True

    def draw(self, layout):
        try:
            if not _panel_visibility.get("viewport_overlay", False):
                return

            scale = layout.get_dpi_scale()
            if _hook_share_active:
                layout.button("Sharing...##viewport_overlay_share_disabled", (120 * scale, 30 * scale))
            elif layout.button("Share to Braintrance##viewport_overlay_share", (170 * scale, 30 * scale)):
                _share_from_panel()
        except Exception as exc:
            lf.log.error(f"Braintrance viewport overlay draw failed: {exc}")


class BraintranceFloatingPanel(BraintranceSharePanelBase):
    id = "braintrance_share.floating"
    label = "BT Floating"
    space = lf.ui.PanelSpace.FLOATING
    order = 910

    def draw(self, layout):
        try:
            if not _panel_visibility.get("floating", True):
                if layout.button("Show Braintrance##show_floating_inline", (150, 0)):
                    _panel_visibility["floating"] = True
                    lf.ui.request_redraw()
                return

            scale = layout.get_dpi_scale()
            if layout.button("x##close_floating", (28 * scale, 28 * scale)):
                _panel_visibility["floating"] = False
                lf.ui.request_redraw()
                return
            layout.same_line()
            if _hook_share_active:
                layout.button("Sharing...##floating_share_disabled", (120 * scale, 28 * scale))
            elif layout.button("Share to Braintrance##floating_share", (170 * scale, 28 * scale)):
                _share_from_panel()
        except Exception as exc:
            try:
                layout.text_colored(f"Braintrance floating error: {exc}", (1.0, 0.4, 0.4, 1.0))
            except Exception:
                lf.log.error(f"Braintrance floating draw failed: {exc}")


class BraintranceStatusBarPanel(BraintranceSharePanelBase):
    id = "braintrance_share.status_bar"
    label = "BT Status"
    space = lf.ui.PanelSpace.STATUS_BAR
    order = 910
    compact = True
