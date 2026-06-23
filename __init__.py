"""Braintrance sharing plugin for LichtFeld Studio."""

import lichtfeld as lf

from .panels.share_panel import (
    BraintranceSharePanel,
    BraintranceViewportOverlayPanel,
    disable_training_lifecycle_hooks,
    register_training_complete_overlay_hooks,
    register_training_lifecycle_hooks,
    shutdown_active_handoffs,
    unregister_braintrance_hooks,
)

_CLASSES = [
    BraintranceSharePanel,
    BraintranceViewportOverlayPanel,
]


def on_load():
    """Register plugin classes."""
    for cls in _CLASSES:
        try:
            lf.register_class(cls)
            if getattr(cls, "space", None) is not None:
                lf.ui.set_panel_space(cls.id, cls.space)
            if getattr(cls, "order", None) is not None:
                lf.ui.set_panel_order(cls.id, cls.order)
            parent = getattr(cls, "parent", "")
            lf.log.info(f"Braintrance Share registered panel: id={cls.id}, space={getattr(cls, 'space', '')}, parent={parent}")
        except Exception as exc:
            lf.log.warn(f"Braintrance Share failed to register panel {getattr(cls, 'id', cls)}: {exc}")
    register_training_complete_overlay_hooks()
    register_training_lifecycle_hooks()
    lf.log.info("Braintrance Share plugin loaded")


def on_unload():
    """Unregister plugin classes and stop any active local handoff servers."""
    disable_training_lifecycle_hooks()
    unregister_braintrance_hooks()
    shutdown_active_handoffs()
    for cls in reversed(_CLASSES):
        lf.unregister_class(cls)
    lf.log.info("Braintrance Share plugin unloaded")
