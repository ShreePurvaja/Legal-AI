"""
╔══════════════════════════════════════════════════════════════════╗
║  LegalAI · Module E Dashboard · api/__init__.py                  ║
╚══════════════════════════════════════════════════════════════════╝

Exports the three FastAPI routers for registration in app.py.
"""

from .cases      import router as cases_router
from .stats      import router as stats_router
from .cause_list import router as cause_list_router

__all__ = ["cases_router", "stats_router", "cause_list_router"]