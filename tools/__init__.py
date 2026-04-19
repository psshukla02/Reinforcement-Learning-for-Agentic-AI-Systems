"""tools — research tool package for IRAS."""
from tools.base_tool import BaseTool, ToolInput, ToolResult
from tools.search_tool import BroadSemanticSearch, TargetedSearch, CrossReferenceSearch
from tools.citation_tool import CitationAnalysisTool
from tools.analysis_tools import MethodologyExtractionTool, FactVerificationTool
from tools.novelty_detector import NoveltyDetectorTool

__all__ = [
    "BaseTool", "ToolInput", "ToolResult",
    "BroadSemanticSearch", "TargetedSearch", "CrossReferenceSearch",
    "CitationAnalysisTool",
    "MethodologyExtractionTool", "FactVerificationTool",
    "NoveltyDetectorTool",
]
