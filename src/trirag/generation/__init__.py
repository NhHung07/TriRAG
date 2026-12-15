"""Gói đóng gói ngữ cảnh theo ngân sách token và sinh câu trả lời dùng chung."""

from .generator import Answer, Generator, PackedContext, pack_context

__all__ = ["Answer", "Generator", "PackedContext", "pack_context"]
