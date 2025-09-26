from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    ForeignKey,
    Index,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship, DeclarativeBase
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(index=True)
    file_path: Mapped[str] = mapped_column(unique=True)
    document_type: Mapped[str] = mapped_column(index=True)
    upload_date: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)
    file_size: Mapped[Optional[int]]
    metadata_json: Mapped[Optional[dict]] = mapped_column("document_metadata", JSON)
    embedding_status: Mapped[Optional[str]] = mapped_column(default="pending", index=True)

    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_documents_type_status", "document_type", "embedding_status"),
    )


class RFP(Base):
    __tablename__ = "rfps"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(index=True)
    file_path: Mapped[str] = mapped_column(unique=True)
    upload_date: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)
    deadline: Mapped[Optional[datetime]]
    status: Mapped[str] = mapped_column(default="uploaded", index=True)
    description: Mapped[Optional[str]] = mapped_column(Text)
    extracted_questions: Mapped[Optional[dict]] = mapped_column(JSON)

    proposals: Mapped[List[Proposal]] = relationship(
        back_populates="rfp", cascade="all, delete-orphan"
    )
    chat_history: Mapped[List[ChatHistory]] = relationship(
        back_populates="rfp", cascade="all, delete-orphan"
    )

    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        Index("ix_rfps_status_deadline", "status", "deadline"),
    )


class Proposal(Base):
    __tablename__ = "proposals"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    rfp_id: Mapped[int] = mapped_column(ForeignKey("rfps.id", ondelete="CASCADE"), index=True)
    version: Mapped[int] = mapped_column(default=1)
    title: Mapped[str] = mapped_column(index=True)
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(default="Draft", index=True)
    created_date: Mapped[datetime] = mapped_column(default=datetime.utcnow)
    modified_date: Mapped[datetime] = mapped_column(
        default=datetime.utcnow, onupdate=datetime.utcnow
    )
    metadata_json: Mapped[Optional[dict]] = mapped_column("proposal_metadata", JSON)

    rfp: Mapped[RFP] = relationship(back_populates="proposals")
    sections: Mapped[List[ProposalSection]] = relationship(
        back_populates="proposal", cascade="all, delete-orphan", order_by="ProposalSection.order"
    )

    __table_args__ = (
        UniqueConstraint("rfp_id", "version", name="uq_proposal_rfp_version"),
        Index("ix_proposals_status", "status"),
    )


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    rfp_id: Mapped[int] = mapped_column(ForeignKey("rfps.id", ondelete="CASCADE"), index=True)
    user_message: Mapped[str] = mapped_column(Text)
    assistant_response: Mapped[str] = mapped_column(Text)
    timestamp: Mapped[datetime] = mapped_column(default=datetime.utcnow, index=True)
    citations: Mapped[Optional[dict]] = mapped_column(JSON)

    rfp: Mapped[RFP] = relationship(back_populates="chat_history")

    __table_args__ = (
        Index("ix_chat_history_rfp_time", "rfp_id", "timestamp"),
    )


class ProposalSection(Base):
    __tablename__ = "proposal_sections"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    proposal_id: Mapped[int] = mapped_column(
        ForeignKey("proposals.id", ondelete="CASCADE"), index=True
    )
    section_name: Mapped[str] = mapped_column(index=True)
    content: Mapped[str] = mapped_column(Text)
    order: Mapped[int] = mapped_column(default=0, index=True)
    last_modified: Mapped[datetime] = mapped_column(
        default=datetime.utcnow, onupdate=datetime.utcnow, index=True
    )

    proposal: Mapped[Proposal] = relationship(back_populates="sections")

    __table_args__ = (
        Index("ix_sections_proposal_order", "proposal_id", "order"),
    )
